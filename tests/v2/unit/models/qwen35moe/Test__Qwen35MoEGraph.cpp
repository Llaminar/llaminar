/**
 * @file Test__Qwen35MoEGraph.cpp
 * @brief Regression tests for Qwen3.5 MoE graph construction.
 *
 * Build real declarative graphs with device-free model fixtures and inspect
 * typed stage policies, ownership, data bindings, and dependency edges. Sparse
 * CPU publication must gather raw routes, apply one ordered root fold, and only
 * then broadcast; a participant-local partial sum cannot replace that contract.
 * Remote expert dispatch overlaps local compute, and local host payloads are
 * consumed through their original stable storage instead of a redundant copy.
 * Independent CPU/CUDA/ROCm GDN formats retain participant-local graph state
 * when their collective cannot perform a homogeneous live-state handoff.
 * Native graph-construction fixtures admit real setup storage through their
 * original model authority; typed stage inspection alone is not execution proof.
 */

#include <gtest/gtest.h>
#include "../../SourceShardReader.h"

#include "execution/moe/MoEExpertOverlayRuntimePlan.h"
#include "execution/moe/MoEOverlayParticipantResidency.h"
#include "execution/moe/MoEOverlayHostServiceContract.h"
#include "execution/moe/MoEExpertOverlayExecutionPlan.h"
#include "execution/runner/PreparedWeightAuthorityIdentity.h"
#include "execution/local_execution/graph/DeviceGraphCaptureController.h"
#include "execution/moe/MoEOverlayResidencyAuthority.h"
#include "collective/IGlobalTPContext.h"
#include "config/GDNRecurrenceStatePolicy.h"
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/compute_stages/stages/MoERankBatchSparseStages.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/compute_stages/stages/MoESparseReturnReduceStage.h"
#include "execution/compute_stages/stages/MoESparseDispatchStage.h"
#include "execution/compute_stages/stages/GDNLiveStateAllGatherStage.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "execution/compute_stages/stages/HiddenStateRowSelectStage.h"
#include "execution/compute_stages/stages/AttentionComputeStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "execution/compute_stages/stages/LMHeadStage.h"
#include "execution/compute_stages/stages/RMSNormStage.h"
#include "execution/compute_stages/stages/RoPEStage.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/compute_stages/stages/TPKVCacheStateAllGatherStage.h"
#include "execution/local_execution/graph/GraphResolver.h"
#include "execution/prefix_cache/PrefixCacheFingerprint.h"
#include "kernels/cpu/CPUHybridRingKVCache.h"
#include "kernels/cpu/gdn/CPUShortConvolution.h"
#include "loaders/ExpertGemmRegistry.h"
#include "loaders/ModelContext.h"
#include "models/qwen35moe/Qwen35MoEGraph.h"
#include "execution/mtp/MTPForwardConstruction.h"
#include "models/qwen35moe/Qwen35MoESchema.h"
#include "kernels/KernelFactory.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedWeightPacker.h"
#include "loaders/PreparedWeightStore.h"
#include "execution/moe/ExpertPreparedMemoryGeometry.h"
#include "utils/CPUProjectionTestWorkspace.h"
#include "mocks/MockLocalTPContext.h"
#include "mocks/MockMPIContext.h"
#include "mocks/MockMPITopology.h"
#include "tensors/TensorSlice.h"
#include "utils/ScopedGPUStream.h"
#include "utils/TestTensorFactory.h"
#include "utils/CPUExpertStageTestAdmission.h"
#include "utils/DeviceEpochArenaTestMemory.h"
#include "memory/CPUSerialExpertStorageLayout.h"
#include "execution/moe/RoutedExpertOwnerAssignment.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace llaminar2
{
    /** Device-free access to graph-owned runtime geometry and prefix inventory. */
    struct Qwen35MoEPrefixRuntimeTestPeer
    {
        using Role = Qwen35MoEGraph::MoERuntimeTableRole;
        /**
         * @brief Exercise original MTP projection and the actual FFN ticket factory.
         * @param graph Original model owner; no replacement allocator is installed.
         * @param input Original sidecar input, retained only during construction.
         * @return Geometry-only ticket produced by the production factory.
         */
        static std::shared_ptr<MoEOverlayDispatchTicketStorage> mtpDeclaration(
            Qwen35MoEGraph &graph, const MTPForwardInput &input)
        {
            const auto forward = mtpForwardConstructionInput(input);
            QwenGraphBase::ForwardInputConstructionScope scope(graph, forward);
            return graph.moe_.dispatchTicketForForward(0,input.seq_len,input.device,nullptr);
        }

        /**
         * @brief Call the actual FFN ticket factory under its original scoped build input.
         * @param graph Original model graph owning the persistent arena registry.
         * @param input Original immutable forward construction declaration.
         * @return The production factory result with no replacement allocator.
         */
        static std::shared_ptr<MoEOverlayDispatchTicketStorage> dispatchDeclaration(
            Qwen35MoEGraph &graph, const ForwardInput &input)
        {
            QwenGraphBase::ForwardInputConstructionScope scope(graph,input);
            return graph.moe_.dispatchTicketForForward(0,input.seq_len,input.device,nullptr);
        }
        /**
         * @param graph Original graph whose native-arena inventory is inspected.
         * @return Native arena count from that same actual graph builder owner.
         */
        static std::size_t mappedTicketArenas(const Qwen35MoEGraph &graph)
        {
            return graph.moe_.moe_mapped_ticket_arenas_.size();
        }

        /** @brief Exercise the original admitted CPU arena factory without a graph/collective launch. */
        static std::shared_ptr<MoELocalExpertSerialBufferArena> serialArena(
            Qwen35MoEGraph& graph,int participant,size_t rows) {
            return graph.moe_.localExpertSerialBufferArenaForParticipant(DeviceId::cpu(),participant,rows,std::nullopt);
        }

        /** @brief Replay the production ownership-to-return decision without GPU materialization. */
        static bool requiresReturn(const MoERoutedExpertPlacementPlan& plan, const MoEExpertOwnerMap& owners,
            int layer, MoERebalanceRuntimeMode mode, std::optional<std::string_view> frontier = std::nullopt) {
            return MoERoutedFFNService::requiresCapturedSparseReturn(plan, owners, layer, mode, frontier);
        }


        /**
         * @brief Resolve the production table recipe without materializing GPU owners.
         * @param graph Graph whose authored stage and placement are authoritative.
         * @param device Inert device identity carried into the eventual table.
         * @param role Retained graph role under test.
         * @param rows Compact requested rows, or -1 for the main stage.
         * @param overlay Whether the placement manifest owns durable banks.
         * @return Unmodified production configuration, including global layer origin.
         */
        static DeviceMoERuntimeTable::Config layout(const Qwen35MoEGraph &graph,
            DeviceId device, Role role, int rows, bool overlay)
        {
            return graph.moe_.moeRuntimeTableConfig(device,
                {.role = role, .mtp_depth = role == Role::MTPDepth ? 0 : -1}, rows, overlay);
        }

        /**
         * @brief Resolve the exact identity used by runtime lookup and prefix archives.
         * @param graph Immutable authored stage.
         * @param device Inert device identity.
         * @param role Captured runtime role.
         * @param depth Sidecar depth, or -1 for a main/prefill role.
         * @return Production cache identity; invalid role/depth pairs throw.
         */
        static std::string key(const Qwen35MoEGraph &graph, DeviceId device, Role role, int depth = -1)
        {
            return graph.moe_.moeRuntimeTableKey(device, {.role = role, .mtp_depth = depth});
        }

        /**
         * @brief Install a real CPU table without creating GPU graph resources.
         * @param graph Graph whose production prefix codec is under test.
         * @param key Unique archive identity supplied by the fixture.
         * @param first First global layer in the table's compact interval.
         * @return Graph-owned table used to verify actual restore effects.
         */
        static MoERuntimeTable &install(Qwen35MoEGraph &graph, const std::string &key, int first)
        {
            auto table = std::make_unique<MoERuntimeTable>(MoERuntimeTable::Config{
                .device_id = DeviceId::cpu(), .num_layers = 2, .num_experts = 2,
                .top_k = 1, .first_model_layer = first});
            auto *result = table.get();
            if (!graph.moe_.moe_runtime_tables_.emplace(key, std::move(table)).second)
                throw std::logic_error("Prefix fixture reused a table identity");
            return *result;
        }
    };
}

namespace
{
    /**
     * @brief Construction-only two-rank TP context for symmetric graph tests.
     *
     * The graph test never executes a collective. Returning failure from every
     * data operation makes an accidental execution immediately visible while
     * still exposing the exact domain identity consumed during lowering.
     */
    class ConstructionGlobalTPContext final : public IGlobalTPContext
    {
    public:
        /** @brief Bind one participant index in a fixed two-rank domain. */
        explicit ConstructionGlobalTPContext(int participant_index)
            : participant_index_(participant_index)
        {
        }

        int degree() const override { return 2; }
        int myIndex() const override { return participant_index_; }
        CollectiveBackendType backend() const override
        {
            return CollectiveBackendType::MPI;
        }
        MPI_Comm communicator() const override { return MPI_COMM_SELF; }
        int domainId() const override { return 37; }
        const std::vector<int> &worldRanks() const override
        {
            return world_ranks_;
        }
        GlobalDeviceAddress localDevice() const override
        {
            return GlobalDeviceAddress::cpu(participant_index_);
        }
        void barrier() const override {}
        bool allreduce(TensorBase *) override { return false; }
        bool broadcast(TensorBase *, int = 0) override { return false; }
        bool allgather(const TensorBase *, TensorBase *) override
        {
            return false;
        }
        bool gatherVariableFloatRecordsToRoot(
            const float *,
            size_t,
            float *,
            size_t,
            size_t,
            int,
            size_t &,
            const std::string &) override
        {
            return false;
        }
        bool broadcastFloatElements(
            TensorBase *,
            size_t,
            int,
            const std::string &) override
        {
            return false;
        }
        bool send(const TensorBase *, int) override { return false; }
        bool recv(TensorBase *, int) override { return false; }

    private:
        int participant_index_ = 0;
        std::vector<int> world_ranks_{0, 1};
    };

    /** @brief Prepared expert engine whose metadata is sufficient for lowering. */
    class ConstructionExpertGemm final : public ITensorGemm
    {
    public:
        /** @brief Bind the expert weight role represented by this engine. */
        explicit ConstructionExpertGemm(
            ExpertGemmRegistry::WeightRole role)
            : role_(role)
        {
            payload_[0] = 1u;
            scale_[0] = 1.0f;
        }

        bool supports_device(int) const override { return true; }

        bool multiply_tensor(
            const TensorBase *,
            TensorBase *,
            int,
            int,
            int,
            bool,
            float,
            float,
            const TensorBase *,
            const IMPIContext *,
            int,
            DeviceWorkspaceManager *,
            int) override
        {
            return false;
        }

        bool exportNativeQuantisedMatrixDesc(
            DeviceNativeQuantisedMatrixDesc &out) override
        {
            out = {};
            out.payload = payload_;
            out.scales = scale_;
            out.blocks_per_row = 1;
            out.codebook_id = 4;
            if (role_ == ExpertGemmRegistry::WeightRole::DOWN)
            {
                out.n = 4;
                out.k = 3;
            }
            else
            {
                out.n = 3;
                out.k = 4;
            }
            return true;
        }

    private:
        ExpertGemmRegistry::WeightRole role_ =
            ExpertGemmRegistry::WeightRole::GATE;
        uint8_t payload_[16] = {};
        float scale_[1] = {};
    };

    bool hasDependency(const ComputeGraph &graph, const std::string &node_name, const std::string &dependency)
    {
        const auto *node = graph.getNode(node_name);
        if (!node)
            return false;
        return std::find(node->dependencies.begin(), node->dependencies.end(), dependency) != node->dependencies.end();
    }

    bool contractReads(const StageBufferContract &contract, BufferId id)
    {
        const auto reads = contract.allArenaReads();
        return std::any_of(reads.begin(), reads.end(),
                           [id](const BufferBinding &binding) { return binding.id == id; });
    }

    bool contractWrites(const StageBufferContract &contract, BufferId id)
    {
        const auto writes = contract.allWrites();
        return std::any_of(writes.begin(), writes.end(),
                           [id](const BufferBinding &binding) { return binding.id == id; });
    }

    const BufferDescriptor *findBuffer(
        const StageBufferRequirements &requirements,
        const std::string &name)
    {
        const auto it = std::find_if(
            requirements.buffers.begin(),
            requirements.buffers.end(),
            [&](const BufferDescriptor &buffer)
            {
                return buffer.name == name;
            });
        return it == requirements.buffers.end() ? nullptr : &(*it);
    }

    bool hasFingerprintField(
        const PrefixFingerprintMaterial &material,
        const std::string &name,
        const std::string &value)
    {
        return std::any_of(material.moe.begin(),
                           material.moe.end(),
                           [&](const PrefixFingerprintField &field)
                           {
                               return field.name == name && field.value == value;
                           });
    }

    bool hasFingerprintFieldWithPrefix(
        const PrefixFingerprintMaterial &material,
        const std::string &prefix)
    {
        return std::any_of(material.moe.begin(),
                           material.moe.end(),
                           [&](const PrefixFingerprintField &field)
                           {
                               return field.name.rfind(prefix, 0) == 0;
                           });
    }

    GraphConfig makeMoEConfig(ITPContext *tp_ctx = nullptr)
    {
        GraphConfig config;
        config.n_layers = 2;
        config.total_n_layers = 2;
        config.d_model = 4;
        config.n_heads = 2;
        config.n_kv_heads = 2;
        config.head_dim = 2;
        config.d_ff = 8;
        config.vocab_size = 16;
        config.rms_norm_eps = 1e-6f;
        config.default_device = DeviceId::cpu();
        config.tp_ctx = tp_ctx;
        config.tp_device_idx = 0;
        config.moe.num_experts = 2;
        config.moe.top_k = 1;
        config.moe.intermediate_size = 3;
        config.moe.has_shared_expert = true;
        config.moe.shared_intermediate_size = 3;
        return config;
    }

    ExecutionDomainDefinition denseDomain(
        std::string name,
        ExecutionDomainScope scope,
        CollectiveBackendType backend,
        std::vector<GlobalDeviceAddress> participants)
    {
        ExecutionDomainDefinition domain;
        domain.name = std::move(name);
        domain.scope = scope;
        domain.backend = backend;
        domain.participants = std::move(participants);
        domain.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        domain.owner_rank = 0;
        domain.ranks = {0};
        return domain;
    }

    RoutedExpertDomain expertDomain(
        std::string name,
        ExecutionDomainScope kind,
        CollectiveBackendType backend,
        RoutedExpertComputePolicy routed_compute_policy,
        std::vector<GlobalDeviceAddress> participants,
        std::vector<int> ranks)
    {
        RoutedExpertDomain domain;
        domain.name = std::move(name);
        domain.scope = kind;
        domain.backend = backend;
        domain.routed_compute_policy = routed_compute_policy;
        domain.participants = std::move(participants);
        domain.world_ranks = std::move(ranks);
        domain.owner_rank = 0;
        return domain;
    }

    std::shared_ptr<MoERoutedExpertPlacementPlan> makeOverlayPlan(const std::string &routed_domain)
    {
        auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
        plan->enabled = true;
        plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan->continuation_domain = "continuation";
        plan->base_model_domain = "base";
        plan->shared_expert_domain = "shared";
        plan->residency_policy = RoutedExpertResidencyPolicy::RoutedTierRebalanced;
        plan->continuation_domain_spec.domain = "continuation";
        plan->continuation_domain_spec.logical_root_participant = 0;
        plan->continuation_domain_spec.dense_tp_enabled = false;
        plan->continuation_domain_spec.hidden_layout = MoEContinuationActivationLayout::ReplicatedHidden;
        plan->continuation_domain_spec.shared_expert_uses_dense_tp = true;

        plan->dense_domains.push_back(denseDomain(
            "continuation",
            ExecutionDomainScope::SINGLE,
            CollectiveBackendType::HOST,
            {GlobalDeviceAddress::cpu(0, "node0")}));
        plan->dense_domains.push_back(denseDomain(
            "base",
            ExecutionDomainScope::SINGLE,
            CollectiveBackendType::HOST,
            {GlobalDeviceAddress::cpu(0, "node0")}));
        plan->dense_domains.push_back(denseDomain(
            "shared",
            ExecutionDomainScope::SINGLE,
            CollectiveBackendType::HOST,
            {GlobalDeviceAddress::cpu(0, "node0")}));

        plan->domains.push_back(expertDomain(
            routed_domain,
            ExecutionDomainScope::NODE_LOCAL,
            CollectiveBackendType::HOST,
            RoutedExpertComputePolicy::Apportioned,
            {GlobalDeviceAddress::cpu(0, "node0"), GlobalDeviceAddress::cpu(1, "node0")},
            {0, 1}));

        plan->routed_tiers.push_back(RoutedExpertTier{
            .name = "cold",
            .domain = routed_domain,
            .priority = 10,
            .max_experts_per_layer = 2,
            .memory_budget_bytes = 4096,
            .fallback = true,
        });
        plan->placements.push_back(RoutedExpertLayerPlacement{
            .layer = 0,
            .routed_expert_tier = {0, 0},
        });
        return plan;
    }

    /** @brief Build the production-shaped two-rank CPU NodeTP overlay plan. */
    std::shared_ptr<MoERoutedExpertPlacementPlan> makeNodeTPOverlayPlan()
    {
        constexpr const char *kDomain = "cpu_node_tp";
        auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
        plan->enabled = true;
        plan->topology = RoutedExpertPlacementTopology::SingleDomain;
        plan->continuation_domain = kDomain;
        plan->base_model_domain = kDomain;
        plan->shared_expert_domain = kDomain;
        plan->residency_policy = RoutedExpertResidencyPolicy::StaticById;
        plan->continuation_domain_spec.domain = kDomain;
        plan->continuation_domain_spec.logical_root_participant = 0;
        plan->continuation_domain_spec.setDensePolicy(
            DenseParallelPolicy::TensorParallel);
        plan->continuation_domain_spec.hidden_layout =
            MoEContinuationActivationLayout::ReplicatedHidden;

        auto dense = denseDomain(
            kDomain,
            ExecutionDomainScope::NODE_LOCAL,
            CollectiveBackendType::MPI,
            {GlobalDeviceAddress::cpu(0, "node0"),
             GlobalDeviceAddress::cpu(1, "node0")});
        dense.ranks = {0, 1};
        plan->dense_domains = {std::move(dense)};
        plan->domains = {expertDomain(
            kDomain,
            ExecutionDomainScope::NODE_LOCAL,
            CollectiveBackendType::MPI,
            RoutedExpertComputePolicy::Apportioned,
            {GlobalDeviceAddress::cpu(0, "node0"),
             GlobalDeviceAddress::cpu(1, "node0")},
            {0, 1})};
        plan->routed_tiers = {{
            .name = "priority_0",
            .domain = kDomain,
            .priority = 0,
            .max_experts_per_layer = 2,
            .memory_budget_bytes = 4096,
            .fallback = true,
        }};
        plan->placements = {{
            .layer = 0,
            .routed_expert_tier = {0, 0},
        }};
        return plan;
    }

    /**
     * @brief Build the model-owned prepared registry used by sparse lowering.
     */
    std::shared_ptr<ModelContext> makeNodeTPOverlayModelContext(
        const MoERoutedExpertPlacementPlan &plan)
    {
        auto model_ctx = ModelContext::createForTesting(
            "node_tp_overlay_test.gguf",
            nullptr,
            /*block_count=*/2,
            /*with_weight_manager=*/true);
        if (!model_ctx || !model_ctx->concreteWeightManager())
        {
            throw std::runtime_error(
                "NodeTP graph test could not create a prepared weight registry");
        }

        auto &registry =
            model_ctx->concreteWeightManager()->expertGemmRegistry();
        const auto owner_map = MoEExpertOwnerMap::build(plan);
        for (const auto &participant : owner_map.participants())
        {
            const auto domain = std::find_if(plan.domains.begin(), plan.domains.end(),
                [&](const auto &candidate) { return candidate.name == participant.domain_name; });
            const bool replicated = domain != plan.domains.end() &&
                domain->routed_compute_policy == RoutedExpertComputePolicy::Replicated;
            const auto mask = replicated ? std::vector<bool>(2, true) : owner_map.expertMaskForParticipant(
                /*layer_idx=*/0,
                participant.participant_id,
                /*num_experts=*/2);
            for (int expert = 0; expert < 2; ++expert)
            {
                if (!mask[static_cast<size_t>(expert)])
                    continue;
                for (const auto role : {
                         ExpertGemmRegistry::WeightRole::GATE,
                         ExpertGemmRegistry::WeightRole::UP,
                         ExpertGemmRegistry::WeightRole::DOWN,
                     })
                {
                    std::shared_ptr<ITensorGemm> engine;
                    if (participant.device.is_cpu())
                    {
                        // CPU construction fixtures carry real, already-prepared
                        // engines just like the production factory boundary.
                        const auto shape = role == ExpertGemmRegistry::WeightRole::DOWN
                            ? std::vector<size_t>{4, 3} : std::vector<size_t>{3, 4};
                        auto source = std::make_shared<FP32Tensor>(shape);
                        engine = llaminar::v2::kernels::KernelFactory::prepareExpertGemmLocal(
                            std::shared_ptr<const TensorBase>(source), DeviceId::cpu());
                        if (!engine)
                            throw std::runtime_error("CPU graph fixture could not prepare its expert engine");
                    }
                    else
                    {
                        engine = std::make_shared<ConstructionExpertGemm>(role);
                    }
                    registry.registerEngineForParticipant(
                        participant.domain_name,
                        participant.device,
                        participant.world_rank_known
                            ? participant.world_rank
                            : -1,
                        participant.domain_participant_index,
                        /*layer_idx=*/0,
                        expert,
                        role,
                        engine.get(),
                        engine);
                    // Production residency publication exposes both the exact
                    // participant key and its domain alias from one owned
                    // engine lifetime.  Graph lowering consumes the domain
                    // alias after the owner mask has selected this device.
                    registry.registerEngineForDomain(
                        participant.domain_name,
                        participant.device,
                        /*layer_idx=*/0,
                        expert,
                        role,
                        engine.get(),
                        engine);
                }
            }
        }
        return model_ctx;
    }

    std::shared_ptr<MoERoutedExpertPlacementPlan> makeLocalTPApportionedOverlayPlan(const std::string &domain_name)
    {
        auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
        plan->enabled = true;
        plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan->continuation_domain = domain_name;
        plan->base_model_domain = domain_name;
        plan->shared_expert_domain = domain_name;
        plan->residency_policy = RoutedExpertResidencyPolicy::StaticById;
        plan->continuation_domain_spec.domain = domain_name;
        plan->continuation_domain_spec.logical_root_participant = 0;
        plan->continuation_domain_spec.dense_tp_enabled = false;
        plan->continuation_domain_spec.hidden_layout = MoEContinuationActivationLayout::ReplicatedHidden;
        plan->continuation_domain_spec.shared_expert_uses_dense_tp = true;

        plan->domains.push_back(expertDomain(
            domain_name,
            ExecutionDomainScope::RANK_LOCAL,
            CollectiveBackendType::HOST,
            RoutedExpertComputePolicy::Apportioned,
            {GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)},
            {}));

        plan->routed_tiers.push_back(RoutedExpertTier{
            .name = "hot",
            .domain = domain_name,
            .priority = 0,
            .max_experts_per_layer = 2,
            .memory_budget_bytes = 4096,
            .fallback = true,
        });
        plan->placements.push_back(RoutedExpertLayerPlacement{
            .layer = 0,
            .routed_expert_tier = {0, 0},
        });
        return plan;
    }

    /**
     * @brief Build a four-participant ROCm overlay with TP prefill and replicated decode.
     *
     * This is the smallest model-free representation of the production Ornith
     * topology whose decode publication economics selected route-slot
     * allreduce. Physical memory and weight materialization remain outside this
     * graph-policy fixture.
     */
    std::shared_ptr<MoERoutedExpertPlacementPlan>
    makeROCmPhaseSplitApportionedOverlayPlan(const std::string &domain_name)
    {
        auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
        plan->enabled = true;
        plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan->continuation_domain = domain_name;
        plan->base_model_domain = domain_name;
        plan->shared_expert_domain = domain_name;
        plan->residency_policy = RoutedExpertResidencyPolicy::StaticById;
        plan->continuation_domain_spec.domain = domain_name;
        plan->continuation_domain_spec.logical_root_participant = 0;
        plan->continuation_domain_spec.setDensePolicy(
            DenseParallelPolicy::PrefillTensorParallelDecodeReplicated);
        plan->continuation_domain_spec.hidden_layout =
            MoEContinuationActivationLayout::ReplicatedHidden;
        plan->continuation_domain_spec.shared_expert_uses_dense_tp = true;

        std::vector<GlobalDeviceAddress> participants;
        for (int ordinal = 0; ordinal < 4; ++ordinal)
            participants.push_back(GlobalDeviceAddress::rocm(ordinal));
        plan->domains.push_back(expertDomain(
            domain_name,
            ExecutionDomainScope::RANK_LOCAL,
            CollectiveBackendType::RCCL,
            RoutedExpertComputePolicy::Apportioned,
            participants,
            {}));
        plan->routed_tiers.push_back(RoutedExpertTier{
            .name = "priority_0",
            .domain = domain_name,
            .priority = 0,
            .max_experts_per_layer = 2,
            .memory_budget_bytes = 4096,
            .fallback = true,
        });
        plan->placements.push_back(RoutedExpertLayerPlacement{
            .layer = 0,
            .routed_expert_tier = {0, 0},
        });
        return plan;
    }

    class TensorArena
    {
    public:
        FP32Tensor *fp32(std::vector<size_t> shape)
        {
            auto tensor = std::make_shared<FP32Tensor>(std::move(shape));
            auto *ptr = tensor.get();
            tensors_.push_back(std::move(tensor));
            return ptr;
        }

        TensorSlice *rowParallelFP32(std::vector<size_t> shape, int rank = 0, int world_size = 2)
        {
            auto inner = std::make_shared<FP32Tensor>(shape);
            auto metadata = SliceMetadata::forRowParallel(
                shape.at(0), shape.at(1), rank, world_size,
                /*inner_is_presliced=*/false);
            auto tensor = std::make_shared<TensorSlice>(std::move(inner), std::move(metadata));
            auto *ptr = tensor.get();
            tensors_.push_back(std::move(tensor));
            return ptr;
        }

    private:
        std::vector<std::shared_ptr<TensorBase>> tensors_;
    };

    class TestableQwen35MoEGraph : public Qwen35MoEGraph
    {
    public:
        using Qwen35MoEGraph::Qwen35MoEGraph;
        /** @brief Construction-only access for invalid typed-workload rejection. */
        using Qwen35MoEGraph::addPreAttentionNorm;

        HiddenStateRowSelectStage::Params
        mirroredCheckpointRowParamsForTesting(
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device) const
        {
            HiddenStateRowSelectStage::Params params;
            params.device_id = device;
            params.seq_len = total_tokens;
            configureMirroredCheckpointRowOwnership(
                params,
                total_tokens,
                device,
                sequence_lengths_device);
            return params;
        }

        ComputeGraph buildFFNGraphForTokenCount(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            DeviceId device)
        {
            DecodeReplicatedDenseScope decode_dense_scope(*this, seq_len * batch_size);
            ComputeGraph graph = buildFFNGraph(
                layer,
                buffers,
                layer_idx,
                seq_len,
                batch_size,
                device,
                /*device_state_publication_stream=*/nullptr);
            return graph;
        }

        /**
         * @brief Build one FFN graph under an explicit execution phase.
         *
         * Row count alone cannot distinguish a short prefill from a grouped
         * verifier. This helper mirrors the production `buildForwardGraph()`
         * scope ordering so topology regressions can prove that replicated
         * decode policy is selected by the typed phase and not merely by M.
         */
        ComputeGraph buildFFNGraphForPhase(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            DeviceId device,
            ForwardExecutionPhase phase,
            void *device_state_publication_stream = nullptr)
        {
            ForwardExecutionPhaseScope phase_scope(*this, phase);
            DecodeReplicatedDenseScope decode_dense_scope(
                *this,
                seq_len * batch_size);
            return buildFFNGraph(
                layer,
                buffers,
                layer_idx,
                seq_len,
                batch_size,
                device,
                device_state_publication_stream);
        }

        ComputeGraph buildAttentionGraphForTokenCount(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            IKVCache *kv_cache,
            const int *position_ids,
            DeviceId device)
        {
            DecodeReplicatedDenseScope decode_dense_scope(*this, seq_len * batch_size);
            return buildAttentionGraph(
                layer, buffers, layer_idx, seq_len, batch_size,
                kv_cache, position_ids, device);
        }

        /**
         * @brief Build one attention graph under an explicit execution phase.
         *
         * This exposes the same typed phase scope installed by production graph
         * family construction, allowing policy tests to distinguish compact
         * decode/verifier reductions from equally small prefill buckets.
         */
        ComputeGraph buildAttentionGraphForPhase(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            IKVCache *kv_cache,
            const int *position_ids,
            DeviceId device,
            ForwardExecutionPhase phase)
        {
            ForwardExecutionPhaseScope phase_scope(*this, phase);
            DecodeReplicatedDenseScope decode_dense_scope(
                *this,
                seq_len * batch_size);
            return buildAttentionGraph(
                layer,
                buffers,
                layer_idx,
                seq_len,
                batch_size,
                kv_cache,
                position_ids,
                device);
        }

        LayerWeights selectedLayerWeightsForTokenCount(int layer_idx, int total_tokens)
        {
            DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);
            return layerWeightsForGraph(layer_idx);
        }

        void setDecodeHistogramForTesting(DecodeExpertHistogram *histogram)
        {
            config_.moe.decode_histogram = histogram;
        }

        void registerRuntimeTableHistogramSyncForTesting(
            const std::string &key,
            IMoERuntimeTable *table,
            MoERuntimeHistogramProducerRole role =
                MoERuntimeHistogramProducerRole::ProductionDecode)
        {
            registerRuntimeTableHistogramSyncIfNeeded(key, table, role);
        }
    };

    class FakeRuntimeTable : public IMoERuntimeTable
    {
    public:
        std::vector<uint64_t> counts{0, 0, 0, 0};
        int sync_calls = 0;

        DeviceMoELayerRuntime *deviceLayerState(int) override { return nullptr; }
        int layerCount() const override { return 1; }
        /** @return The single global layer represented by this histogram fixture. */
        int firstModelLayer() const noexcept override { return 0; }
        const DeviceMoELayerRuntime &hostLayerState(int) const override
        {
            static DeviceMoELayerRuntime state{};
            return state;
        }
        bool decodeRuntimePublicationRequired(int) const override { return false; }
        bool prepareInactiveBank(int, const MoEPlacementUpdate &) override { return false; }
        bool flipActiveBank(int, uint32_t, void *) override { return false; }
        bool hasPrefillRouteScratchCapacity(int, int) const override { return false; }
        void prepareDecodeHistogramProducerStream(void *stream) override
        {
            prepared_producer_stream = stream;
        }
        void transitionDecodeHistogramProducerCapture(
            void *,
            RuntimeHistogramProducerCaptureTransition) override
        {
        }
        void recordDecodeHistogramProducerStream(void *stream) override
        {
            producer_stream = stream;
        }
        void retireRuntimeHistogramProducerStreams() override
        {
            producer_stream = nullptr;
            prepared_producer_stream = nullptr;
        }
        void *decodeHistogramProducerStream() const override
        {
            return producer_stream;
        }
        void *groupedVerifierHistogramPublicationStream() const override
        {
            return grouped_verifier_publication_stream;
        }
        bool syncDecodeHistogramToHost(
            DecodeExpertHistogram &histogram,
            void * = nullptr,
            bool reset_runtime_counts = true) override
        {
            ++sync_calls;
            histogram.mergeLayerCounts(0, counts.data(), static_cast<int>(counts.size()));
            if (reset_runtime_counts)
                std::fill(counts.begin(), counts.end(), 0);
            return true;
        }
        void enableAsyncDecodeHistogramDrain(
            RuntimeExpertHistogramSourceMask sources) override
        {
            async_sources = sources;
            async_enabled = true;
        }
        RuntimeExpertHistogramDrainResult
        progressAsyncDecodeHistogramDrain(
            DecodeExpertHistogram &histogram) override
        {
            if (!async_enabled)
            {
                return RuntimeExpertHistogramDrainResult::failed(
                    "fake async drain was not enabled");
            }
            return syncDecodeHistogramToHost(histogram)
                       ? RuntimeExpertHistogramDrainResult::ready()
                       : RuntimeExpertHistogramDrainResult::failed(
                             "fake async drain failed");
        }
        bool publishAsyncDecodeHistogramAdmission(
            RuntimeExpertHistogramAdmission admission) override
        {
            published_admission = admission;
            ++admission_publications;
            return async_enabled;
        }
        bool captureDecodeHistogramCounts(
            std::vector<uint64_t> &selected_counts,
            std::vector<uint64_t> &local_counts,
            void * = nullptr) override
        {
            selected_counts = counts;
            local_counts.assign(counts.size(), 0);
            return true;
        }
        bool restoreDecodeHistogramCounts(
            const uint64_t *selected_counts,
            const uint64_t *,
            size_t layer_count,
            size_t expert_count,
            int first_model_layer,
            void * = nullptr) override
        {
            if (first_model_layer != 0 || layer_count != 1 ||
                expert_count != counts.size() || !selected_counts)
                return false;
            counts.assign(selected_counts, selected_counts + expert_count);
            return true;
        }
        void resetDecodeHistogramCounts(void * = nullptr) override
        {
            std::fill(counts.begin(), counts.end(), 0);
        }
        void resetDecodeRuntimeState(void * = nullptr) override {}

        RuntimeExpertHistogramSourceMask async_sources{};
        bool async_enabled = false;
        int admission_publications = 0;
        RuntimeExpertHistogramAdmission published_admission =
            RuntimeExpertHistogramAdmission::CalibrationEvidence;

        void *prepared_producer_stream = nullptr;
        void *producer_stream = nullptr;
        void *grouped_verifier_publication_stream = nullptr;
    };

    ModelWeightBindings makeDecodeDenseBindingSource()
    {
        ModelWeightBindings bindings;
        bindings.get_layer_weights = [](int)
        {
            return LayerWeightBindings{};
        };
        return bindings;
    }

    LayerWeights makeMoELayerWeights(TensorArena &arena)
    {
        LayerWeights layer;
        layer.ffn_norm = arena.fp32({4});
        layer.moe_gate = arena.fp32({2, 4});

        // Expert tensor shapes follow GGUF order: [cols, rows, experts].
        layer.moe_gate_exps = arena.fp32({4, 3, 2});
        layer.moe_up_exps = arena.fp32({4, 3, 2});
        layer.moe_down_exps = arena.fp32({3, 4, 2});

        layer.shared_expert_gate = arena.fp32({3, 4});
        layer.shared_expert_up = arena.fp32({3, 4});
        layer.shared_expert_down = arena.fp32({4, 3});
        return layer;
    }

    /**
     * @brief Admit the actual standalone CPU expert views before graph construction.
     * @param config Exact source geometry and graph-local expert ownership.
     * @param layer Original parent matrices retained through the resulting graph.
     * @param builder Production graph composer receiving its prepared store.
     * @return Store retained until every built graph/stage has retired.
     */
    std::shared_ptr<PreparedWeightStore> admitStandaloneCPUFFN(
        const GraphConfig &config, const LayerWeights &layer, Qwen35MoEGraph &builder)
    {
        MoEExpertComputeStage::Params params;
        params.device_id=config.default_device;params.layer_idx=0;
        params.num_experts=config.moe.num_experts;params.d_model=config.d_model;
        params.expert_intermediate=config.moe.intermediate_size;
        params.gate_exps=layer.moe_gate_exps;params.up_exps=layer.moe_up_exps;params.down_exps=layer.moe_down_exps;
        if(config.moe.routed_compute_policy==RoutedExpertComputePolicy::Apportioned)
        {
            params.local_expert_start=config.moe.local_expert_start;
            params.local_expert_count=config.moe.local_expert_count;
            if(config.moe.owner_participant_count>1)
                params.expert_mask=routed_expert_ownership::expertMaskForParticipant(config.moe.num_experts,
                    config.moe.owner_participant_count,config.moe.owner_participant_index,0,config.moe.owner_order);
        }
        std::shared_ptr<PreparedWeightStore> store=admitCPUExpertStageForTest(params,PhysicalMemoryOwner::PrimaryModelWeights);
        if(!MoEExpertComputeStage::prepareExpertGemmEngines(params))
            throw std::runtime_error("Standalone CPU graph fixture could not prepare its actual expert bank");
        auto context=ModelContext::createForTesting("standalone_cpu_ffn.gguf",nullptr,1,true);
        auto manager=context->concreteWeightManager();manager->installPhysicalMemoryAuthority(store->physicalMemoryAuthority());
        manager->setPreparedWeightStore(store);
        publishCPUExpertStageRegistryForTest(params,manager->expertGemmRegistry());
        builder.setModelContext(context);builder.setPreparedWeightStore(store.get());
        ModelWeightBindings bindings;
        bindings.physical_memory_owner=PhysicalMemoryOwner::PrimaryModelWeights;
        builder.setWeightBindings(bindings);
        return store;
    }

    /**
     * @brief Author exact local serial endpoint storage for one distributed CPU graph owner.
     * @param config Frozen graph policy updated before the builder copies it.
     * @param rows Actual maximum graph rows exercised by this fixture.
     * @return Sole packet/grouped admission store retained with the graph.
     */
    std::unique_ptr<PreparedWeightStore> admitDistributedCPUFFN(GraphConfig &config, int rows)
    {
        const int rank=config.moe.overlay_mpi_ctx->rank();
        auto declaration=std::make_shared<CPUSerialExpertStorageAdmission>();
        declaration->allocator={rank,config.default_device};
        declaration->controller_devices={config.default_device};
        const auto owners=MoEExpertOwnerMap::build(*config.moe.routed_expert_plan);
        for(const auto &participant:owners.participants())
            if(participant.device==config.default_device && participant.world_rank_known && participant.world_rank==rank)
                declaration->participant_ids.push_back(participant.participant_id);
        if(declaration->participant_ids.empty())
            throw std::invalid_argument("Distributed CPU graph fixture has no authenticated local endpoint");
        std::sort(declaration->participant_ids.begin(),declaration->participant_ids.end());
        config.max_activation_rows=rows;config.max_seq_len=rows;
        declaration->envelope=std::make_shared<const CPUSerialExpertStorageEnvelope>(config.default_device,
            rows,std::max(1,resolveMTPRetainedTargetQueryRows(config.mtp)),config.d_model,config.moe.top_k,
            std::vector<int>{1,2},1,8,true,CPUSerialExpertFamilyPolicy::LocalPowerOfTwo,
            config.moe.intermediate_size,config.moe.num_experts);
        config.cpu_serial_expert_storage={declaration};
        const size_t packets=declaration->physicalBytes();
        const size_t grouped=declaration->envelope->forController(config.default_device)->workspaceBytes()*
            declaration->participant_ids.size();
        const size_t total=CPUSerialExpertStorageLayout::add(packets,grouped);
        PhysicalMemoryPlanBuilder plan;
        const PhysicalMemoryResource resource{rank,config.default_device,std::max(size_t{1},total),std::max(size_t{1},total)};
        plan.add(resource,PhysicalMemoryOwner::RoutedExpertWeights,0);
        plan.add(resource,PhysicalMemoryOwner::ActivationArena,packets);
        plan.add(resource,PhysicalMemoryOwner::ExecutionWorkspace,grouped);
        auto store=std::make_unique<PreparedWeightStore>();
        store->installPhysicalMemoryAuthority(std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()),rank));
        return store;
    }


    LayerWeights makeDenseFFNLayerWeights(TensorArena &arena, const GraphConfig &config)
    {
        LayerWeights layer;
        layer.ffn_norm = arena.fp32({static_cast<size_t>(config.d_model)});
        layer.gate_proj = arena.fp32({static_cast<size_t>(config.d_ff), static_cast<size_t>(config.d_model)});
        layer.up_proj = arena.fp32({static_cast<size_t>(config.d_ff), static_cast<size_t>(config.d_model)});
        layer.down_proj = arena.fp32({static_cast<size_t>(config.d_model), static_cast<size_t>(config.d_ff)});
        return layer;
    }

    LayerWeights makeFALayerWeights(TensorArena &arena, const GraphConfig &config)
    {
        LayerWeights layer;
        const int q_width = config.n_heads * config.head_dim * 2;
        const int kv_width = config.n_kv_heads * config.head_dim;

        layer.attn_norm = arena.fp32({static_cast<size_t>(config.d_model)});
        layer.wq = arena.fp32({static_cast<size_t>(q_width), static_cast<size_t>(config.d_model)});
        layer.wk = arena.fp32({static_cast<size_t>(kv_width), static_cast<size_t>(config.d_model)});
        layer.wv = arena.fp32({static_cast<size_t>(kv_width), static_cast<size_t>(config.d_model)});
        layer.wo = arena.fp32({static_cast<size_t>(config.d_model), static_cast<size_t>(config.d_model)});
        layer.q_norm = arena.fp32({static_cast<size_t>(config.head_dim)});
        layer.k_norm = arena.fp32({static_cast<size_t>(config.head_dim)});
        return layer;
    }

    GraphConfig makeGDNTPConfig(ITPContext *tp_ctx)
    {
        GraphConfig config = makeMoEConfig(tp_ctx);
        config.n_layers = 1;
        config.total_n_layers = 1;
        config.d_model = 4;
        config.n_heads = 2;
        config.head_dim = 2;
        config.layer_types = {"gdn"};
        config.gdn.conv_kernel_size = 4;
        config.gdn.state_size = 2;
        config.gdn.inner_size = 4;
        config.gdn.group_count = 2;
        config.gdn.time_step_rank = 2;
        config.qkv_column_parallel = true;
        config.local_n_heads = 1;
        config.local_n_kv_heads = 1;
        return config;
    }

    GraphConfig makeGDNTPModularConfig(ITPContext *tp_ctx)
    {
        GraphConfig config = makeGDNTPConfig(tp_ctx);
        config.n_heads = 4;
        config.local_n_heads = 2;
        config.gdn.inner_size = 8;
        config.gdn.group_count = 2;
        config.gdn.time_step_rank = 4;
        return config;
    }

    HybridKVCacheConfig makeGDNTPHybridConfig(const GraphConfig &config)
    {
        HybridKVCacheConfig hybrid;
        hybrid.layer_types = config.layer_types;
        hybrid.gdn_conv_kernel_size = config.gdn.conv_kernel_size;
        hybrid.gdn_state_size = config.gdn.state_size;
        hybrid.gdn_inner_size = config.gdn.inner_size;
        hybrid.gdn_group_count = config.gdn.group_count;
        hybrid.gdn_time_step_rank = config.gdn.time_step_rank;
        hybrid.n_heads = config.n_heads;
        hybrid.local_n_heads = config.local_n_heads;
        return hybrid;
    }

    LayerWeights makeGDNTPLayerWeights(
        TensorArena &arena,
        const GraphConfig &config,
        int value_heads,
        bool row_parallel_out)
    {
        const size_t d = static_cast<size_t>(config.d_model);
        const size_t d_state = static_cast<size_t>(config.gdn.state_size);
        const size_t v_heads = static_cast<size_t>(value_heads);
        const size_t value_dim = v_heads * d_state;
        const size_t qkv_dim = 2 * v_heads * d_state + value_dim;
        const size_t kernel = static_cast<size_t>(config.gdn.conv_kernel_size);

        LayerWeights layer;
        layer.attn_norm = arena.fp32({d});
        layer.attn_qkv = arena.fp32({qkv_dim, d});
        layer.attn_gate = arena.fp32({value_dim, d});
        layer.ssm_alpha = arena.fp32({v_heads, d});
        layer.ssm_beta = arena.fp32({v_heads, d});
        layer.ssm_conv1d = arena.fp32({kernel, qkv_dim});
        layer.ssm_dt_bias = arena.fp32({v_heads});
        layer.ssm_a = arena.fp32({v_heads});
        layer.ssm_norm = arena.fp32({d_state});
        layer.ssm_out = row_parallel_out
                            ? static_cast<TensorBase *>(arena.rowParallelFP32({d, value_dim}))
                            : static_cast<TensorBase *>(arena.fp32({d, value_dim}));
        return layer;
    }

    LayerWeights makeGDNTPModularLayerWeights(
        TensorArena &arena,
        const GraphConfig &config,
        int key_heads,
        int value_heads,
        bool row_parallel_out)
    {
        const size_t d = static_cast<size_t>(config.d_model);
        const size_t d_state = static_cast<size_t>(config.gdn.state_size);
        const size_t k_heads = static_cast<size_t>(key_heads);
        const size_t v_heads = static_cast<size_t>(value_heads);
        const size_t qk_dim = 2 * k_heads * d_state;
        const size_t value_dim = v_heads * d_state;
        const size_t qkv_dim = qk_dim + value_dim;
        const size_t kernel = static_cast<size_t>(config.gdn.conv_kernel_size);

        LayerWeights layer;
        layer.attn_norm = arena.fp32({d});
        layer.attn_qkv = arena.fp32({qkv_dim, d});
        layer.attn_gate = arena.fp32({value_dim, d});
        layer.ssm_alpha = arena.fp32({v_heads, d});
        layer.ssm_beta = arena.fp32({v_heads, d});
        layer.ssm_conv1d = arena.fp32({kernel, qkv_dim});
        layer.ssm_dt_bias = arena.fp32({v_heads});
        layer.ssm_a = arena.fp32({v_heads});
        layer.ssm_norm = arena.fp32({d_state});
        layer.ssm_out = row_parallel_out
                            ? static_cast<TensorBase *>(arena.rowParallelFP32({d, value_dim}))
                            : static_cast<TensorBase *>(arena.fp32({d, value_dim}));
        return layer;
    }

    ActivationBuffers makeGDNTPActivationBuffers(
        TensorArena &arena,
        int tokens,
        const GraphConfig &config,
        int value_heads)
    {
        const size_t rows = static_cast<size_t>(tokens);
        const size_t d = static_cast<size_t>(config.d_model);
        const size_t d_state = static_cast<size_t>(config.gdn.state_size);
        const size_t v_heads = static_cast<size_t>(value_heads);
        const size_t value_dim = v_heads * d_state;
        const size_t qkv_dim = 2 * v_heads * d_state + value_dim;

        ActivationBuffers buffers;
        buffers.current_hidden = arena.fp32({rows, d});
        buffers.normalized = arena.fp32({rows, d});
        buffers.attn_output = arena.fp32({rows, value_dim});
        buffers.attn_proj = arena.fp32({rows, d});
        buffers.extensions[BufferId::GDN_QKV] = arena.fp32({rows, qkv_dim});
        buffers.extensions[BufferId::GDN_RECURRENCE_IN] =
            arena.fp32({rows, qkv_dim});
        buffers.extensions[BufferId::GDN_Z] = arena.fp32({rows, value_dim});
        buffers.extensions[BufferId::GDN_ALPHA] = arena.fp32({rows, v_heads});
        buffers.extensions[BufferId::GDN_BETA] = arena.fp32({rows, v_heads});
        return buffers;
    }

    ActivationBuffers makeGDNTPModularActivationBuffers(
        TensorArena &arena,
        int tokens,
        const GraphConfig &config,
        int key_heads,
        int value_heads)
    {
        const size_t rows = static_cast<size_t>(tokens);
        const size_t d = static_cast<size_t>(config.d_model);
        const size_t d_state = static_cast<size_t>(config.gdn.state_size);
        const size_t k_heads = static_cast<size_t>(key_heads);
        const size_t v_heads = static_cast<size_t>(value_heads);
        const size_t value_dim = v_heads * d_state;
        const size_t qkv_dim = 2 * k_heads * d_state + value_dim;

        ActivationBuffers buffers;
        buffers.current_hidden = arena.fp32({rows, d});
        buffers.normalized = arena.fp32({rows, d});
        buffers.attn_output = arena.fp32({rows, value_dim});
        buffers.attn_proj = arena.fp32({rows, d});
        buffers.extensions[BufferId::GDN_QKV] = arena.fp32({rows, qkv_dim});
        buffers.extensions[BufferId::GDN_RECURRENCE_IN] =
            arena.fp32({rows, qkv_dim});
        buffers.extensions[BufferId::GDN_Z] = arena.fp32({rows, value_dim});
        buffers.extensions[BufferId::GDN_ALPHA] = arena.fp32({rows, v_heads});
        buffers.extensions[BufferId::GDN_BETA] = arena.fp32({rows, v_heads});
        return buffers;
    }

    WeightBinding makeTestBinding(TensorBase *tensor)
    {
        WeightBinding binding;
        binding.tensor = tensor;
        if (tensor && tensor->shape().size() >= 2)
        {
            binding.slice.source_rows = tensor->shape()[0];
            binding.slice.source_cols = tensor->shape()[1];
            binding.slice.row_count = tensor->shape()[0];
            binding.slice.col_count = tensor->shape()[1];
        }
        return binding;
    }

    ActivationBuffers makeActivationBuffers(TensorArena &arena, int tokens, int d_model, int num_experts, int top_k)
    {
        ActivationBuffers buffers;
        buffers.attn_proj = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(d_model)});
        buffers.current_hidden = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(d_model)});
        buffers.normalized = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(d_model)});

        buffers.extensions[BufferId::MOE_EXPERT_INDICES] = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(top_k)});
        buffers.extensions[BufferId::MOE_EXPERT_WEIGHTS] = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(top_k)});
        buffers.extensions[BufferId::MOE_COMBINED_OUTPUT] = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(d_model)});
        buffers.extensions[BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS] =
            arena.fp32(
                {static_cast<size_t>(tokens),
                 static_cast<size_t>(top_k),
                 static_cast<size_t>(d_model)});
        buffers.extensions[BufferId::MOE_SHARED_EXPERT_OUTPUT] = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(d_model)});
        buffers.extensions[BufferId::MOE_GATE_SCRATCH] = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(num_experts)});
        buffers.extensions[BufferId::MOE_UP_SCRATCH] = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(num_experts)});
        return buffers;
    }

    ActivationBuffers makeDenseFFNBuffers(TensorArena &arena, int tokens, const GraphConfig &config)
    {
        ActivationBuffers buffers;
        buffers.attn_proj = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_model)});
        buffers.current_hidden = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_model)});
        buffers.normalized = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_model)});
        buffers.gate = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_ff)});
        buffers.up = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_ff)});
        return buffers;
    }

    ActivationBuffers makeFAActivationBuffers(TensorArena &arena, int tokens, const GraphConfig &config)
    {
        ActivationBuffers buffers;
        const int q_width = config.n_heads * config.head_dim;
        const int q_raw_width = q_width * 2;
        const int kv_width = config.n_kv_heads * config.head_dim;

        buffers.current_hidden = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_model)});
        buffers.normalized = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_model)});
        buffers.Q = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(q_width)});
        buffers.K = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(kv_width)});
        buffers.V = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(kv_width)});
        buffers.attn_output = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(q_width)});
        buffers.attn_proj = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_model)});
        buffers.extensions[BufferId::FA_Q_RAW] = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(q_raw_width)});
        buffers.extensions[BufferId::FA_GATE] = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(q_width)});
        return buffers;
    }

    ModelWeights makeFullForwardModelWeights(TensorArena &arena, const GraphConfig &config)
    {
        LayerWeights layer = makeFALayerWeights(arena, config);
        LayerWeights dense = makeDenseFFNLayerWeights(arena, config);
        layer.ffn_norm = dense.ffn_norm;
        layer.gate_proj = dense.gate_proj;
        layer.up_proj = dense.up_proj;
        layer.down_proj = dense.down_proj;

        ModelWeights weights;
        weights.embedding_table = arena.fp32({static_cast<size_t>(config.vocab_size),
                                              static_cast<size_t>(config.d_model)});
        weights.final_norm = arena.fp32({static_cast<size_t>(config.d_model)});
        weights.lm_head = arena.fp32({static_cast<size_t>(config.vocab_size),
                                      static_cast<size_t>(config.d_model)});
        weights.get_layer_weights = [layer](int layer_idx)
        {
            return layer_idx == 0 ? layer : LayerWeights{};
        };
        return weights;
    }

    ModelBuffers makeFullForwardModelBuffers(TensorArena &arena, int tokens, const GraphConfig &config)
    {
        ModelBuffers model_buffers;
        model_buffers.current_hidden = arena.fp32({static_cast<size_t>(tokens),
                                                   static_cast<size_t>(config.d_model)});
        model_buffers.logits = arena.fp32({static_cast<size_t>(tokens),
                                           static_cast<size_t>(config.vocab_size)});
        model_buffers.logits_local = arena.fp32({static_cast<size_t>(tokens),
                                                 static_cast<size_t>(std::max(1, config.vocab_local))});

        model_buffers.layer_buffers = makeFAActivationBuffers(arena, tokens, config);
        model_buffers.layer_buffers.current_hidden = model_buffers.current_hidden;
        model_buffers.layer_buffers.gate = arena.fp32({static_cast<size_t>(tokens),
                                                       static_cast<size_t>(config.d_ff)});
        model_buffers.layer_buffers.up = arena.fp32({static_cast<size_t>(tokens),
                                                     static_cast<size_t>(config.d_ff)});
        model_buffers.layer_buffers.ffn_output = arena.fp32({static_cast<size_t>(tokens),
                                                             static_cast<size_t>(config.d_ff)});
        model_buffers.layer_buffers.workspace_scores = arena.fp32({static_cast<size_t>(tokens * config.n_heads),
                                                                   static_cast<size_t>(tokens)});
        model_buffers.layer_buffers.workspace_context = arena.fp32({static_cast<size_t>(tokens * config.n_heads),
                                                                    static_cast<size_t>(config.head_dim)});
        model_buffers.layer_buffers.workspace_mask = arena.fp32({static_cast<size_t>(tokens),
                                                                 static_cast<size_t>(tokens)});
        return model_buffers;
    }
}

TEST(Test__Qwen35MoEGraph, ReplicatedRoutedExpertOutputFeedsCombineDirectlyUnderTP)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cpu()});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.moe.routed_compute_policy = RoutedExpertComputePolicy::Replicated;
    config.moe.local_expert_count = -1;
    std::shared_ptr<PreparedWeightStore> prepared_admission;
    Qwen35MoEGraph graph_builder(config, nullptr);

    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    prepared_admission=admitStandaloneCPUFFN(config,layer,graph_builder);
    auto buffers = makeActivationBuffers(arena, /*tokens=*/2, config.d_model, config.moe.num_experts, config.moe.top_k);

    ComputeGraph graph = graph_builder.buildFFNGraph(
        layer, buffers, /*layer_idx=*/0, /*seq_len=*/2, /*batch_size=*/1,
        DeviceId::cpu(), /*device_state_publication_stream=*/nullptr);

    ASSERT_NE(graph.getNode("layer0_moe_expert_ffn"), nullptr);
    ASSERT_EQ(graph.getNode("layer0_moe_expert_allreduce"), nullptr)
        << "Replicated MoE expert weights already produce a full routed expert output per rank";
    ASSERT_NE(graph.getNode("layer0_moe_combine"), nullptr);

    EXPECT_TRUE(hasDependency(graph, "layer0_moe_combine", "layer0_moe_expert_ffn"));
}

TEST(Test__Qwen35MoEGraph, ReplicatedLocalTPOverlayUsesFullLocalExpertGraphWithoutCollective)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices(
        {GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.dense_tp_enabled = false;
    config.moe.routed_compute_policy = RoutedExpertComputePolicy::Replicated;
    config.moe.local_expert_count = -1;
    config.moe.routed_expert_plan =
        makeLocalTPApportionedOverlayPlan("replicated_localtp");
    config.moe.routed_expert_plan->domains[0].routed_compute_policy =
        RoutedExpertComputePolicy::Replicated;
    config.moe.expert_overlay_runtime_plan =
        resolveMoEExpertOverlayRuntimePlan(
            config.moe.routed_expert_plan,
            MoEExpertOverlayRuntimeResolverOptions{
                .current_world_rank = 0,
                .validate_mvp_root_reachability = false,
            });
    config.refreshMoEExecutionPolicy();

    Qwen35MoEGraph graph_builder(makeNodeTPOverlayModelContext(*config.moe.routed_expert_plan), nullptr, config);
    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    auto buffers = makeActivationBuffers(
        arena,
        /*tokens=*/2,
        config.d_model,
        config.moe.num_experts,
        config.moe.top_k);

    ComputeGraph graph = graph_builder.buildFFNGraph(
        layer,
        buffers,
        /*layer_idx=*/0,
        /*seq_len=*/2,
        /*batch_size=*/1,
        DeviceId::cpu(),
        /*device_state_publication_stream=*/nullptr);

    ASSERT_NE(graph.getNode("layer0_moe_expert_ffn_overlay_fast"), nullptr);
    EXPECT_EQ(
        graph.getNode("layer0_moe_expert_overlay_fast_allreduce"),
        nullptr)
        << "replicated participants already publish complete routed output";
    EXPECT_EQ(
        graph.getNode("layer0_moe_canonical_routes_reduce_to_root"),
        nullptr)
        << "replicated routed compute must not materialize route collectives";
    ASSERT_NE(graph.getNode("layer0_moe_combine"), nullptr);
    EXPECT_TRUE(hasDependency(
        graph,
        "layer0_moe_combine",
        "layer0_moe_expert_ffn_overlay_fast"));
}

/**
 * @brief Both NodeTP rank graphs publish routed output before dense reuse.
 *
 * The sparse return protocol completes the routed sum only on logical root
 * participant zero. The production graph must therefore contain one identical
 * rooted continuation broadcast on root and peer graphs, ordered before both
 * the shared-expert collective and the final MoE combine.
 */
TEST(Test__Qwen35MoEGraph,
     DistributedNodeTPOverlayBroadcastsRootedRoutedOutputSymmetrically)
{
    const auto plan = makeNodeTPOverlayPlan();
    const auto model_ctx = makeNodeTPOverlayModelContext(*plan);
    for (int rank = 0; rank < 2; ++rank)
    {
        ConstructionGlobalTPContext tp_ctx(rank);
        GraphConfig config = makeMoEConfig(&tp_ctx);
        config.tp_device_idx = rank;
        config.moe.routed_expert_plan = plan;
        auto overlay_mpi =
            std::make_shared<MockMPIContext>(rank, 2);
        overlay_mpi->set_topology(
            MockMPITopology::createSimple(
                rank,
                /*world_size=*/2,
                /*ranks_per_node=*/1));
        config.moe.overlay_mpi_ctx = std::move(overlay_mpi);
        config.moe.expert_overlay_runtime_plan =
            resolveMoEExpertOverlayRuntimePlan(
                config.moe.routed_expert_plan,
                MoEExpertOverlayRuntimeResolverOptions{
                    .current_world_rank = rank,
                    .validate_mvp_root_reachability = false,
                });
        config.refreshMoEExecutionPolicy();

        auto prepared_admission=admitDistributedCPUFFN(config,2);
        Qwen35MoEGraph graph_builder(model_ctx, nullptr, config);
        graph_builder.setPreparedWeightStore(prepared_admission.get());
        ModelWeightBindings prepared_bindings;
        prepared_bindings.physical_memory_owner=PhysicalMemoryOwner::RoutedExpertWeights;
        graph_builder.setWeightBindings(prepared_bindings);
        TensorArena arena;
        auto layer = makeMoELayerWeights(arena);
        auto buffers = makeActivationBuffers(
            arena,
            /*tokens=*/2,
            config.d_model,
            config.moe.num_experts,
            config.moe.top_k);

        ComputeGraph graph = graph_builder.buildFFNGraph(
            layer,
            buffers,
            /*layer_idx=*/0,
            /*seq_len=*/2,
            /*batch_size=*/1,
            DeviceId::cpu(),
            /*device_state_publication_stream=*/nullptr);

        constexpr const char *kPublication =
            "layer0_moe_overlay_continuation_broadcast";
        const auto *publication_node = graph.getNode(kPublication);
        ASSERT_NE(publication_node, nullptr) << "rank=" << rank;
        const auto *publication_stage =
            dynamic_cast<const MoECanonicalOutputBroadcastStage *>(
                publication_node->stage.get());
        ASSERT_NE(publication_stage, nullptr) << "rank=" << rank;
        EXPECT_EQ(publication_stage->params().tp_ctx, &tp_ctx);
        EXPECT_EQ(publication_stage->params().root_participant, 0);
        EXPECT_EQ(
            publication_stage->params().output,
            buffers.get(buffers.idFor(BufferId::MOE_COMBINED_OUTPUT)));
        const auto *fold_node = graph.getNode("layer0_moe_host_routes_ordered_reduce");
        const auto *return_consumer = publication_node;
        if (rank == 0)
        {
            const auto order = graph.getExecutionOrder();
            const auto position = [&](ComputeStageType type) {
                return std::find_if(order.begin(), order.end(), [&](const auto &name) {
                    return graph.getNode(name)->stage->type() == type;
                });
            };
            const auto remote_dispatch = position(ComputeStageType::MOE_RANK_BATCH_DISPATCH);
            const auto local_compute = position(ComputeStageType::MOE_LOCAL_EXPERT);
            const auto remote_return = position(ComputeStageType::MOE_RANK_BATCH_RETURN_REDUCE);
            ASSERT_NE(remote_dispatch, order.end());
            ASSERT_NE(local_compute, order.end());
            ASSERT_NE(remote_return, order.end());
            EXPECT_LT(remote_dispatch, local_compute);
            EXPECT_LT(local_compute, remote_return) << "Do not wait away CPU socket parallelism";
            const auto local_return = position(ComputeStageType::MOE_SPARSE_RETURN_REDUCE);
            ASSERT_NE(local_return, order.end());
            const auto *local_return_stage = dynamic_cast<const MoESparseReturnReduceStage *>(
                graph.getNode(*local_return)->stage.get());
            ASSERT_NE(local_return_stage, nullptr);
            EXPECT_EQ(local_return_stage->params().inbound_rows,
                      local_return_stage->params().outbound_rows);
            const auto local_dispatch = position(ComputeStageType::MOE_SPARSE_DISPATCH);
            ASSERT_NE(local_dispatch, order.end());
            const auto *local_dispatch_stage = dynamic_cast<const MoESparseDispatchStage *>(
                graph.getNode(*local_dispatch)->stage.get());
            ASSERT_NE(local_dispatch_stage, nullptr);
            const auto &dispatch_params = local_dispatch_stage->params();
            EXPECT_EQ(dispatch_params.inbound_rows->hidden_rows_fp32,
                      dispatch_params.workspace->localExpertInput(0, 0).hidden_rows_fp32);
            ASSERT_NE(fold_node, nullptr);
            const auto *fold = dynamic_cast<const MoECanonicalRouteReduceStage *>(fold_node->stage.get());
            ASSERT_NE(fold, nullptr);
            EXPECT_TRUE(hasDependency(graph, kPublication, fold_node->name));
            EXPECT_EQ(fold->params().canonical_route_arithmetic,
                      MoECanonicalRouteArithmeticPolicy::UnweightedExpertRowThenOrderedFMA);
            EXPECT_EQ(fold->params().canonical_route_layout,
                      MoECanonicalRoutePublicationLayout::PackedIndexedRouteRows);
            EXPECT_EQ(fold->params().reduction_role, MoECanonicalRouteReductionRole::RootOwner);
            EXPECT_EQ(fold->params().canonical_route_contributions,
                      buffers.get(buffers.idFor(BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS)));
            EXPECT_EQ(fold->params().routing_weights,
                      buffers.get(buffers.idFor(BufferId::MOE_EXPERT_WEIGHTS)));
            EXPECT_EQ(fold->params().output, publication_stage->params().output);
            EXPECT_TRUE(contractReads(fold->bufferContract(), BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS));
            EXPECT_TRUE(contractReads(fold->bufferContract(), BufferId::MOE_EXPERT_WEIGHTS));
            EXPECT_TRUE(contractWrites(fold->bufferContract(), BufferId::MOE_COMBINED_OUTPUT));
            return_consumer = fold_node;
        }
        else
        {
            EXPECT_EQ(fold_node, nullptr) << "Only the dispatch authority may fold routed rows";
        }
        EXPECT_TRUE(std::any_of(
            return_consumer->dependencies.begin(),
            return_consumer->dependencies.end(),
            [&](const std::string &dependency)
            {
                const auto *return_node = graph.getNode(dependency);
                return return_node &&
                       (dynamic_cast<const MoESparseReturnReduceStage *>(
                            return_node->stage.get()) != nullptr ||
                        dynamic_cast<const MoERankBatchReturnReduceStage *>(
                            return_node->stage.get()) != nullptr);
            })) << "rank=" << rank;
        // Check the emitted stages, rather than matching a particular source
        // spelling. Scalar and rank-batched returns must publish the same bank
        // with a coherent BufferId and never add directly into the final row.
        for (const auto &name : graph.getExecutionOrder())
        {
            const auto *node = graph.getNode(name);
            const auto *scalar = dynamic_cast<const MoESparseReturnReduceStage *>(node->stage.get());
            const auto *batch = dynamic_cast<const MoERankBatchReturnReduceStage *>(node->stage.get());
            if (!scalar && !batch) continue;
            const auto layout = scalar ? scalar->params().return_layout : batch->params().return_layout;
            EXPECT_EQ(layout, MoEOverlayReturnLayout::CanonicalExpertRoutes);
            if (rank != 0) continue;
            const auto destination = scalar ? scalar->params().dense_output : batch->params().dense_output;
            const auto destination_id = scalar ? scalar->params().dense_output_buffer_id : batch->params().dense_output_buffer_id;
            ASSERT_EQ(destination_id, buffers.idFor(BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS));
            EXPECT_EQ(destination, buffers.get(*destination_id));
            EXPECT_TRUE(contractWrites(node->stage->bufferContract(), *destination_id));
            EXPECT_FALSE(contractWrites(node->stage->bufferContract(), BufferId::MOE_COMBINED_OUTPUT));
        }
        EXPECT_TRUE(hasDependency(
            graph,
            "layer0_shared_expert_allreduce",
            kPublication)) << "rank=" << rank;
        EXPECT_TRUE(hasDependency(
            graph,
            "layer0_moe_combine",
            kPublication)) << "rank=" << rank;
    }
}

/**
 * @brief One ordered host return owns one residency-lease terminal.
 *
 * The continuation rank owns participant zero locally and participant one is
 * reached through a rank batch. Remote rank batches are lowered before the
 * rank-local loopback, so only that final loopback may release the descriptor
 * lease. Giving each transport family its own notion of "final" would retire
 * the same epoch twice.
 */
TEST(Test__Qwen35MoEGraph,
     DistributedOverlayHasOneHostDispatchLeaseTerminalAcrossTransports)
{
    const auto plan = makeOverlayPlan("cold_cpu");
    const auto model_ctx = makeNodeTPOverlayModelContext(*plan);
    auto residency_authority =
        std::make_shared<MoEOverlayResidencyAuthority>(
            MoEOverlayResidencyAuthority::Config{
                .initial_plan = *plan,
                .model_metadata =
                    MoERoutedExpertModelMetadata{
                        .num_layers = 1,
                        .num_experts = 2,
                        .d_model = 4,
                        .routed_intermediate_size = 3,
                        .shared_intermediate_size = 3,
                        .has_shared_expert = true,
                        .routed_quant_type = "F32",
                        .shared_quant_type = "F32",
                    },
                .maintenance_mode = MoERebalanceRuntimeMode::Off,
                .perf_device = "CPU",
            });
    const auto residency_snapshot = residency_authority->snapshot();
    ASSERT_NE(residency_snapshot, nullptr);
    ASSERT_TRUE(residency_snapshot->valid());
    std::vector<int> local_participants;
    for (const auto &participant :
         residency_snapshot->owner_map.participants())
    {
        if (participant.world_rank_known && participant.world_rank == 0)
            local_participants.push_back(participant.participant_id);
    }
    auto participant_residency =
        std::make_shared<MoEOverlayParticipantResidencyRegistry>(
            MoEOverlayParticipantResidencyRegistry::Config{
                .owner_map = residency_snapshot->owner_map,
                .local_participant_ids = std::move(local_participants),
                .num_layers = 1,
                .num_experts = 2,
                .initial_epoch = residency_snapshot->epoch,
            });

    GraphConfig config = makeMoEConfig();
    config.moe.routed_expert_plan = plan;
    auto overlay_mpi =
        std::make_shared<MockMPIContext>(/*rank=*/0, /*world_size=*/2);
    /*
     * This device-free unit exercises the transport-independent return-order
     * contract with an explicit inter-node rank batch.  Node-local shared-row
     * channel construction has a bilateral first-touch handshake and belongs
     * to the native production-lowering integration fixture; choosing one rank
     * per node here still drives the production MPI rank-batch implementation
     * while keeping this structural state-machine test single-process.
     */
    overlay_mpi->set_topology(
        MockMPITopology::createSimple(
            /*rank=*/0,
            /*world_size=*/2,
            /*ranks_per_node=*/1));
    config.moe.overlay_mpi_ctx = std::move(overlay_mpi);
    config.moe.expert_overlay_runtime_plan =
        resolveMoEExpertOverlayRuntimePlan(
            plan,
            MoEExpertOverlayRuntimeResolverOptions{
                .current_world_rank = 0,
                .validate_mvp_root_reachability = false,
            });
    config.moe.expert_overlay_residency_authority =
        std::move(residency_authority);
    config.moe.durable_residency_authority =
        MoEDurableResidencyAuthorityKind::ExpertOverlayRCU;
    config.moe.authority_execution =
        MoEOverlayAuthorityExecutionKind::HostResident;
    config.moe.expert_overlay_participant_residency =
        std::move(participant_residency);
    config.refreshMoEExecutionPolicy();

    auto prepared_admission=admitDistributedCPUFFN(config,2);
    Qwen35MoEGraph graph_builder(model_ctx, nullptr, config);
    graph_builder.setPreparedWeightStore(prepared_admission.get());
    ModelWeightBindings prepared_bindings;
    prepared_bindings.physical_memory_owner=PhysicalMemoryOwner::RoutedExpertWeights;
    graph_builder.setWeightBindings(prepared_bindings);
    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    auto buffers = makeActivationBuffers(
        arena,
        /*tokens=*/2,
        config.d_model,
        config.moe.num_experts,
        config.moe.top_k);
    ComputeGraph graph = graph_builder.buildFFNGraph(
        layer,
        buffers,
        /*layer_idx=*/0,
        /*seq_len=*/2,
        /*batch_size=*/1,
        DeviceId::cpu(),
        /*device_state_publication_stream=*/nullptr);

    std::size_t rank_batch_returns = 0;
    std::size_t rank_local_returns = 0;
    std::size_t lease_terminals = 0;
    for (const std::string &name : graph.getExecutionOrder())
    {
        const auto *node = graph.getNode(name);
        ASSERT_NE(node, nullptr);
        if (const auto *stage = dynamic_cast<
                const MoERankBatchReturnReduceStage *>(
                node->stage.get()))
        {
            ++rank_batch_returns;
            const bool releases =
                stage->params().residency_lease_terminal ==
                MoEOverlayHostDispatchLeaseTerminal::Release;
            lease_terminals += releases ? 1u : 0u;
            EXPECT_FALSE(releases)
                << "a later rank-local return still owns canonical order";
        }
        if (const auto *stage = dynamic_cast<
                const MoESparseReturnReduceStage *>(
                node->stage.get()))
        {
            ++rank_local_returns;
            lease_terminals +=
                stage->params().residency_lease_terminal ==
                        MoEOverlayHostDispatchLeaseTerminal::Release
                    ? 1u
                    : 0u;
        }
    }

    EXPECT_GT(rank_batch_returns, 0u);
    EXPECT_GT(rank_local_returns, 0u);
    EXPECT_EQ(lease_terminals, 1u);
}

TEST(Test__Qwen35MoEGraph, PhaseSplitOverlayApportionsPrefillButReplicatesVerifier)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices(
        {GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig prefill_config = makeMoEConfig(tp_ctx.get());
    prefill_config.dense_tp_enabled = false;
    /*
     * Preserve the production distinction deliberately: the request-level
     * policy still describes the apportioned prefill lane, while the resolved
     * overlay domain owns complete replicated weights and phase-splits only
     * ordinary prefill. Graph lowering must consult the resolved tier instead
     * of leaking this outer value into decode collective decisions.
     */
    prefill_config.moe.routed_compute_policy =
        RoutedExpertComputePolicy::Apportioned;
    prefill_config.moe.routed_phase_policy =
        RoutedExpertPhasePolicy::PrefillApportionedDecodeReplicated;
    prefill_config.moe.routed_decode_assignment_policy =
        RoutedExpertAssignmentPolicy::StaticOwner;
    prefill_config.moe.routed_prefill_assignment_policy =
        RoutedExpertAssignmentPolicy::LeastLoadedResident;
    prefill_config.moe.local_expert_count = -1;
    prefill_config.moe.routed_expert_plan =
        makeLocalTPApportionedOverlayPlan("phase_split_localtp");
    prefill_config.moe.routed_expert_plan->domains[0]
        .routed_compute_policy = RoutedExpertComputePolicy::Replicated;
    prefill_config.moe.routed_expert_plan->domains[0]
        .routed_phase_policy =
        RoutedExpertPhasePolicy::PrefillApportionedDecodeReplicated;
    prefill_config.moe.routed_expert_plan->domains[0]
        .routed_decode_assignment_policy =
        RoutedExpertAssignmentPolicy::StaticOwner;
    prefill_config.moe.routed_expert_plan->domains[0]
        .routed_prefill_assignment_policy =
        RoutedExpertAssignmentPolicy::LeastLoadedResident;
    prefill_config.moe.expert_overlay_runtime_plan =
        resolveMoEExpertOverlayRuntimePlan(
            prefill_config.moe.routed_expert_plan,
            MoEExpertOverlayRuntimeResolverOptions{
                .current_world_rank = 0,
                .validate_mvp_root_reachability = false,
            });
    prefill_config.refreshMoEExecutionPolicy();

    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    auto prefill_buffers = makeActivationBuffers(
        arena,
        /*tokens=*/4,
        prefill_config.d_model,
        prefill_config.moe.num_experts,
        prefill_config.moe.top_k);

    Qwen35MoEGraph prefill_builder(makeNodeTPOverlayModelContext(*prefill_config.moe.routed_expert_plan), nullptr, prefill_config);
    ComputeGraph prefill_graph = prefill_builder.buildFFNGraph(
        layer,
        prefill_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/4,
        /*batch_size=*/1,
        DeviceId::cpu(),
        /*device_state_publication_stream=*/nullptr);

    ASSERT_NE(
        prefill_graph.getNode("layer0_moe_expert_ffn_overlay_fast"),
        nullptr);
    ASSERT_NE(prefill_graph.getNode("layer0_moe_routing"), nullptr);
    const auto *prefill_routing_stage =
        dynamic_cast<const MoERoutingStage *>(
            prefill_graph.getNode("layer0_moe_routing")->stage.get());
    const auto *prefill_expert_stage =
        dynamic_cast<const MoEExpertComputeStage *>(
            prefill_graph
                .getNode("layer0_moe_expert_ffn_overlay_fast")
                ->stage.get());
    ASSERT_NE(prefill_routing_stage, nullptr);
    ASSERT_NE(prefill_expert_stage, nullptr);
    EXPECT_EQ(prefill_routing_stage->hostLogicalRowCountForTesting(), 4)
        << "CPU prefill must publish exact host-owned routing evidence geometry";
    EXPECT_EQ(
        prefill_expert_stage->routedExpertRowExecutionPolicyForTesting(),
        RoutedExpertRowExecutionPolicy::ParticipantAssigned);
    EXPECT_EQ(
        prefill_routing_stage->routedExpertRowExecutionPolicyForTesting(),
        prefill_expert_stage->routedExpertRowExecutionPolicyForTesting())
        << "participant-assigned LLEP routing and expert execution must share one policy";
    EXPECT_TRUE(
        prefill_expert_stage->
            publishesCanonicalRouteContributionsForTesting());
    EXPECT_EQ(
        prefill_expert_stage->canonicalRouteArithmeticPolicyForTesting(),
        MoECanonicalRouteArithmeticPolicy::
            UnweightedExpertRowThenOrderedFMA);
    EXPECT_EQ(
        prefill_expert_stage->canonicalRoutePublicationLayoutForTesting(),
        MoECanonicalRoutePublicationLayout::PackedIndexedRouteRows);
    ASSERT_NE(
        prefill_graph.getNode("layer0_moe_canonical_routes_gather_to_root"),
        nullptr)
        << "ordinary CPU prefill must gather only locally owned indexed rows";
    ASSERT_NE(
        prefill_graph.getNode("layer0_moe_canonical_routes_ordered_fma"),
        nullptr)
        << "the fixed root must restore serial router-slot arithmetic";
    ASSERT_NE(
        prefill_graph.getNode("layer0_moe_canonical_routes_broadcast"),
        nullptr)
        << "all participants must receive the compact canonical result";
    EXPECT_EQ(
        prefill_graph.getNode("layer0_moe_canonical_routes_allreduce"),
        nullptr)
        << "dense top-k-scaled route-slot allreduce is retired on CPU";
    EXPECT_EQ(
        prefill_graph.getNode("layer0_moe_expert_overlay_fast_allreduce"),
        nullptr)
        << "participant-local compact sums are ownership-dependent and forbidden";

    GraphConfig verifier_config = prefill_config;
    verifier_config.compute_all_position_logits = true;
    verifier_config.grouped_mtp_verifier = true;
    auto verifier_buffers = makeActivationBuffers(
        arena,
        /*tokens=*/4,
        verifier_config.d_model,
        verifier_config.moe.num_experts,
        verifier_config.moe.top_k);

    Qwen35MoEGraph verifier_builder(makeNodeTPOverlayModelContext(*verifier_config.moe.routed_expert_plan), nullptr, verifier_config);
    ComputeGraph verifier_graph = verifier_builder.buildFFNGraph(
        layer,
        verifier_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/4,
        /*batch_size=*/1,
        DeviceId::cpu(),
        /*device_state_publication_stream=*/nullptr);

    ASSERT_NE(
        verifier_graph.getNode("layer0_moe_expert_ffn_overlay_fast"),
        nullptr);
    ASSERT_NE(verifier_graph.getNode("layer0_moe_routing"), nullptr);
    const auto *verifier_routing_stage =
        dynamic_cast<const MoERoutingStage *>(
            verifier_graph.getNode("layer0_moe_routing")->stage.get());
    const auto *verifier_expert_stage =
        dynamic_cast<const MoEExpertComputeStage *>(
            verifier_graph
                .getNode("layer0_moe_expert_ffn_overlay_fast")
                ->stage.get());
    ASSERT_NE(verifier_routing_stage, nullptr);
    ASSERT_NE(verifier_expert_stage, nullptr);
    EXPECT_EQ(verifier_routing_stage->hostLogicalRowCountForTesting(), 4)
        << "CPU grouped verification must publish exact host-owned routing evidence geometry";
    EXPECT_EQ(
        verifier_expert_stage->routedExpertRowExecutionPolicyForTesting(),
        RoutedExpertRowExecutionPolicy::FullyReplicatedLocal);
    EXPECT_EQ(
        verifier_routing_stage->routedExpertRowExecutionPolicyForTesting(),
        verifier_expert_stage->routedExpertRowExecutionPolicyForTesting())
        << "mirrored MTP routing and expert execution must share one policy";
    EXPECT_EQ(
        verifier_expert_stage->routedExpertAssignmentPolicyForTesting(),
        RoutedExpertAssignmentPolicy::StaticOwner)
        << "Grouped verifier rows consume the explicit decode assignment and "
           "must not inherit ordinary-prefill LLEP from the same domain.";
    EXPECT_FALSE(
        verifier_expert_stage->hasPrefillLLEPTPContextForTesting())
        << "Replicated verifier rows require neither resident assignment nor "
           "current-batch transport wiring.";
    EXPECT_EQ(
        verifier_graph.getNode("layer0_moe_expert_overlay_fast_allreduce"),
        nullptr)
        << "grouped verifier rows are decode and must use complete local replicas";
    EXPECT_EQ(
        verifier_graph.getNode("layer0_moe_canonical_routes_reduce_to_root"),
        nullptr)
        << "replicated verifier execution must not emit routed collectives";
    EXPECT_EQ(
        verifier_graph.getNode("layer0_moe_canonical_routes_gather_to_root"),
        nullptr)
        << "replicated verifier execution must not gather routed rows";
    EXPECT_EQ(
        verifier_graph.getNode("layer0_moe_canonical_routes_broadcast"),
        nullptr)
        << "replicated verifier execution already owns its local result";
}

TEST(Test__Qwen35MoEGraph, ReplicatedOverlayPublishesExplicitRuntimeOwnerMetadata)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t assignment = source.find(
        "expert_params.runtime_decode_has_explicit_owner_metadata =");
    ASSERT_NE(assignment, std::string::npos);
    const size_t assignment_end = source.find(";", assignment);
    ASSERT_NE(assignment_end, std::string::npos);
    const std::string assignment_body =
        source.substr(assignment, assignment_end - assignment);

    EXPECT_NE(
        assignment_body.find(
            "full_local_tp_replicated_overlay_decode_runtime_table"),
        std::string::npos)
        << "Replicated LocalTP banks carry canonical owner and all-participant "
           "residency metadata; the expert stage must consume that bank instead "
           "of synthesizing a contradictory local-only epoch.";
}

TEST(Test__Qwen35MoEGraph, SingleDeviceSharedGateFusesMoECombine)
{
    GraphConfig config = makeMoEConfig();
    std::shared_ptr<PreparedWeightStore> prepared_admission;
    Qwen35MoEGraph graph_builder(config, nullptr);

    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    prepared_admission=admitStandaloneCPUFFN(config,layer,graph_builder);
    layer.shared_expert_gate_inp = arena.fp32({static_cast<size_t>(config.d_model)});
    auto buffers = makeActivationBuffers(arena, /*tokens=*/2, config.d_model,
                                         config.moe.num_experts, config.moe.top_k);

    ComputeGraph graph = graph_builder.buildFFNGraph(
        layer, buffers, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, DeviceId::cpu(),
        /*device_state_publication_stream=*/nullptr);

    ASSERT_NE(graph.getNode("layer0_moe_expert_ffn"), nullptr);
    ASSERT_NE(graph.getNode("layer0_shared_expert_gate"), nullptr);
    EXPECT_EQ(graph.getNode("layer0_moe_combine"), nullptr)
        << "Single-device MoE should fuse shared-expert gating and routed-output combine";

    EXPECT_TRUE(hasDependency(graph, "layer0_shared_expert_gate", "layer0_moe_expert_ffn"));
    EXPECT_TRUE(hasDependency(graph, "layer0_shared_expert_gate", "layer0_shared_expert_ffn"));

    const auto contract = graph.getNode("layer0_shared_expert_gate")->stage->bufferContract();
    EXPECT_TRUE(contractReads(contract, BufferId::MOE_SHARED_EXPERT_OUTPUT));
    EXPECT_TRUE(contractReads(contract, BufferId::MOE_COMBINED_OUTPUT));
    EXPECT_TRUE(contractWrites(contract, BufferId::ATTN_PROJ));
}

/**
 * @brief Require canonical route arithmetic in ordinary CPU NodeTP.
 *
 * This is deliberately the non-overlay graph branch used by the production
 * dual-socket benchmark. Moving an expert between participants must change
 * only which rank publishes a route slot, never the FP32 weighted-add tree.
 */
TEST(Test__Qwen35MoEGraph, ExpertParallelRoutedExpertOutputUsesPackedRootedCanonicalPublicationUnderTP)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cpu()});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.moe.top_k = 2;
    config.moe.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
    config.moe.local_expert_start = 0;
    config.moe.local_expert_count = 1;
    std::shared_ptr<PreparedWeightStore> prepared_admission;
    Qwen35MoEGraph graph_builder(config, nullptr);

    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    prepared_admission=admitStandaloneCPUFFN(config,layer,graph_builder);
    auto buffers = makeActivationBuffers(arena, /*tokens=*/2, config.d_model, config.moe.num_experts, config.moe.top_k);

    ComputeGraph graph = graph_builder.buildFFNGraph(
        layer, buffers, /*layer_idx=*/0, /*seq_len=*/2, /*batch_size=*/1,
        DeviceId::cpu(), /*device_state_publication_stream=*/nullptr);

    ASSERT_NE(graph.getNode("layer0_moe_expert_ffn"), nullptr);
    EXPECT_EQ(graph.getNode("layer0_moe_expert_allreduce"), nullptr)
        << "Participant-local compact output must never be a CPU collective operand";
    ASSERT_NE(graph.getNode("layer0_moe_canonical_routes_gather_to_root"), nullptr)
        << "Expert-ID-apportioned CPU MoE must gather sparse indexed route rows";
    ASSERT_NE(graph.getNode("layer0_moe_canonical_routes_ordered_fma"), nullptr)
        << "The fixed root must restore serial increasing-slot arithmetic";
    ASSERT_NE(graph.getNode("layer0_moe_canonical_routes_broadcast"), nullptr)
        << "The compact canonical output must be broadcast to every participant";
    EXPECT_EQ(graph.getNode("layer0_moe_canonical_routes_allreduce"), nullptr)
        << "CPU must not transport dense zero-filled route slots";
    ASSERT_NE(graph.getNode("layer0_moe_combine"), nullptr);

    EXPECT_TRUE(hasDependency(
        graph,
        "layer0_moe_canonical_routes_gather_to_root",
        "layer0_moe_expert_ffn"));
    EXPECT_TRUE(hasDependency(
        graph,
        "layer0_moe_canonical_routes_ordered_fma",
        "layer0_moe_canonical_routes_gather_to_root"));
    EXPECT_TRUE(hasDependency(
        graph,
        "layer0_moe_canonical_routes_broadcast",
        "layer0_moe_canonical_routes_ordered_fma"));
    EXPECT_TRUE(hasDependency(
        graph,
        "layer0_moe_combine",
        "layer0_moe_canonical_routes_broadcast"));

    const auto *expert_stage = dynamic_cast<const MoEExpertComputeStage *>(
        graph.getNode("layer0_moe_expert_ffn")->stage.get());
    const auto *gather_stage =
        dynamic_cast<const MoECanonicalRouteGatherStage *>(
            graph.getNode("layer0_moe_canonical_routes_gather_to_root")
                ->stage.get());
    const auto *reduce_stage =
        dynamic_cast<const MoECanonicalRouteReduceStage *>(
            graph.getNode("layer0_moe_canonical_routes_ordered_fma")
                ->stage.get());
    const auto *broadcast_stage =
        dynamic_cast<const MoECanonicalOutputBroadcastStage *>(
            graph.getNode("layer0_moe_canonical_routes_broadcast")
                ->stage.get());
    ASSERT_NE(expert_stage, nullptr);
    ASSERT_NE(gather_stage, nullptr);
    ASSERT_NE(reduce_stage, nullptr);
    ASSERT_NE(broadcast_stage, nullptr);
    EXPECT_TRUE(
        expert_stage->publishesCanonicalRouteContributionsForTesting());
    EXPECT_EQ(
        expert_stage->canonicalRouteArithmeticPolicyForTesting(),
        MoECanonicalRouteArithmeticPolicy::
            UnweightedExpertRowThenOrderedFMA);
    EXPECT_EQ(
        expert_stage->canonicalRoutePublicationLayoutForTesting(),
        MoECanonicalRoutePublicationLayout::PackedIndexedRouteRows);
    EXPECT_EQ(gather_stage->params().root_participant, 0);
    EXPECT_EQ(gather_stage->params().packed_route_records,
              buffers.get(buffers.idFor(
                  BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS)));
    EXPECT_EQ(
        reduce_stage->params().reduction_role,
        MoECanonicalRouteReductionRole::RootOwner);
    EXPECT_EQ(
        reduce_stage->params().canonical_route_layout,
        MoECanonicalRoutePublicationLayout::PackedIndexedRouteRows);
    EXPECT_EQ(
        reduce_stage->params().routing_weights,
        buffers.get(buffers.idFor(BufferId::MOE_EXPERT_WEIGHTS)));
    EXPECT_EQ(broadcast_stage->params().root_participant, 0);
    EXPECT_EQ(broadcast_stage->params().output,
              buffers.get(buffers.idFor(BufferId::MOE_COMBINED_OUTPUT)));
}

/**
 * @test Actual graph lowering keeps two logical CPU owners distinct on one DeviceId.
 *
 * The existing small real CPU graph builder prepares ordinary expert views and
 * exposes its native compute stage metadata. Reversing the dense LocalTP order
 * proves that a graph index is not a global expert-owner id: exact endpoint
 * identity must select the original owner-map mask and residency participant.
 * No model, GPU, mocked selector or production inference loop is involved.
 */
TEST(Test__Qwen35MoEGraph, LocalTPGraphParticipantLookupUsesExactCPUIdentity)
{
    const std::array orders{
        std::array{GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)},
        std::array{GlobalDeviceAddress::cpu(1), GlobalDeviceAddress::cpu(0)}};
    for (const auto &order : orders)
        for (int child = 0; child < 2; ++child)
        {
            SCOPED_TRACE(order[child].toString());
            auto tp_ctx = std::make_unique<MockLocalTPContext>();
            tp_ctx->setDevices({order[0], order[1]});
            tp_ctx->setBackend(CollectiveBackendType::HOST);
            auto config = makeMoEConfig(tp_ctx.get());
            config.tp_device_idx = config.local_rank = child;
            config.moe.routed_expert_plan = makeLocalTPApportionedOverlayPlan("cpu_graph_scope");
            config.moe.expert_overlay_runtime_plan = resolveMoEExpertOverlayRuntimePlan(
                config.moe.routed_expert_plan,
                MoEExpertOverlayRuntimeResolverOptions{
                    .current_world_rank = 0, .validate_mvp_root_reachability = false});
            Qwen35MoEGraph builder(makeNodeTPOverlayModelContext(*config.moe.routed_expert_plan), nullptr, config);
            TensorArena arena;
            auto layer = makeMoELayerWeights(arena);
            auto buffers = makeActivationBuffers(arena, 2, config.d_model,
                config.moe.num_experts, config.moe.top_k);
            const auto graph = builder.buildFFNGraph(layer, buffers, 0, 2, 1, DeviceId::cpu(), nullptr);
            const auto *node = graph.getNode("layer0_moe_expert_ffn_overlay_fast");
            ASSERT_NE(node, nullptr);
            const auto *stage = dynamic_cast<const MoEExpertComputeStage *>(node->stage.get());
            ASSERT_NE(stage, nullptr);
            const int owner = order[child].numa_node;
            ASSERT_TRUE(owner == 0 || owner == 1);
            EXPECT_EQ(stage->replicaParticipantForTesting(), owner);
            EXPECT_EQ(stage->expertMaskForTesting(), owner == 0
                ? (std::vector<bool>{true, false}) : (std::vector<bool>{false, true}));
        }
}

/** @test Missing, foreign and stale LocalTP endpoint proofs cannot select the first shared CPU DeviceId. */
TEST(Test__Qwen35MoEGraph, LocalTPGraphParticipantLookupRejectsUnownedEndpoint)
{
    for (int invalid = 0; invalid < 3; ++invalid)
    {
        SCOPED_TRACE(invalid);
        auto context = std::make_unique<MockLocalTPContext>();
        context->setDevices({GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(invalid == 1 ? 2 : 1)});
        context->setBackend(CollectiveBackendType::HOST);
        auto config = makeMoEConfig(invalid == 0 ? nullptr : context.get());
        config.tp_device_idx = config.local_rank = invalid == 2 ? 2 : 1;
        config.moe.routed_expert_plan = makeLocalTPApportionedOverlayPlan("cpu_graph_scope_negative");
        config.moe.expert_overlay_runtime_plan = resolveMoEExpertOverlayRuntimePlan(
            config.moe.routed_expert_plan,
            MoEExpertOverlayRuntimeResolverOptions{
                .current_world_rank = 0, .validate_mvp_root_reachability = false});
        Qwen35MoEGraph builder(makeNodeTPOverlayModelContext(*config.moe.routed_expert_plan), nullptr, config);
        TensorArena arena;
        auto layer = makeMoELayerWeights(arena);
        auto buffers = makeActivationBuffers(arena, 2, config.d_model,
            config.moe.num_experts, config.moe.top_k);
        EXPECT_THROW((void)builder.buildFFNGraph(layer, buffers, 0, 2, 1, DeviceId::cpu(), nullptr),
            std::invalid_argument);
    }
}

/**
 * @brief Keep LocalTP routed and shared reductions serial-decode equivalent.
 *
 * Participant-local routed sums are themselves ownership-dependent: moving an
 * expert changes which FP32 additions happen before the collective. CPU
 * LocalTP therefore publishes sparse indexed raw rows, gathers them to one
 * fixed root, performs the serial increasing-slot weighted FMA fold once, and
 * broadcasts only the compact result. The shared branch remains separately
 * reduced so routed and shared arithmetic are not reassociated either.
 */
TEST(Test__Qwen35MoEGraph, LocalTPApportionedOverlayUsesPackedRootedCanonicalArithmetic)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.moe.routed_expert_plan = makeLocalTPApportionedOverlayPlan("hot_localtp");
    config.moe.expert_overlay_runtime_plan = resolveMoEExpertOverlayRuntimePlan(
        config.moe.routed_expert_plan,
        MoEExpertOverlayRuntimeResolverOptions{
            .current_world_rank = 0,
            .validate_mvp_root_reachability = false,
        });

    Qwen35MoEGraph graph_builder(makeNodeTPOverlayModelContext(*config.moe.routed_expert_plan), nullptr, config);

    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    layer.shared_expert_gate_inp = arena.fp32({static_cast<size_t>(config.d_model)});
    auto buffers = makeActivationBuffers(arena, /*tokens=*/2, config.d_model,
                                         config.moe.num_experts, config.moe.top_k);

    ComputeGraph graph = graph_builder.buildFFNGraph(
        layer, buffers, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, DeviceId::cpu(),
        /*device_state_publication_stream=*/nullptr);

    ASSERT_NE(graph.getNode("layer0_moe_expert_ffn_overlay_fast"), nullptr);
    ASSERT_NE(graph.getNode("layer0_shared_expert_gate"), nullptr);
    ASSERT_NE(graph.getNode("layer0_moe_canonical_routes_gather_to_root"), nullptr);
    ASSERT_NE(graph.getNode("layer0_moe_canonical_routes_ordered_fma"), nullptr);
    ASSERT_NE(graph.getNode("layer0_moe_canonical_routes_broadcast"), nullptr);
    ASSERT_NE(graph.getNode("layer0_shared_expert_allreduce"), nullptr);
    ASSERT_NE(graph.getNode("layer0_moe_combine"), nullptr);
    EXPECT_EQ(graph.getNode("layer0_moe_expert_overlay_fast_allreduce"), nullptr)
        << "The graph must never collectively reduce ownership-shaped compact sums";
    EXPECT_EQ(graph.getNode("layer0_moe_combined_allreduce"), nullptr)
        << "A combined-partial collective would reassociate routed and shared FP32 sums";

    EXPECT_TRUE(hasDependency(
        graph,
        "layer0_moe_canonical_routes_gather_to_root",
        "layer0_moe_expert_ffn_overlay_fast"));
    EXPECT_TRUE(hasDependency(
        graph,
        "layer0_moe_canonical_routes_ordered_fma",
        "layer0_moe_canonical_routes_gather_to_root"));
    EXPECT_TRUE(hasDependency(
        graph,
        "layer0_moe_canonical_routes_broadcast",
        "layer0_moe_canonical_routes_ordered_fma"));
    EXPECT_TRUE(hasDependency(
        graph, "layer0_shared_expert_allreduce", "layer0_shared_expert_ffn"));
    EXPECT_TRUE(hasDependency(
        graph, "layer0_shared_expert_gate", "layer0_shared_expert_allreduce"));
    EXPECT_TRUE(hasDependency(
        graph, "layer0_moe_combine", "layer0_moe_canonical_routes_broadcast"));
    EXPECT_TRUE(hasDependency(
        graph, "layer0_moe_combine", "layer0_shared_expert_gate"));

    const auto *expert_stage = dynamic_cast<const MoEExpertComputeStage *>(
        graph.getNode("layer0_moe_expert_ffn_overlay_fast")->stage.get());
    ASSERT_NE(expert_stage, nullptr);
    EXPECT_TRUE(
        expert_stage->publishesCanonicalRouteContributionsForTesting());
    EXPECT_EQ(
        expert_stage->canonicalRouteArithmeticPolicyForTesting(),
        MoECanonicalRouteArithmeticPolicy::
            UnweightedExpertRowThenOrderedFMA);
    EXPECT_EQ(
        expert_stage->canonicalRoutePublicationLayoutForTesting(),
        MoECanonicalRoutePublicationLayout::PackedIndexedRouteRows);

    const auto *route_reduce_stage =
        dynamic_cast<const MoECanonicalRouteReduceStage *>(
            graph.getNode("layer0_moe_canonical_routes_ordered_fma")
                ->stage.get());
    ASSERT_NE(route_reduce_stage, nullptr);
    EXPECT_EQ(
        route_reduce_stage->params().canonical_route_arithmetic,
        MoECanonicalRouteArithmeticPolicy::
            UnweightedExpertRowThenOrderedFMA);
    EXPECT_EQ(
        route_reduce_stage->params().reduction_role,
        MoECanonicalRouteReductionRole::RootOwner);
    EXPECT_EQ(
        route_reduce_stage->params().canonical_route_layout,
        MoECanonicalRoutePublicationLayout::PackedIndexedRouteRows);
    EXPECT_EQ(route_reduce_stage->coherencePolicy(), CoherencePolicy::FULL);

    const auto expert_contract = expert_stage->bufferContract();
    EXPECT_TRUE(contractWrites(
        expert_contract,
        BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS));
    const auto route_reduce_contract = route_reduce_stage->bufferContract();
    EXPECT_TRUE(contractReads(
        route_reduce_contract,
        BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS));
    EXPECT_TRUE(contractReads(
        route_reduce_contract,
        BufferId::MOE_EXPERT_WEIGHTS));
    EXPECT_TRUE(contractWrites(
        route_reduce_contract,
        BufferId::MOE_COMBINED_OUTPUT));

    const auto gate_contract = graph.getNode("layer0_shared_expert_gate")->stage->bufferContract();
    EXPECT_TRUE(contractReads(gate_contract, BufferId::MOE_SHARED_EXPERT_OUTPUT));
    EXPECT_TRUE(contractWrites(gate_contract, BufferId::MOE_SHARED_EXPERT_OUTPUT));

    const auto combine_contract = graph.getNode("layer0_moe_combine")->stage->bufferContract();
    EXPECT_TRUE(contractReads(combine_contract, BufferId::MOE_COMBINED_OUTPUT));
    EXPECT_TRUE(contractReads(combine_contract, BufferId::MOE_SHARED_EXPERT_OUTPUT));
    EXPECT_TRUE(contractWrites(combine_contract, BufferId::ATTN_PROJ));
}

TEST(Test__Qwen35MoEGraph, DenseTPDisabledKeepsExpertParticipantAllreduceOnly)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    {
        GraphConfig dense_config = makeMoEConfig(tp_ctx.get());
        dense_config.dense_tp_enabled = false;
        dense_config.ffn_column_parallel = true;

        Qwen35MoEGraph graph_builder(dense_config, nullptr);

        TensorArena arena;
        auto layer = makeDenseFFNLayerWeights(arena, dense_config);
        auto buffers = makeDenseFFNBuffers(arena, /*tokens=*/2, dense_config);

        ComputeGraph graph = graph_builder.buildFFNGraph(
            layer, buffers, /*layer_idx=*/0, /*seq_len=*/2,
            /*batch_size=*/1, DeviceId::cpu(),
            /*device_state_publication_stream=*/nullptr);

        ASSERT_NE(graph.getNode("layer0_down_proj"), nullptr);
        EXPECT_EQ(graph.getNode("layer0_down_allreduce"), nullptr)
            << "A LocalTP context used only for MoE expert participants must not make dense FFN emit TP allreduce";
    }

    {
        GraphConfig moe_config = makeMoEConfig(tp_ctx.get());
        moe_config.dense_tp_enabled = false;
        moe_config.moe.routed_expert_plan = makeLocalTPApportionedOverlayPlan("hot_localtp");
        moe_config.moe.expert_overlay_runtime_plan = resolveMoEExpertOverlayRuntimePlan(
            moe_config.moe.routed_expert_plan,
            MoEExpertOverlayRuntimeResolverOptions{
                .current_world_rank = 0,
                .validate_mvp_root_reachability = false,
            });

        Qwen35MoEGraph graph_builder(makeNodeTPOverlayModelContext(*moe_config.moe.routed_expert_plan), nullptr, moe_config);

        TensorArena arena;
        auto layer = makeMoELayerWeights(arena);
        layer.shared_expert_gate_inp = arena.fp32({static_cast<size_t>(moe_config.d_model)});
        auto buffers = makeActivationBuffers(arena, /*tokens=*/2, moe_config.d_model,
                                             moe_config.moe.num_experts, moe_config.moe.top_k);

        ComputeGraph graph = graph_builder.buildFFNGraph(
            layer, buffers, /*layer_idx=*/0, /*seq_len=*/2,
            /*batch_size=*/1, DeviceId::cpu(),
            /*device_state_publication_stream=*/nullptr);

        ASSERT_NE(graph.getNode("layer0_moe_expert_ffn_overlay_fast"), nullptr);
        EXPECT_EQ(graph.getNode("layer0_moe_expert_overlay_fast_allreduce"), nullptr)
            << "Ownership-shaped compact sums are forbidden even when dense TP is disabled";
        EXPECT_NE(
            graph.getNode("layer0_moe_canonical_routes_gather_to_root"),
            nullptr)
            << "Sparse MoE route transport must remain active even when dense TP is disabled";
        EXPECT_NE(graph.getNode("layer0_moe_canonical_routes_ordered_fma"), nullptr)
            << "The fixed root must reconstruct the serial route arithmetic";
        EXPECT_NE(
            graph.getNode("layer0_moe_canonical_routes_broadcast"),
            nullptr)
            << "The compact canonical result must reach every participant";
        EXPECT_EQ(graph.getNode("layer0_moe_combined_allreduce"), nullptr)
            << "Dense-TP-disabled overlays keep shared experts replicated; only routed expert partials may be allreduced";
        EXPECT_EQ(graph.getNode("layer0_shared_expert_allreduce"), nullptr)
            << "Shared expert output is replicated when dense TP is disabled";
        EXPECT_EQ(graph.getNode("layer0_moe_combine"), nullptr)
            << "The local shared gate can combine with the already-reduced routed expert output";
        EXPECT_TRUE(hasDependency(
            graph, "layer0_shared_expert_gate", "layer0_moe_canonical_routes_broadcast"));
        EXPECT_TRUE(hasDependency(
            graph, "layer0_shared_expert_gate", "layer0_shared_expert_ffn"));

        const auto gate_contract = graph.getNode("layer0_shared_expert_gate")->stage->bufferContract();
        EXPECT_TRUE(contractReads(gate_contract, BufferId::MOE_COMBINED_OUTPUT));
        EXPECT_TRUE(contractWrites(gate_contract, BufferId::ATTN_PROJ));
        EXPECT_EQ(graph.getNode("layer0_down_allreduce"), nullptr);
    }
}

TEST(Test__Qwen35MoEGraph, DenseDecodeReplicatedSuppressesDenseFFNAllreduceOnlyForDecode)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.ffn_column_parallel = true;

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setDecodeReplicatedDenseWeightBindings(makeDecodeDenseBindingSource());

    TensorArena arena;
    auto layer = makeDenseFFNLayerWeights(arena, config);

    auto decode_buffers = makeDenseFFNBuffers(arena, /*tokens=*/1, config);
    ComputeGraph decode_graph = graph_builder.buildFFNGraphForTokenCount(
        layer, decode_buffers, /*layer_idx=*/0, /*seq_len=*/1,
        /*batch_size=*/1, DeviceId::cpu());

    ASSERT_NE(decode_graph.getNode("layer0_down_proj"), nullptr);
    EXPECT_EQ(decode_graph.getNode("layer0_down_allreduce"), nullptr)
        << "Replicated dense decode owns full dense weights on every participant and should not allreduce dense FFN output";

    auto prefill_buffers = makeDenseFFNBuffers(arena, /*tokens=*/2, config);
    ComputeGraph prefill_graph = graph_builder.buildFFNGraphForTokenCount(
        layer, prefill_buffers, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, DeviceId::cpu());

    ASSERT_NE(prefill_graph.getNode("layer0_down_proj"), nullptr);
    EXPECT_NE(prefill_graph.getNode("layer0_down_allreduce"), nullptr)
        << "Prefill remains dense-TP partial compute and must keep the dense FFN allreduce";
}

/**
 * @brief Replicated decode keeps the always-on shared expert device-local.
 *
 * The phase-split weight plan materializes complete shared-expert gate/up/down
 * tensors on every LocalTP participant. Summing those complete outputs would
 * both waste one collective per MoE layer and multiply the shared branch by
 * TP degree. Every supported MTP verifier row count must therefore omit the
 * shared allreduce, while an equally small typed prefill must retain it because
 * prefill still binds the tensor-parallel shared-expert weight view.
 */
TEST(Test__Qwen35MoEGraph,
     DenseDecodeReplicatedSharedExpertIsCollectiveFreeAndMTotal)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices(
        {GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.ffn_column_parallel = true;
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 15;

    std::shared_ptr<PreparedWeightStore> prepared_admission;

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setDecodeReplicatedDenseWeightBindings(
        makeDecodeDenseBindingSource());

    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    prepared_admission=admitStandaloneCPUFFN(config,layer,graph_builder);
    layer.shared_expert_gate_inp =
        arena.fp32({static_cast<size_t>(config.d_model)});

    for (int m = 1; m <= 16; ++m)
    {
        SCOPED_TRACE("decode_verifier_m=" + std::to_string(m));
        auto buffers = makeActivationBuffers(
            arena,
            m,
            config.d_model,
            config.moe.num_experts,
            config.moe.top_k);
        ComputeGraph graph = graph_builder.buildFFNGraphForPhase(
            layer,
            buffers,
            /*layer_idx=*/0,
            /*seq_len=*/m,
            /*batch_size=*/1,
            DeviceId::cpu(),
            ForwardExecutionPhase::Decode);

        ASSERT_NE(graph.getNode("layer0_shared_expert_ffn"), nullptr);
        EXPECT_EQ(graph.getNode("layer0_shared_expert_allreduce"), nullptr)
            << "Replicated decode already owns a complete shared-expert row";
        EXPECT_EQ(graph.getNode("layer0_moe_combine"), nullptr)
            << "Collective-free shared decode should fuse gate and routed combine";
        EXPECT_TRUE(hasDependency(
            graph,
            "layer0_shared_expert_gate",
            "layer0_shared_expert_ffn"));
        EXPECT_TRUE(hasDependency(
            graph,
            "layer0_shared_expert_gate",
            "layer0_moe_expert_ffn"));
    }

    constexpr int kShortPrefillRows = 5;
    auto prefill_buffers = makeActivationBuffers(
        arena,
        kShortPrefillRows,
        config.d_model,
        config.moe.num_experts,
        config.moe.top_k);
    ComputeGraph prefill_graph = graph_builder.buildFFNGraphForPhase(
        layer,
        prefill_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/kShortPrefillRows,
        /*batch_size=*/1,
        DeviceId::cpu(),
        ForwardExecutionPhase::Prefill);

    EXPECT_NE(
        prefill_graph.getNode("layer0_shared_expert_allreduce"),
        nullptr)
        << "Typed prefill remains tensor parallel even when M fits verifier capacity";
}

/**
 * @brief ROCm replicated decode uses one canonical slot allreduce per MoE layer.
 *
 * This regression locks down the production graph shape selected by the
 * measured four-device transport result. All participants fold the same
 * original-order slot bank, so no root-only arithmetic or compact return
 * broadcast remains in the transaction.
 * The construction fixture materializes real ROCm epoch/ticket setup storage,
 * but its mock TP context and metadata-only expert engines do not execute the
 * declared collective. Admit the exact epoch BOM on the original model owner
 * before graph construction rather than bypassing its materialization guard.
 */
TEST(Test__Qwen35MoEGraph,
     ROCmPhaseSplitDecodeUsesCanonicalRouteSlotAllreduce)
{
    std::vector<GlobalDeviceAddress> devices;
    for (int ordinal = 0; ordinal < 4; ++ordinal)
        devices.push_back(GlobalDeviceAddress::rocm(ordinal));

    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices(devices);
    tp_ctx->setBackend(CollectiveBackendType::RCCL);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.default_device = DeviceId::rocm(0);
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.ffn_column_parallel = true;
    config.moe.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
    config.moe.local_expert_count = -1;
    // This fixture proves only the immutable decode publication policy.  Do
    // not implicitly request the production-default Dynamic controller: that
    // authority has its own lifecycle tests and is unrelated to whether one
    // complete captured publication uses allreduce or rooted collectives.
    config.moe.rebalance_config.mode = MoERebalanceRuntimeMode::Off;
    config.moe.routed_expert_plan =
        makeROCmPhaseSplitApportionedOverlayPlan("rocm_phase_split");
    config.moe.expert_overlay_runtime_plan =
        resolveMoEExpertOverlayRuntimePlan(
            config.moe.routed_expert_plan,
            MoEExpertOverlayRuntimeResolverOptions{
                .current_world_rank = 0,
                .validate_mvp_root_reachability = false,
            });
    config.refreshMoEExecutionPolicy();

    const auto model_ctx =
        makeNodeTPOverlayModelContext(*config.moe.routed_expert_plan);
    const auto manager = model_ctx->concreteWeightManager();
    ASSERT_NE(manager, nullptr);
    ASSERT_FALSE(manager->physicalMemoryAuthority());
    const auto epoch_declaration = admitEpochArenaForTest({
        .device_id = config.default_device,
        .request_slot_capacity = 1u,
    });
    const auto memory = epoch_declaration.memory_authority;
    ASSERT_NE(memory, nullptr);
    manager->installPhysicalMemoryAuthority(memory);
    ASSERT_EQ(manager->physicalMemoryAuthority(), memory);
    TestableQwen35MoEGraph graph_builder(model_ctx, nullptr, config);
    graph_builder.setDecodeReplicatedDenseWeightBindings(
        makeDecodeDenseBindingSource());

    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    layer.shared_expert_gate_inp =
        arena.fp32({static_cast<size_t>(config.d_model)});
    auto buffers = makeActivationBuffers(
        arena,
        /*tokens=*/1,
        config.d_model,
        config.moe.num_experts,
        config.moe.top_k);
    ScopedGPUStream publication_stream(DeviceId::rocm(0));
    ComputeGraph graph = graph_builder.buildFFNGraphForPhase(
        layer,
        buffers,
        /*layer_idx=*/0,
        /*seq_len=*/1,
        /*batch_size=*/1,
        DeviceId::rocm(0),
        ForwardExecutionPhase::Decode,
        publication_stream.get());

    EXPECT_EQ(memory->claimedBytes(config.default_device,
        PhysicalMemoryOwner::ExecutionWorkspace,
        PhysicalMemoryMaterializationKind::NewAllocation),
        DeviceMoEOverlayEpochArena::allocationBytesForSlots(1u));
    ASSERT_NE(
        graph.getNode("layer0_moe_canonical_routes_allreduce"),
        nullptr);
    const auto *allreduce_stage = dynamic_cast<const TPAllreduceStage *>(
        graph.getNode("layer0_moe_canonical_routes_allreduce")->stage.get());
    ASSERT_NE(allreduce_stage, nullptr);
    EXPECT_EQ(
        allreduce_stage->getArithmeticPolicy(),
        TPAllreduceArithmeticPolicy::NativeCollective);
    EXPECT_EQ(allreduce_stage->getPrecision(), "fp32");
    ASSERT_NE(
        graph.getNode("layer0_moe_canonical_routes_reduce"),
        nullptr);
    EXPECT_EQ(
        graph.getNode("layer0_moe_canonical_routes_reduce_to_root"),
        nullptr);
    EXPECT_EQ(
        graph.getNode("layer0_moe_canonical_routes_broadcast"),
        nullptr);
    EXPECT_TRUE(hasDependency(
        graph,
        "layer0_moe_canonical_routes_reduce",
        "layer0_moe_canonical_routes_allreduce"));

    const auto *reduce_stage =
        dynamic_cast<const MoECanonicalRouteReduceStage *>(
            graph.getNode("layer0_moe_canonical_routes_reduce")
                ->stage.get());
    ASSERT_NE(reduce_stage, nullptr);
    EXPECT_EQ(
        reduce_stage->params().reduction_role,
        MoECanonicalRouteReductionRole::AllreduceParticipant);
    EXPECT_EQ(
        reduce_stage->params().canonical_route_arithmetic,
        MoECanonicalRouteArithmeticPolicy::
            PreweightedContributionThenOrderedAdd);
    ASSERT_TRUE(
        getROCmBackend()->synchronizeStream(publication_stream.get(), 0));
}

TEST(Test__Qwen35MoEGraph, DecodeMirroredEmbeddingSuppressesOnlyDecodeEmbeddingAllreduce)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.n_layers = 0;
    config.total_n_layers = 0;
    config.dense_tp_enabled = true;
    config.dense_tp_decode_mirrored_embedding = true;

    TestableQwen35MoEGraph graph_builder(config, nullptr);

    TensorArena arena;
    TensorBase *base_embedding = arena.fp32({8, 4});
    TensorBase *decode_embedding = arena.fp32({16, 4});
    TensorBase *final_norm = arena.fp32({4});
    TensorBase *lm_head = arena.fp32({16, 4});

    WeightBinding base_embedding_binding;
    base_embedding_binding.tensor = base_embedding;
    WeightBinding decode_embedding_binding;
    decode_embedding_binding.tensor = decode_embedding;
    WeightBinding final_norm_binding;
    final_norm_binding.tensor = final_norm;
    WeightBinding lm_head_binding;
    lm_head_binding.tensor = lm_head;

    ModelWeightBindings base_bindings;
    base_bindings.embedding_table = &base_embedding_binding;
    base_bindings.final_norm = &final_norm_binding;
    base_bindings.lm_head = &lm_head_binding;
    base_bindings.get_layer_weights = [](int)
    {
        return LayerWeightBindings{};
    };

    ModelWeightBindings decode_bindings;
    decode_bindings.embedding_table = &decode_embedding_binding;

    graph_builder.setWeightBindings(base_bindings);
    graph_builder.setDecodeReplicatedDenseWeightBindings(decode_bindings);

    ModelBuffers buffers;
    buffers.current_hidden = arena.fp32({2, 4});
    buffers.logits = arena.fp32({2, 16});
    buffers.layer_buffers.normalized = arena.fp32({2, 4});
    graph_builder.setBuffers(buffers);

    int decode_token = 3;
    int decode_position = 0;
    ForwardInput decode_input;
    decode_input.token_ids = &decode_token;
    decode_input.position_ids = &decode_position;
    decode_input.seq_len = 1;
    decode_input.batch_size = 1;
    decode_input.execution_phase = ForwardExecutionPhase::Decode;
    ForwardOutput decode_output;
    ComputeGraph decode_graph = graph_builder.buildFullForwardGraph(decode_input, decode_output);

    EXPECT_NE(decode_graph.getNode("embedding"), nullptr);
    EXPECT_EQ(decode_graph.getNode("embedding_allreduce"), nullptr)
        << "Decode mirrored embedding should use the full vocab table and skip the tiny embedding allreduce";
    EXPECT_NE(decode_graph.getNode("lm_head"), nullptr)
        << "The policy should not suppress the rest of the dense graph";

    int prefill_tokens[] = {3, 4};
    int prefill_positions[] = {0, 1};
    ForwardInput prefill_input;
    prefill_input.token_ids = prefill_tokens;
    prefill_input.position_ids = prefill_positions;
    prefill_input.seq_len = 2;
    prefill_input.batch_size = 1;
    prefill_input.execution_phase = ForwardExecutionPhase::Prefill;
    ForwardOutput prefill_output;
    ComputeGraph prefill_graph = graph_builder.buildFullForwardGraph(prefill_input, prefill_output);

    EXPECT_NE(prefill_graph.getNode("embedding_allreduce"), nullptr)
        << "Prefill still uses the sharded base embedding table and must keep the embedding allreduce";

    // Explicit Prefill1 has the same row count as Decode but keeps vocabulary
    // sharding. This proves the graph-side placement premise of snapshot policy.
    prefill_input.seq_len = 1;
    ForwardOutput one_row_prefill_output;
    auto one_row_prefill_graph = graph_builder.buildFullForwardGraph(prefill_input, one_row_prefill_output);
    EXPECT_NE(one_row_prefill_graph.getNode("embedding_allreduce"), nullptr)
        << "Mirrored embedding placement follows typed Decode, never a one-row heuristic";
    const auto *prefill_embedding_node = one_row_prefill_graph.getNode("embedding");
    ASSERT_NE(prefill_embedding_node, nullptr);
    const auto &prefill_embedding_dump = prefill_embedding_node->stage->getDumpInfo();
    ASSERT_EQ(prefill_embedding_dump.weights.size(), 1u);
    EXPECT_EQ(prefill_embedding_dump.weights.front().tensor, base_embedding)
        << "Prefill1 must bind the actual sharded base table, not merely insert a collective";
    ForwardOutput decode_after_prefill_output;
    auto decode_after_prefill_graph = graph_builder.buildFullForwardGraph(decode_input, decode_after_prefill_output);
    EXPECT_EQ(decode_after_prefill_graph.getNode("embedding_allreduce"), nullptr)
        << "Returning from Prefill1 must restore the full-vocabulary Decode lookup";
    const auto *decode_embedding_node = decode_after_prefill_graph.getNode("embedding");
    ASSERT_NE(decode_embedding_node, nullptr);
    const auto &decode_embedding_dump = decode_embedding_node->stage->getDumpInfo();
    ASSERT_EQ(decode_embedding_dump.weights.size(), 1u);
    EXPECT_EQ(decode_embedding_dump.weights.front().tensor, decode_embedding)
        << "Mirror-only Decode must bind the full-vocabulary weight authority";
}

TEST(Test__Qwen35MoEGraph, DenseDecodeReplicatedPrefillKeepsShardedAttentionState)
{
    GraphConfig config = makeMoEConfig();
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;

    TensorArena arena;
    TensorBase *base_wq_tensor = arena.fp32({4, 4});
    TensorBase *base_gdn_gate_tensor = arena.fp32({4, 4});
    TensorBase *base_down_tensor = arena.fp32({4, 8});
    TensorBase *replicated_wq_tensor = arena.fp32({8, 4});
    TensorBase *replicated_gdn_gate_tensor = arena.fp32({8, 4});
    TensorBase *replicated_down_tensor = arena.fp32({4, 8});

    WeightBinding base_wq;
    base_wq.tensor = base_wq_tensor;
    WeightBinding base_gdn_gate;
    base_gdn_gate.tensor = base_gdn_gate_tensor;
    WeightBinding base_down;
    base_down.tensor = base_down_tensor;
    WeightBinding replicated_wq;
    replicated_wq.tensor = replicated_wq_tensor;
    WeightBinding replicated_gdn_gate;
    replicated_gdn_gate.tensor = replicated_gdn_gate_tensor;
    WeightBinding replicated_down;
    replicated_down.tensor = replicated_down_tensor;

    ModelWeightBindings base_bindings;
    base_bindings.get_layer_weights = [&](int)
    {
        LayerWeightBindings layer;
        layer.wq = &base_wq;
        layer.attn_gate = &base_gdn_gate;
        layer.down_proj = &base_down;
        return layer;
    };

    ModelWeightBindings replicated_bindings;
    replicated_bindings.get_layer_weights = [&](int)
    {
        LayerWeightBindings layer;
        layer.wq = &replicated_wq;
        layer.attn_gate = &replicated_gdn_gate;
        layer.down_proj = &replicated_down;
        return layer;
    };

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setWeightBindings(base_bindings);
    graph_builder.setDecodeReplicatedDenseWeightBindings(replicated_bindings);

    LayerWeights prefill = graph_builder.selectedLayerWeightsForTokenCount(
        /*layer_idx=*/0, /*total_tokens=*/2);
    EXPECT_EQ(prefill.wq, base_wq_tensor)
        << "Phase-split prefill must keep attention/QKV weights tensor-parallel";
    EXPECT_EQ(prefill.attn_gate, base_gdn_gate_tensor)
        << "Phase-split prefill must keep Qwen3.5 GDN attention-state projections tensor-parallel";
    EXPECT_EQ(prefill.down_proj, base_down_tensor)
        << "Phase-split prefill must keep non-attention dense FFN weights tensor-parallel";

    LayerWeights decode = graph_builder.selectedLayerWeightsForTokenCount(
        /*layer_idx=*/0, /*total_tokens=*/1);
    EXPECT_EQ(decode.wq, replicated_wq_tensor);
    EXPECT_EQ(decode.attn_gate, replicated_gdn_gate_tensor);
    EXPECT_EQ(decode.down_proj, replicated_down_tensor)
        << "Decode uses the full replicated dense set";
}

/** @test Backend-local formats do not create a cross-backend live-state handoff. */
TEST(Test__Qwen35MoEGraph, DenseDecodeReplicatedKeepsStatefulGDNDecodeTPLocal)
{
    using Layout = GDNRecurrenceStateLayout;
    /**
     * @brief Graph metadata only; deliberately advertises no executable GPU state.
     * @details The CPU-backed cache is the existing declarative fixture. Only
     * its recurrence identity is replaced; no state bytes are read or executed.
     */
    struct MetadataOwner final : ITensorGatedDeltaNet
    {
        const Layout format;
        /** @param selected Immutable participant policy being wired into the graph. */
        explicit MetadataOwner(Layout selected) : format(selected) {}
        /** @return The exact inert owner format used by capture identity. */
        Layout recurrenceStateLayout() const noexcept override { return format; }
        /** @return False: this fixture never implements or captures native execution. */
        bool isGPUStateReady(int) const override { return false; }
        /** @brief Any accidental arithmetic execution is a fixture error. */
        bool chunk_forward(const float *, const float *, const float *, const float *,
            const float *, const float *, const float *, float *, float *,
            int, int, int, int, int, bool) override
        { throw std::logic_error("Metadata-only GDN graph owner cannot execute"); }
        /** @brief Any accidental merged arithmetic execution is a fixture error. */
        bool chunkForwardMergedQKV(const float *, int, const float *, const float *,
            const float *, const float *, float *, float *,
            int, int, int, int, int, int, int, bool) override
        { throw std::logic_error("Metadata-only GDN graph owner cannot execute"); }
        /** @brief Any accidental scalar arithmetic execution is a fixture error. */
        bool recurrent_step(const float *, const float *, const float *, const float *,
            const float *, const float *, const float *, float *, float *,
            int, int, int, bool) override
        { throw std::logic_error("Metadata-only GDN graph owner cannot execute"); }
    };
    /** @brief CPU storage with authored placement only; never executable GPU bytes. */
    struct MetadataBank final : FP32Tensor
    {
        DeviceId declared_device;
        /** @brief Own the exact small bank without initializing a device backend. */
        MetadataBank(std::size_t words, DeviceId device)
            : FP32Tensor({1, words}, DeviceId::cpu()), declared_device(device) {}
        /** @return The explicit declarative participant metadata. */
        DeviceId home_device() const override { return declared_device; }
        /** @brief Reject accidental native operand access. */
        void *gpu_data_ptr() override
        { throw std::logic_error("Metadata bank has no native storage"); }
        /** @brief Reject accidental native read-only operand access. */
        const void *gpu_data_ptr() const override
        { throw std::logic_error("Metadata bank has no native storage"); }
    };
    /** @brief Inert convolution owner paired with the inert recurrence owner. */
    struct MetadataConvolution final : CPUShortConvolution
    {
        /** @brief Reject accidental raw arithmetic execution. */
        bool forward(const float *, const float *, const float *, float *, float *,
            int, int, int, bool) override
        { throw std::logic_error("Metadata convolution cannot execute"); }
        /** @brief Reject accidental producer execution. */
        bool forwardPreparedQK(const gdn::ScalarPreparedQKConvolution &) override
        { throw std::logic_error("Metadata convolution cannot execute"); }
    };
    /** @brief One inert declared collective and its actual participant backends. */
    struct Topology
    {
        std::vector<GlobalDeviceAddress> devices;
        CollectiveBackendType backend;
    };
    const std::array topologies{
        Topology{{GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)}, CollectiveBackendType::HOST},
        Topology{{GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::rocm(0)}, CollectiveBackendType::HOST},
        Topology{{GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)}, CollectiveBackendType::HOST},
        Topology{{GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(0)}, CollectiveBackendType::HETEROGENEOUS},
    };
    for (const auto &topology : topologies)
        for (int participant = 0; participant != 2; ++participant)
        {
            const auto device = topology.devices[participant].toLocalDeviceId();
            SCOPED_TRACE(::testing::Message() << "backend=" << static_cast<int>(topology.backend)
                << " device=" << device.toString());
            auto tp_ctx = std::make_unique<MockLocalTPContext>();
            tp_ctx->setDevices(topology.devices);
            tp_ctx->setBackend(topology.backend);
            GraphConfig config = makeGDNTPConfig(tp_ctx.get());
            // Preserve two global/one local value heads with an actual native
            // width; this fixture validates ownership, never executes arithmetic.
            config.gdn.state_size = 64;
            config.gdn.inner_size = 128;
            config.default_device = device;
            config.tp_device_idx = config.local_rank = participant;
            config.head_start = participant;
            config.dense_tp_enabled = true;
            config.dense_tp_decode_replicated = true;

            TensorArena arena;
            LayerWeights base_layer = makeGDNTPLayerWeights(
                arena, config, /*value_heads=*/1, /*row_parallel_out=*/true);
            LayerWeights decode_layer = makeGDNTPLayerWeights(
                arena, config, /*value_heads=*/2, /*row_parallel_out=*/false);

            WeightBinding base_attn_norm = makeTestBinding(base_layer.attn_norm);
            WeightBinding base_qkv = makeTestBinding(base_layer.attn_qkv);
            WeightBinding base_gate = makeTestBinding(base_layer.attn_gate);
            WeightBinding base_alpha = makeTestBinding(base_layer.ssm_alpha);
            WeightBinding base_beta = makeTestBinding(base_layer.ssm_beta);
            WeightBinding base_conv = makeTestBinding(base_layer.ssm_conv1d);
            WeightBinding base_dt = makeTestBinding(base_layer.ssm_dt_bias);
            WeightBinding base_a = makeTestBinding(base_layer.ssm_a);
            WeightBinding base_norm = makeTestBinding(base_layer.ssm_norm);
            WeightBinding base_out = makeTestBinding(base_layer.ssm_out);

            WeightBinding decode_attn_norm = makeTestBinding(decode_layer.attn_norm);
            WeightBinding decode_qkv = makeTestBinding(decode_layer.attn_qkv);
            WeightBinding decode_gate = makeTestBinding(decode_layer.attn_gate);
            WeightBinding decode_alpha = makeTestBinding(decode_layer.ssm_alpha);
            WeightBinding decode_beta = makeTestBinding(decode_layer.ssm_beta);
            WeightBinding decode_conv = makeTestBinding(decode_layer.ssm_conv1d);
            WeightBinding decode_dt = makeTestBinding(decode_layer.ssm_dt_bias);
            WeightBinding decode_a = makeTestBinding(decode_layer.ssm_a);
            WeightBinding decode_norm = makeTestBinding(decode_layer.ssm_norm);
            WeightBinding decode_out = makeTestBinding(decode_layer.ssm_out);

            ModelWeightBindings base_bindings;
            base_bindings.get_layer_weights = [&](int)
            {
                LayerWeightBindings layer;
                layer.attn_norm = &base_attn_norm;
                layer.attn_qkv = &base_qkv;
                layer.attn_gate = &base_gate;
                layer.ssm_alpha = &base_alpha;
                layer.ssm_beta = &base_beta;
                layer.ssm_conv1d = &base_conv;
                layer.ssm_dt_bias = &base_dt;
                layer.ssm_a = &base_a;
                layer.ssm_norm = &base_norm;
                layer.ssm_out = &base_out;
                return layer;
            };

            ModelWeightBindings decode_bindings;
            decode_bindings.get_layer_weights = [&](int)
            {
                LayerWeightBindings layer;
                layer.attn_norm = &decode_attn_norm;
                layer.attn_qkv = &decode_qkv;
                layer.attn_gate = &decode_gate;
                layer.ssm_alpha = &decode_alpha;
                layer.ssm_beta = &decode_beta;
                layer.ssm_conv1d = &decode_conv;
                layer.ssm_dt_bias = &decode_dt;
                layer.ssm_a = &decode_a;
                layer.ssm_norm = &decode_norm;
                layer.ssm_out = &decode_out;
                return layer;
            };

            TestableQwen35MoEGraph graph_builder(config, nullptr);
            graph_builder.setWeightBindings(base_bindings);
            graph_builder.setDecodeReplicatedDenseWeightBindings(decode_bindings);

            auto mpi = std::make_shared<MockMPIContext>(0, 1);
            auto hybrid_config = makeGDNTPHybridConfig(config);
            hybrid_config.local_head_start = participant;
            CPUHybridRingKVCacheFP32 cache(
                hybrid_config,
                *mpi,
                config.n_layers,
                /*batch_size=*/1,
                config.max_seq_len,
                config.n_kv_heads,
                config.head_dim,
                DeviceId::cpu());
            const auto selected = gdnRecurrenceStateLayoutForDevice(device,
                kDefaultCUDAGDNStateLayout, kDefaultROCmGDNStateLayout);
            auto *state = cache.getGDNState(0);
            ASSERT_NE(state, nullptr);
            state->recurrence_layout = selected;
            state->rec_kernel = std::make_shared<MetadataOwner>(selected);
            state->conv_kernel = std::make_shared<MetadataConvolution>();
            for (int rows : {1, 2})
            {
                SCOPED_TRACE(rows);
                ActivationBuffers buffers = makeGDNTPActivationBuffers(arena, rows, config, 1);
                std::unique_ptr<MetadataBank> prepared;
                if (device.is_rocm() && rows == 1)
                {
                    const auto layout = gdn::ScalarPreparedQKLayout::fromHeads(1, 1, 64, 64);
                    prepared = std::make_unique<MetadataBank>(layout.elements, device);
                    buffers.extensions[BufferId::GDN_PREPARED_QK] = prepared.get();
                }
                int positions[2] = {0, 1};
                ComputeGraph graph = graph_builder.buildAttentionGraphForTokenCount(
                    rows == 1 ? decode_layer : base_layer, buffers, 0, rows, 1,
                    &cache, positions, device);
                EXPECT_NE(graph.getNode("layer0_gdn_wo_allreduce"), nullptr);
                EXPECT_TRUE(hasDependency(graph, "layer0_gdn_wo_allreduce", "layer0_gdn_out_proj"));
                EXPECT_EQ(graph.getNode("layer0_gdn_live_state_allgather"), nullptr);
                const auto *node = graph.getNode("layer0_gdn_recurrence");
                ASSERT_NE(node, nullptr);
                const auto *recurrence = dynamic_cast<const GDNRecurrenceStage *>(node->stage.get());
                ASSERT_NE(recurrence, nullptr);
                EXPECT_EQ(recurrence->getParams().n_heads, 1);
                EXPECT_EQ(recurrence->getParams().n_k_heads, 1);
                EXPECT_EQ(recurrence->getParams().kernel, state->rec_kernel.get());
                EXPECT_EQ(recurrence->graphCaptureVariantSignature(),
                    (0x47444e4c00000000ULL | static_cast<uint64_t>(selected)) ^
                        gdnQKCaptureIdentity(recurrence->getParams().qk_contract));
                if (prepared)
                {
                    const auto *binding = std::get_if<GDNPreparedQKBinding>(
                        &recurrence->getParams().qk_contract);
                    ASSERT_NE(binding, nullptr);
                    EXPECT_EQ(binding->storage, prepared.get());
                }
                else
                    EXPECT_TRUE(std::holds_alternative<GDNRawQKInput>(
                        recurrence->getParams().qk_contract));
            }
        }
}

TEST(Test__Qwen35MoEGraph, DenseDecodeReplicatedUsesGDNLiveStateAllGatherWhenAvailable)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});
    tp_ctx->setBackend(CollectiveBackendType::NCCL);

    GraphConfig config = makeGDNTPConfig(tp_ctx.get());
    config.default_device = DeviceId::cuda(0);
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.tp_device_idx = 0;

    TensorArena arena;
    LayerWeights base_layer = makeGDNTPLayerWeights(
        arena, config, /*value_heads=*/1, /*row_parallel_out=*/true);
    LayerWeights decode_layer = makeGDNTPLayerWeights(
        arena, config, /*value_heads=*/2, /*row_parallel_out=*/false);

    WeightBinding base_attn_norm = makeTestBinding(base_layer.attn_norm);
    WeightBinding base_qkv = makeTestBinding(base_layer.attn_qkv);
    WeightBinding base_gate = makeTestBinding(base_layer.attn_gate);
    WeightBinding base_alpha = makeTestBinding(base_layer.ssm_alpha);
    WeightBinding base_beta = makeTestBinding(base_layer.ssm_beta);
    WeightBinding base_conv = makeTestBinding(base_layer.ssm_conv1d);
    WeightBinding base_dt = makeTestBinding(base_layer.ssm_dt_bias);
    WeightBinding base_a = makeTestBinding(base_layer.ssm_a);
    WeightBinding base_norm = makeTestBinding(base_layer.ssm_norm);
    WeightBinding base_out = makeTestBinding(base_layer.ssm_out);

    WeightBinding decode_attn_norm = makeTestBinding(decode_layer.attn_norm);
    WeightBinding decode_qkv = makeTestBinding(decode_layer.attn_qkv);
    WeightBinding decode_gate = makeTestBinding(decode_layer.attn_gate);
    WeightBinding decode_alpha = makeTestBinding(decode_layer.ssm_alpha);
    WeightBinding decode_beta = makeTestBinding(decode_layer.ssm_beta);
    WeightBinding decode_conv = makeTestBinding(decode_layer.ssm_conv1d);
    WeightBinding decode_dt = makeTestBinding(decode_layer.ssm_dt_bias);
    WeightBinding decode_a = makeTestBinding(decode_layer.ssm_a);
    WeightBinding decode_norm = makeTestBinding(decode_layer.ssm_norm);
    WeightBinding decode_out = makeTestBinding(decode_layer.ssm_out);

    ModelWeightBindings base_bindings;
    base_bindings.get_layer_weights = [&](int)
    {
        LayerWeightBindings layer;
        layer.attn_norm = &base_attn_norm;
        layer.attn_qkv = &base_qkv;
        layer.attn_gate = &base_gate;
        layer.ssm_alpha = &base_alpha;
        layer.ssm_beta = &base_beta;
        layer.ssm_conv1d = &base_conv;
        layer.ssm_dt_bias = &base_dt;
        layer.ssm_a = &base_a;
        layer.ssm_norm = &base_norm;
        layer.ssm_out = &base_out;
        return layer;
    };

    ModelWeightBindings decode_bindings;
    decode_bindings.get_layer_weights = [&](int)
    {
        LayerWeightBindings layer;
        layer.attn_norm = &decode_attn_norm;
        layer.attn_qkv = &decode_qkv;
        layer.attn_gate = &decode_gate;
        layer.ssm_alpha = &decode_alpha;
        layer.ssm_beta = &decode_beta;
        layer.ssm_conv1d = &decode_conv;
        layer.ssm_dt_bias = &decode_dt;
        layer.ssm_a = &decode_a;
        layer.ssm_norm = &decode_norm;
        layer.ssm_out = &decode_out;
        return layer;
    };

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setWeightBindings(base_bindings);
    graph_builder.setDecodeReplicatedDenseWeightBindings(decode_bindings);

    auto mpi = std::make_shared<MockMPIContext>(0, 1);
    CPUHybridRingKVCacheFP32 cache(
        makeGDNTPHybridConfig(config),
        *mpi,
        config.n_layers,
        /*batch_size=*/1,
        config.max_seq_len,
        config.n_kv_heads,
        config.head_dim,
        DeviceId::cpu());

    ActivationBuffers prefill_buffers = makeGDNTPActivationBuffers(
        arena, /*tokens=*/2, config, /*value_heads=*/1);
    int position_ids[2] = {0, 1};
    ComputeGraph prefill_graph = graph_builder.buildAttentionGraphForTokenCount(
        base_layer,
        prefill_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/2,
        /*batch_size=*/1,
        &cache,
        position_ids,
        DeviceId::cuda(0));

    EXPECT_NE(prefill_graph.getNode("layer0_gdn_live_state_allgather"), nullptr);
    EXPECT_TRUE(hasDependency(prefill_graph, "layer0_gdn_live_state_allgather", "layer0_gdn_recurrence"));
    EXPECT_TRUE(hasDependency(prefill_graph, "layer0_gated_norm", "layer0_gdn_live_state_allgather"));

    ActivationBuffers decode_buffers = makeGDNTPActivationBuffers(
        arena, /*tokens=*/1, config, /*value_heads=*/2);
    int position_id = 0;
    ComputeGraph decode_graph = graph_builder.buildAttentionGraphForTokenCount(
        decode_layer,
        decode_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/1,
        /*batch_size=*/1,
        &cache,
        &position_id,
        DeviceId::cuda(0));

    EXPECT_EQ(decode_graph.getNode("layer0_gdn_wo_allreduce"), nullptr)
        << "A valid GDN live-state handoff lets replicated dense decode avoid the tiny GDN output allreduce.";
}

/**
 * @test Explicit scalar Prefill publishes linked state before replicated decode.
 * Builds exact 8+1 and9 graph families across CPU/CUDA/ROCm without accelerator
 * execution; captured native copy/collective replay is tested separately.
 */
TEST(Test__Qwen35MoEGraph, ExplicitPrefillTailPublishesGDNStateForReplicatedDecode)
{
    for (const DeviceId device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        SCOPED_TRACE(device.toString());
        auto tp_ctx = std::make_unique<MockLocalTPContext>();
        const auto address = [&](int rank) {
            return device.is_cuda() ? GlobalDeviceAddress::cuda(rank) :
                device.is_rocm() ? GlobalDeviceAddress::rocm(rank) : GlobalDeviceAddress::cpu(rank);
        };
        tp_ctx->setDevices({address(0), address(1)});
        tp_ctx->setBackend(device.is_cuda() ? CollectiveBackendType::NCCL :
            device.is_rocm() ? CollectiveBackendType::RCCL : CollectiveBackendType::HOST);

        GraphConfig config = makeGDNTPConfig(tp_ctx.get());
        config.default_device = device;
        config.dense_tp_enabled = true;
        config.dense_tp_decode_replicated = true;
        config.tp_device_idx = 0;

        TensorArena arena;
        LayerWeights base_layer = makeGDNTPLayerWeights(
            arena, config, /*value_heads=*/1, /*row_parallel_out=*/true);
        LayerWeights decode_layer = makeGDNTPLayerWeights(
            arena, config, /*value_heads=*/2, /*row_parallel_out=*/false);

        WeightBinding base_attn_norm = makeTestBinding(base_layer.attn_norm);
        WeightBinding base_qkv = makeTestBinding(base_layer.attn_qkv);
        WeightBinding base_gate = makeTestBinding(base_layer.attn_gate);
        WeightBinding base_alpha = makeTestBinding(base_layer.ssm_alpha);
        WeightBinding base_beta = makeTestBinding(base_layer.ssm_beta);
        WeightBinding base_conv = makeTestBinding(base_layer.ssm_conv1d);
        WeightBinding base_dt = makeTestBinding(base_layer.ssm_dt_bias);
        WeightBinding base_a = makeTestBinding(base_layer.ssm_a);
        WeightBinding base_norm = makeTestBinding(base_layer.ssm_norm);
        WeightBinding base_out = makeTestBinding(base_layer.ssm_out);

        WeightBinding decode_attn_norm = makeTestBinding(decode_layer.attn_norm);
        WeightBinding decode_qkv = makeTestBinding(decode_layer.attn_qkv);
        WeightBinding decode_gate = makeTestBinding(decode_layer.attn_gate);
        WeightBinding decode_alpha = makeTestBinding(decode_layer.ssm_alpha);
        WeightBinding decode_beta = makeTestBinding(decode_layer.ssm_beta);
        WeightBinding decode_conv = makeTestBinding(decode_layer.ssm_conv1d);
        WeightBinding decode_dt = makeTestBinding(decode_layer.ssm_dt_bias);
        WeightBinding decode_a = makeTestBinding(decode_layer.ssm_a);
        WeightBinding decode_norm = makeTestBinding(decode_layer.ssm_norm);
        WeightBinding decode_out = makeTestBinding(decode_layer.ssm_out);

        ModelWeightBindings base_bindings;
        base_bindings.get_layer_weights = [&](int)
        {
            LayerWeightBindings layer;
            layer.attn_norm = &base_attn_norm;
            layer.attn_qkv = &base_qkv;
            layer.attn_gate = &base_gate;
            layer.ssm_alpha = &base_alpha;
            layer.ssm_beta = &base_beta;
            layer.ssm_conv1d = &base_conv;
            layer.ssm_dt_bias = &base_dt;
            layer.ssm_a = &base_a;
            layer.ssm_norm = &base_norm;
            layer.ssm_out = &base_out;
            return layer;
        };

        ModelWeightBindings decode_bindings;
        decode_bindings.get_layer_weights = [&](int)
        {
            LayerWeightBindings layer;
            layer.attn_norm = &decode_attn_norm;
            layer.attn_qkv = &decode_qkv;
            layer.attn_gate = &decode_gate;
            layer.ssm_alpha = &decode_alpha;
            layer.ssm_beta = &decode_beta;
            layer.ssm_conv1d = &decode_conv;
            layer.ssm_dt_bias = &decode_dt;
            layer.ssm_a = &decode_a;
            layer.ssm_norm = &decode_norm;
            layer.ssm_out = &decode_out;
            return layer;
        };

        TestableQwen35MoEGraph graph_builder(config, nullptr);
        graph_builder.setWeightBindings(base_bindings);
        graph_builder.setDecodeReplicatedDenseWeightBindings(decode_bindings);

        auto mpi = std::make_shared<MockMPIContext>(0, 1);
        CPUHybridRingKVCacheFP32 cache(
            makeGDNTPHybridConfig(config),
            *mpi,
            config.n_layers,
            /*batch_size=*/1,
            config.max_seq_len,
            config.n_kv_heads,
            config.head_dim,
            DeviceId::cpu());

        // Exact 8+1 and unsplit9 prefill graphs share the same local producer
        // ownership. Inspect the actual model nodes and exact publication geometry,
        // then enter ordinary replicated Decode1 under its independent typed phase.
        for (const int rows : {8, 1, 9})
        {
            SCOPED_TRACE(rows);
            auto buffers = makeGDNTPActivationBuffers(arena, rows, config, 1);
            std::vector<int> positions(static_cast<std::size_t>(rows), 0);
            auto graph = graph_builder.buildAttentionGraphForPhase(base_layer, buffers, 0,
                rows, 1, &cache, positions.data(), device, ForwardExecutionPhase::Prefill);
            const auto *node = graph.getNode("layer0_gdn_live_state_allgather");
            if (device.is_cpu())
            {
                EXPECT_EQ(node, nullptr) << "CPU retains its canonical participant-local state";
                continue;
            }
            ASSERT_NE(node, nullptr) << "Every TP-local producer, including terminal M=1, owes a full-bank successor";
            const auto *handoff = dynamic_cast<const GDNLiveStateAllGatherStage *>(node->stage.get());
            ASSERT_NE(handoff, nullptr);
            const auto &params = handoff->getParams();
            const auto conv = params.geometry.resolve(GDNLinkedLiveStateKind::ConvHistory, 2);
            const auto recurrence = params.geometry.resolve(GDNLinkedLiveStateKind::Recurrence, 2);
            ASSERT_TRUE(conv); ASSERT_TRUE(recurrence);
            EXPECT_EQ(conv->local_state_floats, 18);
            EXPECT_EQ(conv->full_state_floats, 36);
            EXPECT_EQ(recurrence->local_state_floats, 4);
            EXPECT_EQ(recurrence->full_state_floats, 8);
            EXPECT_TRUE(hasDependency(graph, "layer0_gdn_live_state_allgather", "layer0_gdn_recurrence"));
            EXPECT_TRUE(hasDependency(graph, "layer0_gated_norm", "layer0_gdn_live_state_allgather"));
        }
        auto decode_buffers = makeGDNTPActivationBuffers(arena, 1, config, 2);
        int position = 9;
        auto decode = graph_builder.buildAttentionGraphForPhase(decode_layer, decode_buffers,
            0, 1, 1, &cache, &position, device, ForwardExecutionPhase::Decode);
        EXPECT_EQ(decode.getNode("layer0_gdn_live_state_allgather"), nullptr)
            << "A full replica writes its own successor; decode never gathers duplicate full banks";

        // Explicit multi-row grouped Decode is not a prefill policy. Its complete
        // mirrored state is already the serial-row verifier contract on native GPUs.
        if (device.is_gpu())
        {
            auto grouped_config = config;
            grouped_config.grouped_mtp_verifier = true;
            grouped_config.compute_all_position_logits = true;
            grouped_config.mtp.enabled = true;
            grouped_config.mtp.draft_tokens = 1;
            TestableQwen35MoEGraph grouped_builder(grouped_config, nullptr);
            grouped_builder.setWeightBindings(base_bindings);
            grouped_builder.setDecodeReplicatedDenseWeightBindings(decode_bindings);
            auto grouped_buffers = makeGDNTPActivationBuffers(arena, 2, grouped_config, 2);
            int positions[2] = {9, 10};
            auto grouped = grouped_builder.buildAttentionGraphForPhase(decode_layer, grouped_buffers,
                0, 2, 1, &cache, positions, device, ForwardExecutionPhase::Decode);
            EXPECT_EQ(grouped.getNode("layer0_gdn_live_state_allgather"), nullptr);
        }
    }
}

/**
 * @brief MTP all-position verifier rows keep the mirrored GDN decode contract.
 *
 * LocalTP replicated dense decode avoids tiny GDN output allreduces by giving
 * every participant the full GDN decode weights and a full mirrored live-state
 * bank.  Grouped verifier rows must use the same mirrored path once that bank is
 * available; otherwise the verifier compares a row-parallel `ssm_out`
 * partial-sum/allreduce against serial decode's full projection and accumulates
 * non-equivalent FP32 rounding.  Full mirrored verifier capture is also enough
 * for publication: accepted short-conv and recurrence rows restore the same
 * full state shape that ordinary decode consumes, so no local-to-full handoff
 * stage is required in the verifier graph.
 */
TEST(Test__Qwen35MoEGraph, MTPAllPositionVerifierUsesMirroredGDNStateWhenHandoffAvailable)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});
    tp_ctx->setBackend(CollectiveBackendType::NCCL);

    GraphConfig config = makeGDNTPConfig(tp_ctx.get());
    config.default_device = DeviceId::cuda(0);
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.compute_all_position_logits = true;
    config.grouped_mtp_verifier = true;
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 1;
    config.tp_device_idx = 0;

    TensorArena arena;
    LayerWeights base_layer = makeGDNTPLayerWeights(
        arena, config, /*value_heads=*/1, /*row_parallel_out=*/true);
    LayerWeights decode_layer = makeGDNTPLayerWeights(
        arena, config, /*value_heads=*/2, /*row_parallel_out=*/false);

    WeightBinding base_attn_norm = makeTestBinding(base_layer.attn_norm);
    WeightBinding base_qkv = makeTestBinding(base_layer.attn_qkv);
    WeightBinding base_gate = makeTestBinding(base_layer.attn_gate);
    WeightBinding base_alpha = makeTestBinding(base_layer.ssm_alpha);
    WeightBinding base_beta = makeTestBinding(base_layer.ssm_beta);
    WeightBinding base_conv = makeTestBinding(base_layer.ssm_conv1d);
    WeightBinding base_dt = makeTestBinding(base_layer.ssm_dt_bias);
    WeightBinding base_a = makeTestBinding(base_layer.ssm_a);
    WeightBinding base_norm = makeTestBinding(base_layer.ssm_norm);
    WeightBinding base_out = makeTestBinding(base_layer.ssm_out);

    WeightBinding decode_attn_norm = makeTestBinding(decode_layer.attn_norm);
    WeightBinding decode_qkv = makeTestBinding(decode_layer.attn_qkv);
    WeightBinding decode_gate = makeTestBinding(decode_layer.attn_gate);
    WeightBinding decode_alpha = makeTestBinding(decode_layer.ssm_alpha);
    WeightBinding decode_beta = makeTestBinding(decode_layer.ssm_beta);
    WeightBinding decode_conv = makeTestBinding(decode_layer.ssm_conv1d);
    WeightBinding decode_dt = makeTestBinding(decode_layer.ssm_dt_bias);
    WeightBinding decode_a = makeTestBinding(decode_layer.ssm_a);
    WeightBinding decode_norm = makeTestBinding(decode_layer.ssm_norm);
    WeightBinding decode_out = makeTestBinding(decode_layer.ssm_out);

    ModelWeightBindings base_bindings;
    base_bindings.get_layer_weights = [&](int)
    {
        LayerWeightBindings layer;
        layer.attn_norm = &base_attn_norm;
        layer.attn_qkv = &base_qkv;
        layer.attn_gate = &base_gate;
        layer.ssm_alpha = &base_alpha;
        layer.ssm_beta = &base_beta;
        layer.ssm_conv1d = &base_conv;
        layer.ssm_dt_bias = &base_dt;
        layer.ssm_a = &base_a;
        layer.ssm_norm = &base_norm;
        layer.ssm_out = &base_out;
        return layer;
    };

    ModelWeightBindings decode_bindings;
    decode_bindings.get_layer_weights = [&](int)
    {
        LayerWeightBindings layer;
        layer.attn_norm = &decode_attn_norm;
        layer.attn_qkv = &decode_qkv;
        layer.attn_gate = &decode_gate;
        layer.ssm_alpha = &decode_alpha;
        layer.ssm_beta = &decode_beta;
        layer.ssm_conv1d = &decode_conv;
        layer.ssm_dt_bias = &decode_dt;
        layer.ssm_a = &decode_a;
        layer.ssm_norm = &decode_norm;
        layer.ssm_out = &decode_out;
        return layer;
    };

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setWeightBindings(base_bindings);
    graph_builder.setDecodeReplicatedDenseWeightBindings(decode_bindings);

    auto mpi = std::make_shared<MockMPIContext>(0, 1);
    CPUHybridRingKVCacheFP32 cache(
        makeGDNTPHybridConfig(config),
        *mpi,
        config.n_layers,
        /*batch_size=*/1,
        config.max_seq_len,
        config.n_kv_heads,
        config.head_dim,
        DeviceId::cpu());

    ActivationBuffers verifier_buffers = makeGDNTPActivationBuffers(
        arena, /*tokens=*/2, config, /*value_heads=*/2);
    int position_ids[2] = {0, 1};
    ComputeGraph verifier_graph = graph_builder.buildAttentionGraphForTokenCount(
        decode_layer,
        verifier_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/2,
        /*batch_size=*/1,
        &cache,
        position_ids,
        DeviceId::cuda(0));

    EXPECT_EQ(verifier_graph.getNode("layer0_gdn_live_state_localize"), nullptr)
        << "Verifier rows should start from the mirrored full GDN decode state, "
           "not re-slice that state into a TP-local row-parallel path.";
    EXPECT_EQ(verifier_graph.getNode("layer0_gdn_live_state_allgather"), nullptr)
        << "Accepted verifier rows already capture full mirrored GDN state; "
           "there is no TP-local state to allgather after publication.";
    EXPECT_EQ(verifier_graph.getNode("layer0_gdn_wo_allreduce"), nullptr)
        << "Mirrored verifier GDN output projection must avoid the tiny "
           "row-parallel allreduce that is not serial-decode equivalent.";
    EXPECT_TRUE(hasDependency(verifier_graph, "layer0_gated_norm", "layer0_gdn_recurrence"));

    const auto *short_conv_node = verifier_graph.getNode("layer0_short_conv");
    ASSERT_NE(short_conv_node, nullptr);
    const auto *short_conv =
        dynamic_cast<const ShortConv1dStage *>(short_conv_node->stage.get());
    ASSERT_NE(short_conv, nullptr);
    EXPECT_EQ(short_conv->getParams().channels, 12)
        << "The verifier short-conv must own full Q/K/V channels: "
           "2*full_key_heads*d_state + full_value_heads*d_state.";
    EXPECT_EQ(
        short_conv->getParams().verifier_state_capture_rows,
        resolveMTPMaxTargetQueryRows(config.mtp))
        << "Full mirrored short-conv post-row state is the publication source.";

    const auto *recurrence_node = verifier_graph.getNode("layer0_gdn_recurrence");
    ASSERT_NE(recurrence_node, nullptr);
    const auto *recurrence =
        dynamic_cast<const GDNRecurrenceStage *>(recurrence_node->stage.get());
    ASSERT_NE(recurrence, nullptr);
    EXPECT_EQ(recurrence->getParams().sequence_state_cache, &cache)
        << "The graph must bind the same cache owner for recurrent-only PP frontier publication";
    EXPECT_EQ(recurrence->getParams().n_heads, 2);
    EXPECT_EQ(recurrence->getParams().n_k_heads, 2);
    EXPECT_EQ(
        recurrence->getParams().verifier_state_capture_rows,
        resolveMTPMaxTargetQueryRows(config.mtp))
        << "Full mirrored recurrence post-row state is restored directly by "
           "accepted-state publication.";
}

/**
 * @brief Public inline sidecars consume their FC output without a phantom FFN delta.
 *
 * A physical source beyond a participant's PP interval once selected the main
 * stack fusion and made KV-only capture read unproduced MTP_ATTN_PROJ bytes.
 * Build both actual sidecar variants and authenticate their producer contracts.
 */
TEST(Test__Qwen35MoEGraph, MTPAttentionConsumesCompleteFCResidualRegardlessOfSourceOrdinal)
{
    GraphConfig config = makeMoEConfig();
    config.pp_layer_offset = 2;
    config.n_layers = 2;
    config.total_n_layers = 4;
    config.max_seq_len = 8;
    config.compute_all_position_logits = true;
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 1;

    // Source identity selects immutable weights, never the presence of a
    // preceding sidecar FFN producer. Include a source beyond the main range.
    for (const int source : {0, 3, 4, 51})
    for (const bool kv_only : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << "source=" << source << " kv_only=" << kv_only);
        TensorArena arena;
        ModelWeights model_weights;
        model_weights.embedding_table = arena.fp32({static_cast<size_t>(config.vocab_size),
                                                    static_cast<size_t>(config.d_model)});
        model_weights.lm_head = arena.fp32({static_cast<size_t>(config.vocab_size),
                                            static_cast<size_t>(config.d_model)});
        model_weights.final_norm = arena.fp32({static_cast<size_t>(config.d_model)});

        LayerWeights attention = makeFALayerWeights(arena, config);
        LayerWeights dense = makeDenseFFNLayerWeights(arena, config);
        attention.ffn_norm = dense.ffn_norm;
        attention.gate_proj = dense.gate_proj;
        attention.up_proj = dense.up_proj;
        attention.down_proj = dense.down_proj;

        MTPDepthWeights mtp_weights;
        mtp_weights.depth_index = 0;
        mtp_weights.source_layer_index = source;
        mtp_weights.fc = arena.fp32({static_cast<size_t>(config.d_model),
                                     static_cast<size_t>(config.d_model * 2)});
        mtp_weights.pre_fc_norm_hidden = arena.fp32({static_cast<size_t>(config.d_model)});
        mtp_weights.pre_fc_norm_embedding = arena.fp32({static_cast<size_t>(config.d_model)});
        mtp_weights.final_norm = arena.fp32({static_cast<size_t>(config.d_model)});
        mtp_weights.fa_block = attention;

        MTPForwardOutput output;
        output.embedding = arena.fp32({2, static_cast<size_t>(config.d_model)});
        output.norm_hidden = arena.fp32({2, static_cast<size_t>(config.d_model)});
        output.norm_embedding = arena.fp32({2, static_cast<size_t>(config.d_model)});
        output.concat = arena.fp32({2, static_cast<size_t>(config.d_model * 2)});
        output.projected = arena.fp32({2, static_cast<size_t>(config.d_model)});
        output.hidden = arena.fp32({2, static_cast<size_t>(config.d_model)});
        output.logits = arena.fp32({2, static_cast<size_t>(config.vocab_size)});
        output.q = arena.fp32({2, static_cast<size_t>(config.n_heads * config.head_dim)});
        output.k = arena.fp32({2, static_cast<size_t>(config.n_kv_heads * config.head_dim)});
        output.v = arena.fp32({2, static_cast<size_t>(config.n_kv_heads * config.head_dim)});
        output.q_raw = arena.fp32({2, static_cast<size_t>(config.n_heads * config.head_dim * 2)});
        output.q_gate = arena.fp32({2, static_cast<size_t>(config.n_heads * config.head_dim)});
        output.attn_output = arena.fp32({2, static_cast<size_t>(config.n_heads * config.head_dim)});
        output.attn_proj = arena.fp32({2, static_cast<size_t>(config.d_model)});
        output.gate = arena.fp32({2, static_cast<size_t>(config.d_ff)});
        output.up = arena.fp32({2, static_cast<size_t>(config.d_ff)});
        output.ffn_output = arena.fp32({2, static_cast<size_t>(config.d_ff)});

        int draft_tokens[2] = {1, 2};
        int position_ids[2] = {0, 1};
        MTPForwardInput input;
        input.draft_token_ids = draft_tokens;
        input.terminal_hidden = arena.fp32({2, static_cast<size_t>(config.d_model)});
        input.position_ids = position_ids;
        input.batch_size = 1;
        input.seq_len = kv_only ? 2 : 1;
        input.kv_cache_only = kv_only;
        input.device = DeviceId::cpu();
        MockMPIContext mpi(0, 1);
        CPURingKVCacheFP32 cache(mpi, /*n_layers=*/1, /*batch_size=*/1,
            config.max_seq_len, config.n_kv_heads, config.head_dim, DeviceId::cpu());
        input.kv_cache = &cache;

        TestableQwen35MoEGraph graph_builder(config, nullptr);
        graph_builder.setWeights(model_weights);
        ComputeGraph graph = graph_builder.buildMTPGraph(
            /*depth_idx=*/0, mtp_weights, input, output);

        const auto *norm_node = graph.getNode("MTP0_attn_norm");
        ASSERT_NE(norm_node, nullptr);
        const auto *norm = dynamic_cast<const RMSNormStage *>(norm_node->stage.get());
        ASSERT_NE(norm, nullptr) << "A standalone predictor has no deferred previous-FFN delta";
        EXPECT_EQ(norm->getParams().input, output.projected);
        EXPECT_EQ(norm->getParams().output, output.norm_hidden);
        EXPECT_EQ(norm->getParams().gamma, attention.attn_norm);
        EXPECT_EQ(norm->getParams().seq_len, input.seq_len);
        EXPECT_TRUE(contractReads(norm->bufferContract(), BufferId::MTP_PROJECTED));
        EXPECT_FALSE(contractReads(norm->bufferContract(), BufferId::MTP_ATTN_PROJ));
        EXPECT_FALSE(contractWrites(norm->bufferContract(), BufferId::MTP_PROJECTED));
        EXPECT_TRUE(contractWrites(norm->bufferContract(), BufferId::MTP_NORM_HIDDEN));
        EXPECT_TRUE(hasDependency(graph, "MTP0_attn_norm", "mtp0_fc"));
        const auto *fc = graph.getNode("mtp0_fc");
        ASSERT_NE(fc, nullptr);
        EXPECT_TRUE(contractWrites(fc->stage->bufferContract(), BufferId::MTP_PROJECTED));
        if (kv_only)
        {
            // The only graph producer of ATTN_PROJ is absent in a KV probe. It
            // must therefore never enter this graph's capture input frontier.
            for (const auto &name : graph.getExecutionOrder())
            {
                const auto contract = graph.getNode(name)->stage->bufferContract();
                EXPECT_FALSE(contractReads(contract, BufferId::MTP_ATTN_PROJ)) << name;
                EXPECT_FALSE(contractWrites(contract, BufferId::MTP_ATTN_PROJ)) << name;
            }
            EXPECT_EQ(graph.getNode("MTP0_wo_proj"), nullptr);
            const auto *append = graph.getNode("MTP0_kv_append");
            ASSERT_NE(append, nullptr);
            const auto *stage = dynamic_cast<const KVCacheAppendStage *>(append->stage.get());
            ASSERT_NE(stage, nullptr);
            EXPECT_EQ(stage->getParams().layer_idx, 0) << "Physical source ordinal must not change cache-local layer0";
        }
    }
}

/** @test Main layers retain their PP-boundary RMSNorm and internal deferred-FFN fusion. */
TEST(Test__Qwen35MoEGraph, MainAttentionRetainsDeferredFFNResidualAfterPPBoundary)
{
    auto config = makeMoEConfig();
    config.pp_layer_offset = 2;
    config.n_layers = 2;
    config.total_n_layers = 4;
    TensorArena arena;
    auto attention = makeFALayerWeights(arena, config);
    TestableQwen35MoEGraph builder(config, nullptr);
    for (const int layer : {2, 3})
    {
        auto buffers = makeFAActivationBuffers(arena, 1, config);
        auto graph = builder.buildAttentionGraph(attention, buffers, layer, 1, 1,
            nullptr, nullptr, DeviceId::cpu());
        const auto *node = graph.getNode("layer" + std::to_string(layer) + "_attn_norm");
        ASSERT_NE(node, nullptr);
        EXPECT_EQ(node->stage->type(), layer == 2 ? ComputeStageType::RMS_NORM : ComputeStageType::FUSED_RESIDUAL_NORM);
        EXPECT_EQ(contractReads(node->stage->bufferContract(), BufferId::ATTN_PROJ), layer != 2);
        EXPECT_EQ(contractWrites(node->stage->bufferContract(), BufferId::HIDDEN_STATE), layer != 2);
    }
}
/** @test Invalid workload is rejected before a stage or dependency is authored. */
TEST(Test__Qwen35MoEGraph, PreAttentionRejectsInvalidWorkloadBeforeGraphMutation)
{
    auto config = makeMoEConfig();
    TensorArena arena;
    auto layer = makeFALayerWeights(arena, config);
    auto buffers = makeFAActivationBuffers(arena, 1, config);
    TestableQwen35MoEGraph builder(config, nullptr);
    ComputeGraph graph;
    EXPECT_THROW(builder.addPreAttentionNorm(graph, "invalid_", buffers, layer.attn_norm,
        1, 1, DeviceId::cpu(), true, static_cast<GraphLayerWorkload>(255)), std::invalid_argument);
    EXPECT_EQ(graph.size(), 0u);
}

/**
 * @brief MTP all-position verifier logits must use grouped decode-equivalent LM-head projection.
 *
 * ROCm LocalTP exposed this as a model-level grouped-verifier failure: the
 * hidden rows were compact verifier rows, but the graph left the terminal
 * LM-head stage on ordinary all-position GEMM.  That generic GEMM is allowed
 * to reduce columns in a different order from serial one-token decode, while
 * the verifier contract requires row 0..M-1 logits to match M independent
 * decode rows.  This graph-level regression proves that tiny MTP verifier
 * batches request the backend small-M decode-equivalent implementation before
 * the heavier CUDA/ROCm parity suites execute it.
 */
TEST(Test__Qwen35MoEGraph, MTPAllPositionVerifierLMHeadRequestsDecodeEquivalentRows)
{
    GraphConfig config = makeMoEConfig();
    config.n_layers = 1;
    config.total_n_layers = 1;
    config.compute_all_position_logits = true;
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 1;

    TensorArena arena;
    ModelWeights model_weights;
    model_weights.embedding_table = arena.fp32({static_cast<size_t>(config.vocab_size),
                                                static_cast<size_t>(config.d_model)});
    model_weights.lm_head = arena.fp32({static_cast<size_t>(config.vocab_size),
                                        static_cast<size_t>(config.d_model)});
    model_weights.final_norm = arena.fp32({static_cast<size_t>(config.d_model)});

    LayerWeights attention = makeFALayerWeights(arena, config);
    LayerWeights dense = makeDenseFFNLayerWeights(arena, config);
    attention.ffn_norm = dense.ffn_norm;
    attention.gate_proj = dense.gate_proj;
    attention.up_proj = dense.up_proj;
    attention.down_proj = dense.down_proj;

    MTPDepthWeights mtp_weights;
    mtp_weights.depth_index = 0;
    mtp_weights.source_layer_index = 0;
    mtp_weights.fc = arena.fp32({static_cast<size_t>(config.d_model),
                                 static_cast<size_t>(config.d_model * 2)});
    mtp_weights.pre_fc_norm_hidden = arena.fp32({static_cast<size_t>(config.d_model)});
    mtp_weights.pre_fc_norm_embedding = arena.fp32({static_cast<size_t>(config.d_model)});
    mtp_weights.final_norm = arena.fp32({static_cast<size_t>(config.d_model)});
    mtp_weights.fa_block = attention;

    MTPForwardOutput output;
    output.embedding = arena.fp32({2, static_cast<size_t>(config.d_model)});
    output.norm_hidden = arena.fp32({2, static_cast<size_t>(config.d_model)});
    output.norm_embedding = arena.fp32({2, static_cast<size_t>(config.d_model)});
    output.concat = arena.fp32({2, static_cast<size_t>(config.d_model * 2)});
    output.projected = arena.fp32({2, static_cast<size_t>(config.d_model)});
    output.hidden = arena.fp32({2, static_cast<size_t>(config.d_model)});
    output.logits = arena.fp32({2, static_cast<size_t>(config.vocab_size)});
    output.q = arena.fp32({2, static_cast<size_t>(config.n_heads * config.head_dim)});
    output.k = arena.fp32({2, static_cast<size_t>(config.n_kv_heads * config.head_dim)});
    output.v = arena.fp32({2, static_cast<size_t>(config.n_kv_heads * config.head_dim)});
    output.q_raw = arena.fp32({2, static_cast<size_t>(config.n_heads * config.head_dim * 2)});
    output.q_gate = arena.fp32({2, static_cast<size_t>(config.n_heads * config.head_dim)});
    output.attn_output = arena.fp32({2, static_cast<size_t>(config.n_heads * config.head_dim)});
    output.attn_proj = arena.fp32({2, static_cast<size_t>(config.d_model)});
    output.gate = arena.fp32({2, static_cast<size_t>(config.d_ff)});
    output.up = arena.fp32({2, static_cast<size_t>(config.d_ff)});
    output.ffn_output = arena.fp32({2, static_cast<size_t>(config.d_ff)});

    int draft_tokens[2] = {1, 2};
    int position_ids[2] = {0, 1};
    MTPForwardInput input;
    input.draft_token_ids = draft_tokens;
    input.terminal_hidden = arena.fp32({2, static_cast<size_t>(config.d_model)});
    input.position_ids = position_ids;
    input.batch_size = 2;
    input.seq_len = 1;
    input.device = DeviceId::cpu();

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setWeights(model_weights);
    ComputeGraph graph = graph_builder.buildMTPGraph(
        /*depth_idx=*/0, mtp_weights, input, output);

    const auto *lm_head_node = graph.getNode("mtp0_lm_head");
    ASSERT_NE(lm_head_node, nullptr);
    const auto *lm_head =
        dynamic_cast<const LMHeadStage *>(lm_head_node->stage.get());
    ASSERT_NE(lm_head, nullptr);
    EXPECT_TRUE(lm_head->usesDecodeEquivalentVerifierPrefillForTesting())
        << "Compact MTP verifier logits must use the backend's grouped "
           "serial-row-equivalent small-M LM-head path.";
}

/**
 * @brief Replicated prefill must not allgather GDN state that is already full-sized.
 *
 * Dynamic ExpertOverlay can install replicated dense/GDN weights before the
 * long-context prefill path runs.  In that mode the GDN recurrence and
 * short-conv kernels already own full mirrored state, so inserting
 * GDNLiveStateAllGatherStage would ask the collective to write
 * degree * local elements into a full buffer that is only local elements wide.
 */
TEST(Test__Qwen35MoEGraph, DenseDecodeReplicatedSkipsGDNLiveStateAllGatherWhenPrefillStateAlreadyFull)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});
    tp_ctx->setBackend(CollectiveBackendType::NCCL);

    GraphConfig config = makeGDNTPConfig(tp_ctx.get());
    config.default_device = DeviceId::cuda(0);
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.tp_device_idx = 0;

    TensorArena arena;
    LayerWeights full_layer = makeGDNTPLayerWeights(
        arena, config, /*value_heads=*/2, /*row_parallel_out=*/false);

    WeightBinding attn_norm = makeTestBinding(full_layer.attn_norm);
    WeightBinding qkv = makeTestBinding(full_layer.attn_qkv);
    WeightBinding gate = makeTestBinding(full_layer.attn_gate);
    WeightBinding alpha = makeTestBinding(full_layer.ssm_alpha);
    WeightBinding beta = makeTestBinding(full_layer.ssm_beta);
    WeightBinding conv = makeTestBinding(full_layer.ssm_conv1d);
    WeightBinding dt = makeTestBinding(full_layer.ssm_dt_bias);
    WeightBinding a = makeTestBinding(full_layer.ssm_a);
    WeightBinding norm = makeTestBinding(full_layer.ssm_norm);
    WeightBinding out = makeTestBinding(full_layer.ssm_out);

    ModelWeightBindings replicated_bindings;
    replicated_bindings.get_layer_weights = [&](int)
    {
        LayerWeightBindings layer;
        layer.attn_norm = &attn_norm;
        layer.attn_qkv = &qkv;
        layer.attn_gate = &gate;
        layer.ssm_alpha = &alpha;
        layer.ssm_beta = &beta;
        layer.ssm_conv1d = &conv;
        layer.ssm_dt_bias = &dt;
        layer.ssm_a = &a;
        layer.ssm_norm = &norm;
        layer.ssm_out = &out;
        return layer;
    };

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setWeightBindings(replicated_bindings);
    graph_builder.setDecodeReplicatedDenseWeightBindings(replicated_bindings);

    auto mpi = std::make_shared<MockMPIContext>(0, 1);
    CPUHybridRingKVCacheFP32 cache(
        makeGDNTPHybridConfig(config),
        *mpi,
        config.n_layers,
        /*batch_size=*/1,
        config.max_seq_len,
        config.n_kv_heads,
        config.head_dim,
        DeviceId::cpu());

    ActivationBuffers prefill_buffers = makeGDNTPActivationBuffers(
        arena, /*tokens=*/2, config, /*value_heads=*/2);
    int position_ids[2] = {0, 1};
    ComputeGraph prefill_graph = graph_builder.buildAttentionGraphForTokenCount(
        full_layer,
        prefill_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/2,
        /*batch_size=*/1,
        &cache,
        position_ids,
        DeviceId::cuda(0));

    EXPECT_EQ(prefill_graph.getNode("layer0_gdn_live_state_allgather"), nullptr)
        << "Full-sized replicated GDN prefill state must not run the TP-local allgather handoff.";
    EXPECT_TRUE(hasDependency(prefill_graph, "layer0_gated_norm", "layer0_gdn_recurrence"));
}

TEST(Test__Qwen35MoEGraph, DenseDecodeReplicatedUsesLinkedGDNLiveStateAllGatherForValueRepeats)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});
    tp_ctx->setBackend(CollectiveBackendType::NCCL);

    GraphConfig config = makeGDNTPModularConfig(tp_ctx.get());
    config.default_device = DeviceId::cuda(0);
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.tp_device_idx = 0;

    TensorArena arena;
    LayerWeights base_layer = makeGDNTPModularLayerWeights(
        arena, config, /*key_heads=*/1, /*value_heads=*/2, /*row_parallel_out=*/true);
    LayerWeights decode_layer = makeGDNTPModularLayerWeights(
        arena, config, /*key_heads=*/2, /*value_heads=*/4, /*row_parallel_out=*/false);

    WeightBinding base_attn_norm = makeTestBinding(base_layer.attn_norm);
    WeightBinding base_qkv = makeTestBinding(base_layer.attn_qkv);
    WeightBinding base_gate = makeTestBinding(base_layer.attn_gate);
    WeightBinding base_alpha = makeTestBinding(base_layer.ssm_alpha);
    WeightBinding base_beta = makeTestBinding(base_layer.ssm_beta);
    WeightBinding base_conv = makeTestBinding(base_layer.ssm_conv1d);
    WeightBinding base_dt = makeTestBinding(base_layer.ssm_dt_bias);
    WeightBinding base_a = makeTestBinding(base_layer.ssm_a);
    WeightBinding base_norm = makeTestBinding(base_layer.ssm_norm);
    WeightBinding base_out = makeTestBinding(base_layer.ssm_out);

    WeightBinding decode_attn_norm = makeTestBinding(decode_layer.attn_norm);
    WeightBinding decode_qkv = makeTestBinding(decode_layer.attn_qkv);
    WeightBinding decode_gate = makeTestBinding(decode_layer.attn_gate);
    WeightBinding decode_alpha = makeTestBinding(decode_layer.ssm_alpha);
    WeightBinding decode_beta = makeTestBinding(decode_layer.ssm_beta);
    WeightBinding decode_conv = makeTestBinding(decode_layer.ssm_conv1d);
    WeightBinding decode_dt = makeTestBinding(decode_layer.ssm_dt_bias);
    WeightBinding decode_a = makeTestBinding(decode_layer.ssm_a);
    WeightBinding decode_norm = makeTestBinding(decode_layer.ssm_norm);
    WeightBinding decode_out = makeTestBinding(decode_layer.ssm_out);

    ModelWeightBindings base_bindings;
    base_bindings.get_layer_weights = [&](int)
    {
        LayerWeightBindings layer;
        layer.attn_norm = &base_attn_norm;
        layer.attn_qkv = &base_qkv;
        layer.attn_gate = &base_gate;
        layer.ssm_alpha = &base_alpha;
        layer.ssm_beta = &base_beta;
        layer.ssm_conv1d = &base_conv;
        layer.ssm_dt_bias = &base_dt;
        layer.ssm_a = &base_a;
        layer.ssm_norm = &base_norm;
        layer.ssm_out = &base_out;
        return layer;
    };

    ModelWeightBindings decode_bindings;
    decode_bindings.get_layer_weights = [&](int)
    {
        LayerWeightBindings layer;
        layer.attn_norm = &decode_attn_norm;
        layer.attn_qkv = &decode_qkv;
        layer.attn_gate = &decode_gate;
        layer.ssm_alpha = &decode_alpha;
        layer.ssm_beta = &decode_beta;
        layer.ssm_conv1d = &decode_conv;
        layer.ssm_dt_bias = &decode_dt;
        layer.ssm_a = &decode_a;
        layer.ssm_norm = &decode_norm;
        layer.ssm_out = &decode_out;
        return layer;
    };

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setWeightBindings(base_bindings);
    graph_builder.setDecodeReplicatedDenseWeightBindings(decode_bindings);

    auto mpi = std::make_shared<MockMPIContext>(0, 1);
    CPUHybridRingKVCacheFP32 cache(
        makeGDNTPHybridConfig(config),
        *mpi,
        config.n_layers,
        /*batch_size=*/1,
        config.max_seq_len,
        config.n_kv_heads,
        config.head_dim,
        DeviceId::cpu());

    ActivationBuffers prefill_buffers = makeGDNTPModularActivationBuffers(
        arena, /*tokens=*/2, config, /*key_heads=*/1, /*value_heads=*/2);
    int position_ids[2] = {0, 1};
    ComputeGraph prefill_graph = graph_builder.buildAttentionGraphForTokenCount(
        base_layer,
        prefill_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/2,
        /*batch_size=*/1,
        &cache,
        position_ids,
        DeviceId::cuda(0));

    const auto *handoff_node = prefill_graph.getNode("layer0_gdn_live_state_allgather");
    ASSERT_NE(handoff_node, nullptr);
    const auto *handoff =
        dynamic_cast<const GDNLiveStateAllGatherStage *>(handoff_node->stage.get());
    ASSERT_NE(handoff, nullptr);
    const auto &params = handoff->getParams();
    EXPECT_EQ(params.geometry.global_key_heads, 2);
    EXPECT_EQ(params.geometry.global_value_heads, 4);
    EXPECT_EQ(params.geometry.key_width, 2);
    EXPECT_EQ(params.geometry.value_width, 2);
    EXPECT_EQ(params.geometry.conv_history_length, 3);

    const auto conv_shape = params.geometry.resolve(
        GDNLinkedLiveStateKind::ConvHistory,
        /*degree=*/2);
    ASSERT_TRUE(conv_shape.has_value());
    EXPECT_EQ(conv_shape->repeat_factor, 2);
    EXPECT_EQ(conv_shape->local_state_floats, 24);
    EXPECT_EQ(conv_shape->full_state_floats, 48);

    const auto recurrence_shape = params.geometry.resolve(
        GDNLinkedLiveStateKind::Recurrence,
        /*degree=*/2);
    ASSERT_TRUE(recurrence_shape.has_value());
    EXPECT_EQ(recurrence_shape->repeat_factor, 2);
    EXPECT_EQ(recurrence_shape->local_state_floats, 8);
    EXPECT_EQ(recurrence_shape->full_state_floats, 16);

    ActivationBuffers decode_buffers = makeGDNTPModularActivationBuffers(
        arena, /*tokens=*/1, config, /*key_heads=*/2, /*value_heads=*/4);
    int position_id = 0;
    ComputeGraph decode_graph = graph_builder.buildAttentionGraphForTokenCount(
        decode_layer,
        decode_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/1,
        /*batch_size=*/1,
        &cache,
        &position_id,
        DeviceId::cuda(0));

    EXPECT_EQ(decode_graph.getNode("layer0_gdn_wo_allreduce"), nullptr)
        << "Modular-repeat GDN handoff should compact Q/K plus gathered V state and avoid decode allreduce.";
}

TEST(Test__Qwen35MoEGraph, DenseDecodeReplicatedPrefillKeepsAttentionTPAllreduce)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.dense_tp_enabled = true;
    config.qkv_column_parallel = true;
    config.ffn_column_parallel = true;
    config.local_n_heads = 1;
    config.local_n_kv_heads = 1;

    TensorArena arena;
    auto layer = makeFALayerWeights(arena, config);
    layer.wo = arena.rowParallelFP32({static_cast<size_t>(config.d_model),
                                      static_cast<size_t>(config.d_model)});
    auto buffers = makeFAActivationBuffers(arena, /*tokens=*/2, config);
    std::vector<int> position_ids = {0, 1};

    Qwen35MoEGraph normal_builder(config, nullptr);
    ComputeGraph normal_graph = normal_builder.buildAttentionGraph(
        layer, buffers, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, /*kv_cache=*/nullptr, position_ids.data(),
        DeviceId::cpu());
    EXPECT_NE(normal_graph.getNode("layer0_wo_allreduce"), nullptr)
        << "Normal dense TP prefill must allreduce row-parallel Wo output";

    GraphConfig replicated_config = config;
    replicated_config.dense_tp_decode_replicated = true;
    TestableQwen35MoEGraph replicated_builder(replicated_config, nullptr);
    replicated_builder.setDecodeReplicatedDenseWeightBindings(makeDecodeDenseBindingSource());

    auto replicated_buffers = makeFAActivationBuffers(arena, /*tokens=*/2, replicated_config);
    ComputeGraph replicated_graph = replicated_builder.buildAttentionGraphForTokenCount(
        layer, replicated_buffers, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, /*kv_cache=*/nullptr, position_ids.data(),
        DeviceId::cpu());
    EXPECT_NE(replicated_graph.getNode("layer0_wo_allreduce"), nullptr)
        << "Phase-split prefill remains dense-TP and must allreduce row-parallel attention output";

    auto ffn_layer = makeDenseFFNLayerWeights(arena, replicated_config);
    auto ffn_buffers = makeDenseFFNBuffers(arena, /*tokens=*/2, replicated_config);
    ComputeGraph ffn_graph = replicated_builder.buildFFNGraphForTokenCount(
        ffn_layer, ffn_buffers, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, DeviceId::cpu());
    EXPECT_NE(ffn_graph.getNode("layer0_down_allreduce"), nullptr)
        << "Replicated attention state must not disable dense FFN prefill partial reductions";
}

TEST(Test__Qwen35MoEGraph,
     DecodeTP4AllreducesHaveOneCanonicalAuthorityIndependentOfMTPEnablement)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1),
        GlobalDeviceAddress::cuda(2),
        GlobalDeviceAddress::cuda(3)});
    tp_ctx->setBackend(CollectiveBackendType::NCCL);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.default_device = DeviceId::cuda(0);
    config.dense_tp_enabled = true;
    config.qkv_column_parallel = true;
    config.local_n_heads = 1;
    config.local_n_kv_heads = 1;

    /*
     * MTP-off serial decode is the external behavioral oracle for speculative
     * execution.  It must therefore resolve the same arithmetic authority as
     * every retained MTP graph, not silently delegate its sum order to NCCL.
     */
    TensorArena arena;
    LayerWeights layer = makeFALayerWeights(arena, config);
    layer.wo = arena.rowParallelFP32(
        {static_cast<size_t>(config.d_model),
         static_cast<size_t>(config.d_model)},
        /*rank=*/0,
        /*world_size=*/4);

    TestableQwen35MoEGraph mtp_off_builder(config, nullptr);
    auto mtp_off_buffers =
        makeFAActivationBuffers(arena, /*tokens=*/1, config);
    int mtp_off_position = 0;
    ComputeGraph mtp_off_graph = mtp_off_builder.buildAttentionGraphForPhase(
        layer,
        mtp_off_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/1,
        /*batch_size=*/1,
        /*kv_cache=*/nullptr,
        &mtp_off_position,
        DeviceId::cuda(0),
        ForwardExecutionPhase::Decode);
    const auto *mtp_off_node =
        mtp_off_graph.getNode("layer0_wo_allreduce");
    ASSERT_NE(mtp_off_node, nullptr);
    const auto *mtp_off_stage = dynamic_cast<const TPAllreduceStage *>(
        mtp_off_node->stage.get());
    ASSERT_NE(mtp_off_stage, nullptr);
    EXPECT_EQ(
        mtp_off_stage->getArithmeticPolicy(),
        TPAllreduceArithmeticPolicy::CanonicalRankOrder);
    EXPECT_EQ(mtp_off_stage->getPrecision(), "fp32");

    config.mtp.enabled = true;
    config.mtp.draft_tokens = 15;
    config.mtp.graph_capacity_draft_tokens = 15;

    TestableQwen35MoEGraph serial_builder(config, nullptr);
    auto serial_buffers = makeFAActivationBuffers(arena, /*tokens=*/1, config);
    int serial_position = 0;
    ComputeGraph serial_graph = serial_builder.buildAttentionGraphForPhase(
        layer,
        serial_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/1,
        /*batch_size=*/1,
        /*kv_cache=*/nullptr,
        &serial_position,
        DeviceId::cuda(0),
        ForwardExecutionPhase::Decode);
    const auto *serial_node = serial_graph.getNode("layer0_wo_allreduce");
    ASSERT_NE(serial_node, nullptr);
    const auto *serial_stage = dynamic_cast<const TPAllreduceStage *>(
        serial_node->stage.get());
    ASSERT_NE(serial_stage, nullptr);
    EXPECT_EQ(
        serial_stage->getArithmeticPolicy(),
        TPAllreduceArithmeticPolicy::CanonicalRankOrder);
    EXPECT_EQ(serial_stage->getPrecision(), "fp32");
    const auto serial_workspace =
        serial_stage->getWorkspaceRequirements(1, config.d_model, config.d_model);
    ASSERT_EQ(serial_workspace.buffers.size(), 1u);
    EXPECT_EQ(
        serial_workspace.buffers.front().size_bytes,
        static_cast<size_t>(config.d_model) * 4u * sizeof(float));
    // A canonical predictor reduction can also execute inside prefill; phase
    // filtering must preserve the exact bank selected by its arithmetic policy.
    EXPECT_EQ(
        serial_workspace.buffers.front().regime,
        WorkspaceExecutionRegime::Any);

    GraphConfig grouped_config = config;
    grouped_config.grouped_mtp_verifier = true;
    grouped_config.compute_all_position_logits = true;
    TestableQwen35MoEGraph grouped_builder(grouped_config, nullptr);
    auto grouped_buffers =
        makeFAActivationBuffers(arena, /*tokens=*/16, grouped_config);
    std::array<int, 16> grouped_positions{};
    std::iota(grouped_positions.begin(), grouped_positions.end(), 0);
    ComputeGraph grouped_graph = grouped_builder.buildAttentionGraphForPhase(
        layer,
        grouped_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/16,
        /*batch_size=*/1,
        /*kv_cache=*/nullptr,
        grouped_positions.data(),
        DeviceId::cuda(0),
        ForwardExecutionPhase::Decode);
    const auto *grouped_node = grouped_graph.getNode("layer0_wo_allreduce");
    ASSERT_NE(grouped_node, nullptr);
    const auto *grouped_stage = dynamic_cast<const TPAllreduceStage *>(
        grouped_node->stage.get());
    ASSERT_NE(grouped_stage, nullptr);
    EXPECT_EQ(
        grouped_stage->getArithmeticPolicy(),
        TPAllreduceArithmeticPolicy::CanonicalRankOrder);
    EXPECT_EQ(grouped_stage->getPrecision(), "fp32");

    TestableQwen35MoEGraph prefill_builder(config, nullptr);
    auto prefill_buffers = makeFAActivationBuffers(arena, /*tokens=*/2, config);
    int prefill_positions[2] = {0, 1};
    ComputeGraph prefill_graph = prefill_builder.buildAttentionGraphForPhase(
        layer,
        prefill_buffers,
        /*layer_idx=*/0,
        /*seq_len=*/2,
        /*batch_size=*/1,
        /*kv_cache=*/nullptr,
        prefill_positions,
        DeviceId::cuda(0),
        ForwardExecutionPhase::Prefill);
    const auto *prefill_node = prefill_graph.getNode("layer0_wo_allreduce");
    ASSERT_NE(prefill_node, nullptr);
    const auto *prefill_stage = dynamic_cast<const TPAllreduceStage *>(
        prefill_node->stage.get());
    ASSERT_NE(prefill_stage, nullptr);
    EXPECT_EQ(
        prefill_stage->getArithmeticPolicy(),
        TPAllreduceArithmeticPolicy::NativeCollective);
}

TEST(Test__Qwen35MoEGraph, FullForwardGraphActivatesDenseDecodeReplicatedScope)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.n_layers = 1;
    config.total_n_layers = 1;
    config.max_seq_len = 16;
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.ffn_column_parallel = true;
    config.vocab_local = config.vocab_size;
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 15;

    TensorArena arena;
    ModelWeights weights = makeFullForwardModelWeights(arena, config);

    WeightBinding decode_embedding = makeTestBinding(weights.embedding_table);
    WeightBinding decode_final_norm = makeTestBinding(weights.final_norm);
    WeightBinding decode_lm_head = makeTestBinding(weights.lm_head);

    ModelWeightBindings decode_bindings = makeDecodeDenseBindingSource();
    decode_bindings.embedding_table = &decode_embedding;
    decode_bindings.final_norm = &decode_final_norm;
    decode_bindings.lm_head = &decode_lm_head;

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setDecodeReplicatedDenseWeightBindings(decode_bindings);
    graph_builder.setWeights(weights);
    graph_builder.setBuffers(makeFullForwardModelBuffers(arena, /*tokens=*/16, config));

    std::vector<int> token_ids(16, 0);
    std::vector<int> position_ids(16, 0);
    std::iota(position_ids.begin(), position_ids.end(), 0);
    ForwardInput decode_input;
    decode_input.token_ids = token_ids.data();
    decode_input.position_ids = position_ids.data();
    decode_input.batch_size = 1;
    decode_input.seq_len = 1;
    decode_input.device = DeviceId::cpu();
    decode_input.execution_phase = ForwardExecutionPhase::Decode;
    ForwardOutput decode_output;

    ComputeGraph decode_graph = graph_builder.buildFullForwardGraph(decode_input, decode_output);
    ASSERT_NE(decode_graph.getNode("layer0_down_proj"), nullptr);
    EXPECT_EQ(decode_graph.getNode("layer0_down_allreduce"), nullptr)
        << "Direct full-forward decode graphs must enter the replicated-dense scope before inserting dense TP collectives";

    ForwardInput prefill_input = decode_input;
    /*
     * Fourteen rows deliberately sit inside the configured MTP target-row
     * capacity of sixteen. The graph must still obey the caller's typed
     * prefill phase; treating M <= 16 as a verifier previously selected the
     * replicated GDN projection and published a wider workspace ABI than the
     * eager prefill-family manifest.
     */
    prefill_input.seq_len = 14;
    prefill_input.execution_phase = ForwardExecutionPhase::Prefill;
    ForwardOutput prefill_output;

    ComputeGraph prefill_graph = graph_builder.buildFullForwardGraph(prefill_input, prefill_output);
    ASSERT_NE(prefill_graph.getNode("layer0_down_proj"), nullptr);
    EXPECT_NE(prefill_graph.getNode("layer0_down_allreduce"), nullptr)
        << "Prefill full-forward graphs still compute dense TP partials and must keep the dense FFN allreduce";
}

/**
 * @brief Preserve contiguous GPU-prefill position ownership through the Qwen adapter.
 *
 * ForwardExecutionEngine represents a single-request bucketed GPU prefill with
 * ForwardPositionPolicy::ContiguousOffset and deliberately leaves both position
 * row pointers null. QwenGraphBase::buildForwardGraph() is the production
 * IGraphBuilder entry point. It must copy that policy together with the rest of
 * ForwardInput; silently reverting to ExplicitRows makes a valid graph fail
 * before launch and previously surfaced only in prefix-cache LocalTP E2E runs.
 */
TEST(Test__Qwen35MoEGraph, ForwardAdapterPreservesContiguousPositionPolicy)
{
    GraphConfig config = makeMoEConfig();
    config.n_layers = 1;
    config.total_n_layers = 1;
    config.max_seq_len = 2;
    config.vocab_local = config.vocab_size;

    TensorArena arena;
    ModelWeights weights = makeFullForwardModelWeights(arena, config);

    Qwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setWeights(weights);
    graph_builder.setBuffers(
        makeFullForwardModelBuffers(arena, /*tokens=*/2, config));

    std::vector<int> token_ids = {0, 1};
    ForwardInput input;
    input.token_ids = token_ids.data();
    input.position_ids = nullptr;
    input.position_ids_device = nullptr;
    input.position_policy = ForwardPositionPolicy::ContiguousOffset;
    input.batch_size = 1;
    input.seq_len = 2;
    input.position_offset = 32;
    input.token_offset = 32;
    input.device = DeviceId::cpu();
    ForwardOutput output;

    ComputeGraph graph;
    EXPECT_NO_THROW(graph = graph_builder.buildForwardGraph(input, output));
    EXPECT_GT(graph.size(), 0u);
    EXPECT_NE(graph.getNode("embedding"), nullptr);
}

/**
 * @brief Prove that a LocalTP graph publishes the tensor its LM head writes.
 *
 * LocalTP is coordinated inside one process rather than through a multi-rank
 * MPI vocabulary allgather. Its participant graph therefore ends at the local
 * vocabulary shard. Advertising the dormant full-vocabulary arena allocation
 * as ForwardOutput used to make the post-launch event boundary publish a tensor
 * with no GPU storage, even though LOGITS_LOCAL had been produced correctly.
 */
TEST(Test__Qwen35MoEGraph, LocalTPColumnParallelForwardPublishesLocalLogits)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices(
        {GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.n_layers = 1;
    config.total_n_layers = 1;
    config.max_seq_len = 2;
    config.dense_tp_enabled = true;
    config.lm_head_column_parallel = true;
    config.mtp.terminal_head_policy =
        MTPTerminalHeadPolicy::VocabularySharded;
    config.vocab_local = config.vocab_size / 2;

    TensorArena arena;
    ModelWeights weights = makeFullForwardModelWeights(arena, config);
    ModelBuffers buffers =
        makeFullForwardModelBuffers(arena, /*tokens=*/2, config);
    TensorBase *const full_logits = buffers.logits;
    TensorBase *const local_logits = buffers.logits_local;

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setWeights(weights);
    graph_builder.setBuffers(buffers);

    std::vector<int> token_ids = {0, 1};
    std::vector<int> position_ids = {0, 1};
    ForwardInput input;
    input.token_ids = token_ids.data();
    input.position_ids = position_ids.data();
    input.batch_size = 1;
    input.seq_len = 2;
    input.device = DeviceId::cpu();
    ForwardOutput output;

    ComputeGraph graph =
        graph_builder.buildFullForwardGraph(input, output);

    ASSERT_NE(graph.getNode("lm_head"), nullptr);
    EXPECT_EQ(graph.getNode("lm_head_allgather"), nullptr)
        << "A LocalTP participant must not route logits through a one-rank MPI allgather";
    EXPECT_EQ(output.logits, local_logits)
        << "ForwardOutput must name the tensor written by the terminal LM head";
    EXPECT_NE(output.logits, full_logits)
        << "The dormant full-vocabulary allocation is not a graph result";
}

TEST(Test__Qwen35MoEGraph, CPUAllPositionMoEVerifierUsesDecodeEquivalentExpertPath)
{
    GraphConfig config = makeMoEConfig();
    config.grouped_mtp_verifier = true;
    config.compute_all_position_logits = true;
    std::shared_ptr<PreparedWeightStore> prepared_admission;
    Qwen35MoEGraph graph_builder(config, nullptr);

    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    prepared_admission=admitStandaloneCPUFFN(config,layer,graph_builder);
    auto buffers = makeActivationBuffers(arena, /*tokens=*/2, config.d_model,
                                         config.moe.num_experts, config.moe.top_k);

    ComputeGraph graph = graph_builder.buildFFNGraph(
        layer, buffers, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, DeviceId::cpu(),
        /*device_state_publication_stream=*/nullptr);

    auto *node = graph.getNode("layer0_moe_expert_ffn");
    ASSERT_NE(node, nullptr);
    auto *stage = dynamic_cast<MoEExpertComputeStage *>(node->stage.get());
    ASSERT_NE(stage, nullptr);
    EXPECT_TRUE(stage->usesCPUDecodeEquivalentVerifierPrefillForTesting());

    auto *shared_node = graph.getNode("layer0_shared_expert_ffn");
    ASSERT_NE(shared_node, nullptr);
    auto *shared_stage = dynamic_cast<SharedExpertFFNStage *>(shared_node->stage.get());
    ASSERT_NE(shared_stage, nullptr);
    EXPECT_TRUE(shared_stage->usesCPUDecodeEquivalentVerifierPrefillForTesting());
}

/**
 * @brief GPU FFN construction must fail before touching a backend on null stream.
 *
 * The test deliberately uses host tensors and does not initialize either GPU
 * backend. A successful exception therefore proves that stream ownership is
 * validated at the public graph-builder boundary rather than after allocation
 * or publication has already begun.
 */
TEST(Test__Qwen35MoEGraph, GPUFFNGraphBuildRejectsNullPublicationStreamBeforeDeviceWork)
{
    GraphConfig config = makeMoEConfig();
    Qwen35MoEGraph graph_builder(config, nullptr);

    TensorArena arena;
    auto layer = makeMoELayerWeights(arena);
    auto buffers = makeActivationBuffers(
        arena,
        /*tokens=*/2,
        config.d_model,
        config.moe.num_experts,
        config.moe.top_k);

    for (const DeviceId device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        SCOPED_TRACE("device=" + device.to_string());
        EXPECT_THROW(
            graph_builder.buildFFNGraph(
                layer,
                buffers,
                /*layer_idx=*/0,
                /*seq_len=*/2,
                /*batch_size=*/1,
                device,
                /*device_state_publication_stream=*/nullptr),
            std::invalid_argument);
    }
}

/**
 * @brief Padded prefill checkpoints must read the arena-owned real row count.
 *
 * The regression uses the exact geometry that exposed the bug: a 443-token
 * request replayed through an M=512 graph. Unit tests inspect the centralized
 * graph policy only and therefore use an opaque pointer rather than allocating
 * or launching on a GPU.
 */
TEST(Test__Qwen35MoEGraph, PaddedPrefillCheckpointsUseResidentRequestLength)
{
    constexpr uintptr_t kOpaqueDeviceAddress = 0x2000;
    const auto *request_length_device =
        reinterpret_cast<const int32_t *>(kOpaqueDeviceAddress);

    GraphConfig config = makeMoEConfig();
    TestableQwen35MoEGraph graph_builder(config, nullptr);
    const auto params =
        graph_builder.mirroredCheckpointRowParamsForTesting(
            /*total_tokens=*/512,
            DeviceId::rocm(0),
            request_length_device);

    EXPECT_EQ(
        params.selection_policy,
        HiddenStateRowSelectStage::SelectionPolicy::
            DeviceResidentRequestLength);
    EXPECT_EQ(
        params.request_sequence_length_device,
        request_length_device);
}

/**
 * @brief Refuse an ambiguous GPU prefill checkpoint at graph construction.
 *
 * A missing resident length cannot be repaired during graph replay without
 * reintroducing mutable host row state. Failing construction is therefore the
 * only valid behavior when diagnostics are enabled for an ordinary prefill.
 */
TEST(Test__Qwen35MoEGraph, PaddedPrefillCheckpointRejectsMissingResidentLength)
{
    GraphConfig config = makeMoEConfig();
    TestableQwen35MoEGraph graph_builder(config, nullptr);

    EXPECT_THROW(
        (void)graph_builder.mirroredCheckpointRowParamsForTesting(
            /*total_tokens=*/512,
            DeviceId::rocm(0),
            /*sequence_lengths_device=*/nullptr),
        std::runtime_error);
}

/**
 * @brief Budget-truncated grouped checkpoints use their resident logical M.
 *
 * A depth-three verifier can execute only two rows when the response budget is
 * nearly exhausted. The captured M=3 graph must select row `length - 1` from
 * its persistent device metadata instead of observing padded physical row 2.
 */
TEST(Test__Qwen35MoEGraph, GroupedVerifierCheckpointsUseResidentRequestLength)
{
    constexpr uintptr_t kOpaqueDeviceAddress = 0x3000;
    const auto *request_length_device =
        reinterpret_cast<const int32_t *>(kOpaqueDeviceAddress);
    GraphConfig config = makeMoEConfig();
    config.grouped_mtp_verifier = true;
    config.compute_all_position_logits = true;
    TestableQwen35MoEGraph graph_builder(config, nullptr);
    const auto params =
        graph_builder.mirroredCheckpointRowParamsForTesting(
            /*total_tokens=*/4,
            DeviceId::cuda(0),
            request_length_device);

    EXPECT_EQ(
        params.selection_policy,
        HiddenStateRowSelectStage::SelectionPolicy::
            DeviceResidentRequestLength);
    EXPECT_EQ(params.request_sequence_length_device, request_length_device);
}

/**
 * @brief Refuse grouped diagnostics without the device owner of logical M.
 */
TEST(Test__Qwen35MoEGraph, GroupedVerifierCheckpointRejectsMissingResidentLength)
{
    GraphConfig config = makeMoEConfig();
    config.grouped_mtp_verifier = true;
    config.compute_all_position_logits = true;
    TestableQwen35MoEGraph graph_builder(config, nullptr);

    EXPECT_THROW(
        (void)graph_builder.mirroredCheckpointRowParamsForTesting(
            /*total_tokens=*/3,
            DeviceId::cuda(0),
            /*sequence_lengths_device=*/nullptr),
        std::runtime_error);
}

TEST(Test__Qwen35MoEGraph, SchemaDefaultsRoutedExpertWeightsToExpertParallel)
{
    Qwen35MoESchemaFactory factory;
    WeightShardingConfig sharding = factory.getWeightShardingConfig();

    EXPECT_EQ(sharding.getMode("blk.0.ffn_gate_exps.weight"), WeightShardingMode::ExpertIdApportioned);
    EXPECT_EQ(sharding.getMode("blk.0.ffn_up_exps.weight"), WeightShardingMode::ExpertIdApportioned);
    EXPECT_EQ(sharding.getMode("blk.0.ffn_down_exps.weight"), WeightShardingMode::ExpertIdApportioned);
}

TEST(Test__Qwen35MoEGraph, SnapshotShardingDeclaresFinalCombinedOutputReplicated)
{
    Qwen35MoESchemaFactory factory;
    StageShardingConfig sharding = factory.getStageShardingConfig();

    EXPECT_EQ(sharding.at("MOE_EXPERT_OUTPUT"), SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(sharding.at("MOE_SHARED_EXPERT_OUTPUT"), SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(sharding.at("MOE_SHARED_GATE_OUTPUT"), SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(sharding.at("MOE_COMBINED_OUTPUT"), SnapshotShardingMode::REPLICATED)
        << "The final combine consumes branch outputs after their production "
           "collectives and must never be reconstructed from participant partials";
    EXPECT_EQ(sharding.at("MOE_EXPERT_OUTPUT_ALLREDUCED"), SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(sharding.at("MOE_SHARED_EXPERT_OUTPUT_ALLREDUCED"), SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("MOE_ROUTE_CONTRIBUTIONS"),
        SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(sharding.count("MOE_COMBINED_OUTPUT_ALLREDUCED"), 0u)
        << "The combined-output allreduce was retired when branch-wise reduction "
           "became the byte-stable production topology";

    EXPECT_EQ(
        sharding.at("MOE_SHARED_RANK_BANK_PUBLISH"),
        SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(
        sharding.at("MOE_CANONICAL_PUBLICATION_REDUCE_TO_ROOT"),
        SnapshotShardingMode::ROOT_ONLY);
    EXPECT_EQ(
        sharding.at("MOE_CANONICAL_ROUTES_GATHER_TO_ROOT"),
        SnapshotShardingMode::ROOT_ONLY);
    EXPECT_EQ(
        sharding.at("MOE_CANONICAL_ROUTES_REDUCE_TO_ROOT"),
        SnapshotShardingMode::ROOT_ONLY);
    EXPECT_EQ(
        sharding.at("MOE_DOMAIN_ROUTE_PARTICIPANT_IDS"),
        SnapshotShardingMode::ROOT_ONLY)
        << "The continuation root owns the device-published domain schedule";
    EXPECT_EQ(
        sharding.at("MOE_RUNTIME_ROUTE_WEIGHTS"),
        SnapshotShardingMode::ROOT_ONLY)
        << "The continuation root owns the exact post-filter execution weight";
    EXPECT_EQ(
        sharding.at("MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK0"),
        SnapshotShardingMode::ROOT_ONLY);
    EXPECT_EQ(
        sharding.at("MOE_OVERLAY_ROUTE_BANK0_EPOCH"),
        SnapshotShardingMode::ROOT_ONLY);
    EXPECT_EQ(
        sharding.at("MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK1"),
        SnapshotShardingMode::ROOT_ONLY);
    EXPECT_EQ(
        sharding.at("MOE_OVERLAY_ROUTE_BANK1_EPOCH"),
        SnapshotShardingMode::ROOT_ONLY);
    EXPECT_EQ(
        sharding.at("MOE_OVERLAY_ROUTE_SELECTED_BANK"),
        SnapshotShardingMode::ROOT_ONLY)
        << "Global placement evidence must retain the request-pinned device "
           "selector instead of rebuilding placement from host topology";
    EXPECT_EQ(
        sharding.at("MOE_CANONICAL_PUBLICATION_BROADCAST"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("MTP_TERMINAL_HIDDEN_ROW_SELECT"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("MTP_TERMINAL_HIDDEN_CONTIGUOUS_ROWS_*"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("MTP_TERMINAL_HIDDEN_DEVICE_ACCEPTED_ROWS_*"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("MTP_TERMINAL_HIDDEN_REQUEST_ROWS_*"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("NORM_HIDDEN"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("NORM_EMBEDDING"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("CONCAT"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("FC"),
        SnapshotShardingMode::REPLICATED);
}

/**
 * @brief MTP sidecars need MoE scratch capacity even when normal decode is one row.
 *
 * The main MoE graph and the MTP sidecar intentionally share the same
 * `BufferId`s for routed/shared MoE scratch so snapshot names, stage contracts,
 * and publication hooks stay stable.  During normal decode the resolver sees
 * `seq_len == 1`, but a depth-0 sidecar can still execute up to the configured
 * verifier-row capacity. Resolving these buffers to one row would let the
 * sidecar write the full runtime-M verifier batch into a one-row tensor.
 */
TEST(Test__Qwen35MoEGraph, MTPDecodeMoEBuffersReserveVerifierRows)
{
    GraphConfig config = makeMoEConfig();
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 15;
    config.moe.intermediate_size = 3;
    config.moe.shared_intermediate_size = 7;
    const size_t expected_rows =
        static_cast<size_t>(resolveMTPMaxTargetQueryRows(config.mtp));

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    const GraphResolverConfig resolver_config =
        graph_builder.getResolverConfig(/*seq_len=*/1);
    const auto rows_it =
        resolver_config.custom_formulas.find("moe_activation_rows");
    ASSERT_NE(rows_it, resolver_config.custom_formulas.end());
    EXPECT_EQ(rows_it->second, expected_rows);
    const auto width_it =
        resolver_config.custom_formulas.find("moe_ffn_intermediate_max");
    ASSERT_NE(width_it, resolver_config.custom_formulas.end());
    EXPECT_EQ(width_it->second, 7u)
        << "The reusable scratch pair must cover the wider shared FFN, not "
           "only routed-expert intermediate width.";

    Qwen35MoESchemaFactory factory;
    const GraphSchema schema = factory.createSchema();
    const StageBufferRequirements requirements =
        BufferAllocator::resolveLayerBuffers(schema, resolver_config);

    for (const char *name : {
             "moe_expert_indices",
             "moe_expert_weights",
             "moe_combined_output",
             "moe_shared_expert_output",
             "moe_gate_scratch",
             "moe_up_scratch",
         })
    {
        const BufferDescriptor *buffer = findBuffer(requirements, name);
        ASSERT_NE(buffer, nullptr) << name;
        ASSERT_FALSE(buffer->shape.empty()) << name;
        EXPECT_EQ(buffer->shape[0], expected_rows)
            << name << " must reserve every depth-0 verifier row";
        if (std::string(name) == "moe_gate_scratch" ||
            std::string(name) == "moe_up_scratch")
        {
            ASSERT_GE(buffer->shape.size(), 2u);
            EXPECT_EQ(buffer->shape[1], 7u)
                << name << " must cover the largest routed/shared FFN width";
        }
    }
}

TEST(Test__Qwen35MoEGraph, CPUAttentionPublishesPostRotaryNativeKDespiteGpuReadPreference)
{
    GraphConfig config = makeMoEConfig();
    config.layer_types = {"full_attention", "gdn"};
    config.partial_rotary_factor = 0.5f;
    config.rope_on_read = true;

    Qwen35MoEGraph graph_builder(config, nullptr);
    TensorArena arena;
    auto layer = makeFALayerWeights(arena, config);
    auto buffers = makeFAActivationBuffers(arena, /*tokens=*/2, config);

    MockMPIContext mpi_ctx;
    llaminar::v2::kernels::KVCacheConfig kv_config;
    kv_config.precision = ActivationPrecision::FP16;
    kv_config.device = DeviceId::cpu();
    kv_config.num_layers = 1;
    kv_config.batch_size = 1;
    kv_config.max_seq_len = 8;
    kv_config.n_kv_heads = config.n_kv_heads;
    kv_config.head_dim = config.head_dim;
    kv_config.mpi_ctx = &mpi_ctx;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(kv_config);
    ASSERT_NE(kv_cache, nullptr);

    ComputeGraph graph = graph_builder.buildAttentionGraph(
        layer, buffers, /*layer_idx=*/0, /*seq_len=*/2, /*batch_size=*/1,
        kv_cache.get(), /*position_ids=*/nullptr, DeviceId::cpu());

    ASSERT_NE(graph.getNode("layer0_kv_append"), nullptr);
    ASSERT_NE(graph.getNode("layer0_rope"), nullptr);
    ASSERT_NE(graph.getNode("layer0_k_norm"), nullptr);

    const auto *rope = dynamic_cast<const RoPEStage *>(
        graph.getNode("layer0_rope")->stage.get());
    ASSERT_NE(rope, nullptr);
    EXPECT_FALSE(rope->getParams().skip_k);

    const auto *attention = dynamic_cast<const AttentionComputeStage *>(
        graph.getNode("layer0_attention")->stage.get());
    ASSERT_NE(attention, nullptr);
    EXPECT_EQ(
        attention->getParams().execution_policy.key_cache.encoding,
        attention::AttentionKeyCacheEncoding::PostRotary);
    EXPECT_EQ(
        attention->getParams().execution_policy.prefill_parallel_axis,
        attention::AttentionPrefillParallelAxis::GeometrySelected)
        << "CPU production graphs must let the backend select byte-equivalent "
           "query or K/V-context ownership from immutable geometry";

    EXPECT_TRUE(hasDependency(graph, "layer0_rope", "layer0_k_norm"));
    EXPECT_TRUE(hasDependency(graph, "layer0_kv_append", "layer0_rope"))
        << "CPU native cache bytes must be transformed once before publication";
}

/**
 * @brief Lock the Qwen graph's device-derived causal-mask ownership policy.
 *
 * `workspace_mask` historically aliased the shared GEMM scratch allocation.
 * No graph stage materialized additive-mask values into that buffer, so a
 * captured suffix could reinterpret unrelated GEMM output as an attention
 * mask after its live KV length changed.  The attention kernels already own
 * causal and continuation bounds through device-resident parameters.  This
 * construction-only unit test supplies an unmistakably non-null legacy mask
 * pointer and proves the declarative Qwen builder deliberately does not bind
 * it to the production attention stage.
 */
TEST(Test__Qwen35MoEGraph, AttentionDoesNotBindRecycledGemmScratchAsExternalMask)
{
    GraphConfig config = makeMoEConfig();
    config.layer_types = {"full_attention", "gdn"};

    Qwen35MoEGraph graph_builder(config, nullptr);
    TensorArena arena;
    auto layer = makeFALayerWeights(arena, config);
    auto buffers = makeFAActivationBuffers(arena, /*tokens=*/2, config);
    buffers.workspace_mask = arena.fp32({2, 2});
    ASSERT_NE(buffers.workspace_mask, nullptr);

    MockMPIContext mpi_ctx;
    llaminar::v2::kernels::KVCacheConfig kv_config;
    kv_config.precision = ActivationPrecision::FP16;
    kv_config.device = DeviceId::cpu();
    kv_config.num_layers = 1;
    kv_config.batch_size = 1;
    kv_config.max_seq_len = 8;
    kv_config.n_kv_heads = config.n_kv_heads;
    kv_config.head_dim = config.head_dim;
    kv_config.mpi_ctx = &mpi_ctx;
    auto kv_cache =
        llaminar::v2::kernels::KernelFactory::createKVCache(kv_config);
    ASSERT_NE(kv_cache, nullptr);

    ComputeGraph graph = graph_builder.buildAttentionGraph(
        layer,
        buffers,
        /*layer_idx=*/0,
        /*seq_len=*/2,
        /*batch_size=*/1,
        kv_cache.get(),
        /*position_ids=*/nullptr,
        DeviceId::cpu());

    const auto *attention_node = graph.getNode("layer0_attention");
    ASSERT_NE(attention_node, nullptr);
    const auto *attention =
        dynamic_cast<const AttentionComputeStage *>(
            attention_node->stage.get());
    ASSERT_NE(attention, nullptr);
    EXPECT_EQ(attention->getParams().workspace_mask, nullptr)
        << "Qwen graph attention must derive causal geometry internally, not "
           "consume the legacy GEMM scratch alias as an additive mask";
}

TEST(Test__Qwen35MoEGraph, PhaseSplitPrefillSeedsReplicatedDecodeKVCacheWithPostRotaryFullKVRows)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});
    tp_ctx->setBackend(CollectiveBackendType::NCCL);
    tp_ctx->setRawAllgatherGraphCaptureSupported(true);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.default_device = DeviceId::cuda(0);
    config.n_layers = 1;
    config.total_n_layers = 1;
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.qkv_column_parallel = true;
    config.local_n_heads = 1;
    config.local_n_kv_heads = 1;
    config.n_heads = 2;
    config.n_kv_heads = 2;
    config.head_start = 1;
    config.head_dim = 2;
    config.rope_on_read = true;

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setDecodeReplicatedDenseWeightBindings(makeDecodeDenseBindingSource());

    TensorArena arena;
    LayerWeights layer;
    layer.attn_norm = arena.fp32({static_cast<size_t>(config.d_model)});
    layer.wq = arena.fp32({static_cast<size_t>(config.local_n_heads * config.head_dim * 2),
                           static_cast<size_t>(config.d_model)});
    layer.wk = arena.fp32({static_cast<size_t>(config.local_n_kv_heads * config.head_dim),
                           static_cast<size_t>(config.d_model)});
    layer.wv = arena.fp32({static_cast<size_t>(config.local_n_kv_heads * config.head_dim),
                           static_cast<size_t>(config.d_model)});
    layer.wo = arena.rowParallelFP32({static_cast<size_t>(config.d_model),
                                      static_cast<size_t>(config.local_n_heads * config.head_dim)});
    layer.q_norm = arena.fp32({static_cast<size_t>(config.head_dim)});
    layer.k_norm = arena.fp32({static_cast<size_t>(config.head_dim)});

    constexpr int tokens = 2;
    const int local_q_dim = config.local_n_heads * config.head_dim;
    const int local_kv_dim = config.local_n_kv_heads * config.head_dim;
    const int full_kv_dim = config.n_kv_heads * config.head_dim;

    ActivationBuffers buffers;
    buffers.current_hidden = arena.fp32({tokens, static_cast<size_t>(config.d_model)});
    buffers.normalized = arena.fp32({tokens, static_cast<size_t>(config.d_model)});
    buffers.Q = arena.fp32({tokens, static_cast<size_t>(local_q_dim)});
    // Production phase-split arenas keep K/V storage wide enough for replicated
    // decode.  The prefill handoff must still move only the TP-local prefix.
    buffers.K = arena.fp32({tokens, static_cast<size_t>(full_kv_dim)});
    buffers.V = arena.fp32({tokens, static_cast<size_t>(full_kv_dim)});
    buffers.K_full_prefill = arena.fp32({tokens, static_cast<size_t>(full_kv_dim)});
    buffers.V_full_prefill = arena.fp32({tokens, static_cast<size_t>(full_kv_dim)});
    buffers.attn_output = arena.fp32({tokens, static_cast<size_t>(local_q_dim)});
    buffers.attn_proj = arena.fp32({tokens, static_cast<size_t>(config.d_model)});
    buffers.extensions[BufferId::FA_Q_RAW] =
        arena.fp32({tokens, static_cast<size_t>(local_q_dim * 2)});
    buffers.extensions[BufferId::FA_GATE] =
        arena.fp32({tokens, static_cast<size_t>(local_q_dim)});

    MockMPIContext mpi_ctx;
    llaminar::v2::kernels::KVCacheConfig kv_config;
    kv_config.precision = ActivationPrecision::FP16;
    kv_config.device = DeviceId::cpu();
    kv_config.num_layers = 1;
    kv_config.batch_size = 1;
    kv_config.max_seq_len = 8;
    kv_config.n_kv_heads = config.n_kv_heads;
    kv_config.head_dim = config.head_dim;
    kv_config.mpi_ctx = &mpi_ctx;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(kv_config);
    ASSERT_NE(kv_cache, nullptr);
    ASSERT_FALSE(kv_cache->is_sharded());

    int position_ids[tokens] = {0, 1};
    ComputeGraph graph = graph_builder.buildAttentionGraphForTokenCount(
        layer,
        buffers,
        /*layer_idx=*/0,
        /*seq_len=*/tokens,
        /*batch_size=*/1,
        kv_cache.get(),
        position_ids,
        DeviceId::cuda(0));

    const auto *handoff_node = graph.getNode("layer0_tp_kv_state_allgather");
    ASSERT_NE(handoff_node, nullptr)
        << "Phase-split GPU prefill must gather TP-local K/V into full rows before seeding replicated decode cache";
    const auto *handoff =
        dynamic_cast<const TPKVCacheStateAllGatherStage *>(handoff_node->stage.get());
    ASSERT_NE(handoff, nullptr);
    EXPECT_EQ(handoff->getParams().local_K, buffers.K);
    EXPECT_EQ(handoff->getParams().local_V, buffers.V);
    EXPECT_EQ(handoff->getParams().full_K, buffers.K_full_prefill);
    EXPECT_EQ(handoff->getParams().full_V, buffers.V_full_prefill);
    EXPECT_EQ(handoff->getParams().local_kv_dim, local_kv_dim);
    EXPECT_EQ(handoff->getParams().full_kv_dim, full_kv_dim);
    EXPECT_EQ(handoff->getParams().local_k_stride, local_kv_dim)
        << "Fused QKV writes packed local K rows even when phase-split storage is full-width";
    EXPECT_EQ(handoff->getParams().local_v_stride, local_kv_dim)
        << "Fused QKV writes packed local V rows even when phase-split storage is full-width";
    EXPECT_TRUE(hasDependency(graph, "layer0_rope", "layer0_q_norm"));
    EXPECT_TRUE(hasDependency(graph, "layer0_rope", "layer0_k_norm"));
    EXPECT_TRUE(hasDependency(graph, "layer0_tp_kv_state_allgather", "layer0_rope"))
        << "Native floating caches publish post-RoPE K once, so replicated full rows must consume the complete rotary transform.";

    const auto *kv_append_node = graph.getNode("layer0_kv_append");
    ASSERT_NE(kv_append_node, nullptr);
    const auto *kv_append =
        dynamic_cast<const KVCacheAppendStage *>(kv_append_node->stage.get());
    ASSERT_NE(kv_append, nullptr);
    EXPECT_EQ(kv_append->getParams().K, buffers.K_full_prefill);
    EXPECT_EQ(kv_append->getParams().V, buffers.V_full_prefill);
    EXPECT_TRUE(hasDependency(graph, "layer0_kv_append", "layer0_tp_kv_state_allgather"));

    const auto *rope_node = graph.getNode("layer0_rope");
    ASSERT_NE(rope_node, nullptr);
    const auto *rope = dynamic_cast<const RoPEStage *>(rope_node->stage.get());
    ASSERT_NE(rope, nullptr);
    EXPECT_FALSE(rope->getParams().skip_k)
        << "Native floating phase-split caches retain post-RoPE K and must not re-transform their complete history during decode.";

    const auto *attention_node = graph.getNode("layer0_attention");
    ASSERT_NE(attention_node, nullptr);
    const auto *attention =
        dynamic_cast<const AttentionComputeStage *>(attention_node->stage.get());
    ASSERT_NE(attention, nullptr);
    EXPECT_EQ(attention->getParams().K, buffers.K);
    EXPECT_EQ(attention->getParams().V, buffers.V);
    EXPECT_EQ(attention->getParams().n_heads, config.local_n_heads);
    EXPECT_EQ(attention->getParams().n_kv_heads, config.n_kv_heads);
    EXPECT_EQ(attention->getParams().head_start, config.head_start)
        << "TP-local prefill Q heads must retain their global GQA offset even "
           "when the phase-split cache stores complete KV rows";
    EXPECT_EQ(attention->getParams().gqa_n_rep,
              config.n_heads / config.n_kv_heads);
    EXPECT_NE(attention->getParams().kv_cache, nullptr);
    EXPECT_FALSE(
        attention->getParams().execution_policy.key_cache.transformsOnRead());
    EXPECT_TRUE(hasDependency(graph, "layer0_attention", "layer0_kv_append"));
    EXPECT_TRUE(hasDependency(graph, "layer0_attention", "layer0_rope"))
        << "Local prefill attention must consume RoPE-applied Q/K after the cache handoff captured pre-RoPE K.";
}

/** @test Explicit CPU one-row Prefill still seeds the same full decode cache. */
TEST(Test__Qwen35MoEGraph, CPUPhaseSplitPrefillKeepsExactNativeKVAuthorityForEveryLogicalEndpoint)
{
    for (bool reversed : {false,true})
    for (int participant : {0,1})
    for (int tokens : {1,2})
    {
    SCOPED_TRACE(::testing::Message() << "reversed=" << reversed << " participant=" << participant << " rows=" << tokens);
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices(reversed ? std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::cpu(1),GlobalDeviceAddress::cpu(0)} :
        std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::cpu(0),GlobalDeviceAddress::cpu(1)});
    tp_ctx->setBackend(CollectiveBackendType::HOST);
    tp_ctx->setRawAllgatherGraphCaptureSupported(false);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.default_device = DeviceId::cpu();
    config.tp_device_idx = participant;
    config.n_layers = 1;
    config.total_n_layers = 1;
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.qkv_column_parallel = true;
    config.local_n_heads = 1;
    config.local_n_kv_heads = 1;
    config.n_heads = 2;
    config.n_kv_heads = 2;
    config.head_start = participant;
    config.head_dim = 2;
    config.rope_on_read = true;

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setDecodeReplicatedDenseWeightBindings(makeDecodeDenseBindingSource());

    TensorArena arena;
    LayerWeights layer;
    layer.attn_norm = arena.fp32({static_cast<size_t>(config.d_model)});
    layer.wq = arena.fp32({static_cast<size_t>(config.local_n_heads * config.head_dim * 2),
                           static_cast<size_t>(config.d_model)});
    layer.wk = arena.fp32({static_cast<size_t>(config.local_n_kv_heads * config.head_dim),
                           static_cast<size_t>(config.d_model)});
    layer.wv = arena.fp32({static_cast<size_t>(config.local_n_kv_heads * config.head_dim),
                           static_cast<size_t>(config.d_model)});
    layer.wo = arena.rowParallelFP32({static_cast<size_t>(config.d_model),
                                      static_cast<size_t>(config.local_n_heads * config.head_dim)});
    layer.q_norm = arena.fp32({static_cast<size_t>(config.head_dim)});
    layer.k_norm = arena.fp32({static_cast<size_t>(config.head_dim)});

    const int local_q_dim = config.local_n_heads * config.head_dim;
    const int local_kv_dim = config.local_n_kv_heads * config.head_dim;
    const int full_kv_dim = config.n_kv_heads * config.head_dim;

    ActivationBuffers buffers;
    buffers.current_hidden = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_model)});
    buffers.normalized = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_model)});
    buffers.Q = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(local_q_dim)});
    // Production phase-split arenas keep K/V storage wide enough for replicated
    // decode.  The prefill handoff must still move only the TP-local prefix.
    buffers.K = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(full_kv_dim)});
    buffers.V = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(full_kv_dim)});
    buffers.K_full_prefill = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(full_kv_dim)});
    buffers.V_full_prefill = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(full_kv_dim)});
    buffers.attn_output = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(local_q_dim)});
    buffers.attn_proj = arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(config.d_model)});
    buffers.extensions[BufferId::FA_Q_RAW] =
        arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(local_q_dim * 2)});
    buffers.extensions[BufferId::FA_GATE] =
        arena.fp32({static_cast<size_t>(tokens), static_cast<size_t>(local_q_dim)});

    MockMPIContext mpi_ctx;
    llaminar::v2::kernels::KVCacheConfig kv_config;
    kv_config.precision = ActivationPrecision::FP16;
    kv_config.device = DeviceId::cpu();
    kv_config.num_layers = 1;
    kv_config.batch_size = 1;
    kv_config.max_seq_len = 8;
    kv_config.n_kv_heads = config.n_kv_heads;
    kv_config.head_dim = config.head_dim;
    kv_config.mpi_ctx = &mpi_ctx;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(kv_config);
    ASSERT_NE(kv_cache, nullptr);
    ASSERT_FALSE(kv_cache->is_sharded());

    int position_ids[2] = {0, 1};
    ComputeGraph graph = graph_builder.buildAttentionGraphForPhase(
        layer,
        buffers,
        /*layer_idx=*/0,
        /*seq_len=*/tokens,
        /*batch_size=*/1,
        kv_cache.get(),
        position_ids,
        DeviceId::cpu(),ForwardExecutionPhase::Prefill);

    const auto *handoff_node = graph.getNode("layer0_tp_kv_state_allgather");
    ASSERT_NE(handoff_node, nullptr)
        << "Phase-split CPU prefill must gather TP-local K/V into full rows before seeding replicated decode cache";
    const auto *handoff =
        dynamic_cast<const TPKVCacheStateAllGatherStage *>(handoff_node->stage.get());
    ASSERT_NE(handoff, nullptr);
    EXPECT_EQ(handoff->getParams().local_K, buffers.K);
    EXPECT_EQ(handoff->getParams().local_V, buffers.V);
    EXPECT_EQ(handoff->getParams().full_K, buffers.K_full_prefill);
    EXPECT_EQ(handoff->getParams().full_V, buffers.V_full_prefill);
    EXPECT_EQ(handoff->getParams().local_kv_dim, local_kv_dim);
    EXPECT_EQ(handoff->getParams().full_kv_dim, full_kv_dim);
    EXPECT_EQ(handoff->getParams().local_k_stride, local_kv_dim)
        << "Fused QKV writes packed local K rows even when phase-split storage is full-width";
    EXPECT_EQ(handoff->getParams().local_v_stride, local_kv_dim)
        << "Fused QKV writes packed local V rows even when phase-split storage is full-width";
    EXPECT_TRUE(hasDependency(graph, "layer0_rope", "layer0_q_norm"));
    EXPECT_TRUE(hasDependency(graph, "layer0_rope", "layer0_k_norm"));
    EXPECT_TRUE(hasDependency(graph, "layer0_tp_kv_state_allgather", "layer0_rope"))
        << "Native floating caches publish post-RoPE K once, so replicated full rows must consume the complete rotary transform.";

    const auto *kv_append_node = graph.getNode("layer0_kv_append");
    ASSERT_NE(kv_append_node, nullptr);
    const auto *kv_append =
        dynamic_cast<const KVCacheAppendStage *>(kv_append_node->stage.get());
    ASSERT_NE(kv_append, nullptr);
    EXPECT_EQ(kv_append->getParams().K, buffers.K_full_prefill);
    EXPECT_EQ(kv_append->getParams().V, buffers.V_full_prefill);
    EXPECT_TRUE(hasDependency(graph, "layer0_kv_append", "layer0_tp_kv_state_allgather"));

    const auto *rope_node = graph.getNode("layer0_rope");
    ASSERT_NE(rope_node, nullptr);
    const auto *rope = dynamic_cast<const RoPEStage *>(rope_node->stage.get());
    ASSERT_NE(rope, nullptr);
    EXPECT_FALSE(rope->getParams().skip_k)
        << "Native floating phase-split caches retain post-RoPE K and must not re-transform their complete history during decode.";

    const auto *attention_node = graph.getNode("layer0_attention");
    ASSERT_NE(attention_node, nullptr);
    const auto *attention =
        dynamic_cast<const AttentionComputeStage *>(attention_node->stage.get());
    ASSERT_NE(attention, nullptr);
    EXPECT_EQ(attention->getParams().K, buffers.K);
    EXPECT_EQ(attention->getParams().V, buffers.V);
    EXPECT_EQ(attention->getParams().n_heads, config.local_n_heads);
    EXPECT_EQ(attention->getParams().n_kv_heads, config.n_kv_heads);
    EXPECT_EQ(attention->getParams().head_start, config.head_start)
        << "TP-local prefill Q heads must retain their global GQA offset even "
           "when the phase-split cache stores complete KV rows";
    EXPECT_EQ(attention->getParams().gqa_n_rep,
              config.n_heads / config.n_kv_heads);
    EXPECT_NE(attention->getParams().kv_cache, nullptr);
    EXPECT_EQ(handoff->getParams().tp_device_idx,participant);
    EXPECT_EQ(handoff->getParams().tp_ctx,tp_ctx.get());
    EXPECT_EQ(handoff->getParams().tokens,tokens);
    EXPECT_FALSE(
        attention->getParams().execution_policy.key_cache.transformsOnRead());
    EXPECT_TRUE(hasDependency(graph, "layer0_attention", "layer0_kv_append"));
    EXPECT_TRUE(hasDependency(graph, "layer0_attention", "layer0_rope"))
        << "Local prefill attention must consume RoPE-applied Q/K after the cache handoff captured pre-RoPE K.";
    }
}

TEST(Test__Qwen35MoEGraph, DirectAttentionDecodeGraphUsesPhaseSplitReplicatedPostRotaryCachePolicy)
{
    auto tp_ctx = std::make_unique<MockLocalTPContext>();
    tp_ctx->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});
    tp_ctx->setBackend(CollectiveBackendType::NCCL);

    GraphConfig config = makeMoEConfig(tp_ctx.get());
    config.default_device = DeviceId::cuda(0);
    config.n_layers = 1;
    config.total_n_layers = 1;
    config.layer_types = {"full_attention"};
    config.dense_tp_enabled = true;
    config.dense_tp_decode_replicated = true;
    config.qkv_column_parallel = true;
    config.local_n_heads = 1;
    config.local_n_kv_heads = 1;
    config.n_heads = 2;
    config.n_kv_heads = 2;
    config.head_start = 1;
    config.head_dim = 2;
    config.rope_on_read = true;

    TestableQwen35MoEGraph graph_builder(config, nullptr);
    graph_builder.setDecodeReplicatedDenseWeightBindings(makeDecodeDenseBindingSource());

    TensorArena arena;
    auto layer = makeFALayerWeights(arena, config);
    auto buffers = makeFAActivationBuffers(arena, /*tokens=*/1, config);

    MockMPIContext mpi_ctx;
    llaminar::v2::kernels::KVCacheConfig kv_config;
    kv_config.precision = ActivationPrecision::FP16;
    kv_config.device = DeviceId::cpu();
    kv_config.num_layers = 1;
    kv_config.batch_size = 1;
    kv_config.max_seq_len = 8;
    kv_config.n_kv_heads = config.n_kv_heads;
    kv_config.head_dim = config.head_dim;
    kv_config.mpi_ctx = &mpi_ctx;
    auto kv_cache = llaminar::v2::kernels::KernelFactory::createKVCache(kv_config);
    ASSERT_NE(kv_cache, nullptr);

    int position_ids[] = {3};
    ComputeGraph graph = graph_builder.buildAttentionGraph(
        layer,
        buffers,
        /*layer_idx=*/0,
        /*seq_len=*/1,
        /*batch_size=*/1,
        kv_cache.get(),
        position_ids,
        DeviceId::cuda(0));

    EXPECT_EQ(graph.getNode("layer0_tp_kv_state_allgather"), nullptr)
        << "One-token decode must not use the prefill KV handoff.";
    EXPECT_EQ(graph.getNode("layer0_wo_allreduce"), nullptr)
        << "Phase-split replicated decode owns full attention output rows and must not allreduce Wo output.";

    const auto *attention_node = graph.getNode("layer0_attention");
    ASSERT_NE(attention_node, nullptr);
    const auto *attention =
        dynamic_cast<const AttentionComputeStage *>(attention_node->stage.get());
    ASSERT_NE(attention, nullptr);
    EXPECT_EQ(attention->getParams().n_heads, config.n_heads);
    EXPECT_EQ(attention->getParams().n_kv_heads, config.n_kv_heads);
    EXPECT_EQ(attention->getParams().head_start, 0)
        << "a replicated full-Q graph owns global head zero on every "
           "participant, irrespective of that participant's primary TP shard";
    EXPECT_NE(attention->getParams().kv_cache, nullptr);
    EXPECT_FALSE(
        attention->getParams().execution_policy.key_cache.transformsOnRead());
}

/** Runtime construction retains only owned rows on either GPU backend. */
TEST(Test__Qwen35MoEGraph, PipelineStageRuntimeLayoutUsesCompactGlobalRows)
{
    using Peer = Qwen35MoEPrefixRuntimeTestPeer;
    for (const auto device : {DeviceId::cuda(1), DeviceId::rocm(1)})
    for (const int first : {0, 32, 40, std::numeric_limits<int>::max() - 2})
    for (const auto role : {Peer::Role::MainDecodeDurablePlacement, Peer::Role::CurrentBatchLLEPPrefill, Peer::Role::MTPDepth})
    {
        auto config = makeMoEConfig();
        config.pp_layer_offset = first;
        Qwen35MoEGraph graph(config);
        auto layout = Peer::layout(graph, device, role, -1, false);
        EXPECT_EQ(layout.device_id, device);
        EXPECT_EQ(layout.first_model_layer, first);
        EXPECT_EQ(layout.num_layers, 2);
        EXPECT_TRUE(layout.mirror_to_device);
        // Exercise the exact recipe's geometry using real host storage. Unit
        // tests never initialize the inert GPU identity or allocate on it.
        layout.device_id = DeviceId::cpu();
        layout.mirror_to_device = false;
        MoERuntimeTable table(layout);
        EXPECT_EQ(table.layerCount(), 2);
        EXPECT_EQ(table.storageIndexForModelLayer(first + 1), 1u);
        EXPECT_THROW(table.hostLayerState(first - 1), std::out_of_range);
        EXPECT_THROW(table.hostLayerState(first + 2), std::out_of_range);
    }
}

/** Parent and child graph recipes share a stage origin and bounded NextN inventory. */
TEST(Test__Qwen35MoEGraph, PipelineStageRuntimeLayoutCoversTerminalManifest)
{
    using Peer = Qwen35MoEPrefixRuntimeTestPeer;
    for (const int first : {0, 32, 40})
    {
        auto config = makeMoEConfig();
        config.pp_layer_offset = first;
        auto plan = makeOverlayPlan("stage_routed");
        plan->first_model_layer = first;
        plan->placements.clear();
        for (int layer = first; layer < first + 3; ++layer)
            plan->placements.push_back({.layer = layer, .routed_expert_tier = {0, 0}});
        config.moe.routed_expert_plan = plan;
        Qwen35MoEGraph graph(config);
        for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
        {
            const auto parent = Peer::layout(graph, device, Peer::Role::MainDecodeDurablePlacement, -1, true);
            const auto prefill = Peer::layout(graph, device, Peer::Role::CurrentBatchLLEPPrefill, 2, true);
            const auto sidecar = Peer::layout(graph, device, Peer::Role::MTPDepth, 3, true);
            EXPECT_EQ(parent.first_model_layer, first);
            EXPECT_EQ(prefill.first_model_layer, first);
            EXPECT_EQ(sidecar.first_model_layer, first);
            EXPECT_EQ(parent.num_layers, 3);
            EXPECT_EQ(prefill.num_layers, 2);
            EXPECT_EQ(sidecar.num_layers, 3);
            EXPECT_THROW(Peer::layout(graph, device, Peer::Role::MTPDepth, 4, true), std::invalid_argument);
        }
    }
}

/** Same-size foreign manifests and invalid geometry fail before allocating scratch. */
TEST(Test__Qwen35MoEGraph, PipelineStageRuntimeLayoutRejectsForeignOrInvalidScope)
{
    using Peer = Qwen35MoEPrefixRuntimeTestPeer;
    const auto device = DeviceId::cuda(0);
    auto config = makeMoEConfig();
    config.pp_layer_offset = 32;
    Qwen35MoEGraph unbound(config);
    EXPECT_THROW(Peer::layout(unbound, device, Peer::Role::MainDecodeDurablePlacement, -1, true), std::logic_error);
    auto plan = makeOverlayPlan("foreign_stage_routed");
    plan->first_model_layer = 40;
    plan->placements = {{.layer = 40, .routed_expert_tier = {0, 0}},
        {.layer = 41, .routed_expert_tier = {0, 0}}};
    config.moe.routed_expert_plan = plan;
    Qwen35MoEGraph foreign(config);
    EXPECT_THROW(Peer::layout(foreign, device, Peer::Role::MainDecodeDurablePlacement, 2, true), std::invalid_argument);
    EXPECT_THROW(Peer::layout(foreign, device, Peer::Role::MTPDepth, 2, true), std::invalid_argument);
    EXPECT_THROW(Peer::layout(unbound, device, Peer::Role::MainDecodeDurablePlacement, 1, false), std::invalid_argument);
    for (const int first : {-1, std::numeric_limits<int>::max() - 1})
    {
        config = makeMoEConfig();
        config.pp_layer_offset = first;
        Qwen35MoEGraph invalid(config);
        EXPECT_THROW(Peer::layout(invalid, device, Peer::Role::MainDecodeDurablePlacement, -1, false), std::invalid_argument);
    }
}

/** Equal-cardinality stages, devices, roles and depths cannot alias retained metadata. */
TEST(Test__Qwen35MoEGraph, PipelineStageRuntimeLayoutIdentityNamesCompleteStage)
{
    using Peer = Qwen35MoEPrefixRuntimeTestPeer;
    std::unordered_set<std::string> identities;
    for (const int first : {0, 32, 40})
    for (const int count : {2, 3})
    for (const auto device : {DeviceId::cuda(0), DeviceId::cuda(1), DeviceId::rocm(0), DeviceId::rocm(1)})
    {
        auto config = makeMoEConfig();
        config.pp_layer_offset = first;
        config.n_layers = count;
        Qwen35MoEGraph graph(config);
        for (const auto role : {Peer::Role::MainDecodeDurablePlacement, Peer::Role::CurrentBatchLLEPPrefill})
        {
            const auto key = Peer::key(graph, device, role);
            EXPECT_TRUE(identities.insert(key).second);
            EXPECT_EQ(Peer::key(graph, device, role), key);
            EXPECT_THROW(Peer::key(graph, device, role, 0), std::invalid_argument);
        }
        for (int depth = 0; depth < 15; ++depth)
            EXPECT_TRUE(identities.insert(Peer::key(graph, device, Peer::Role::MTPDepth, depth)).second);
        EXPECT_THROW(Peer::key(graph, device, Peer::Role::MTPDepth), std::invalid_argument);
    }
    EXPECT_EQ(identities.size(), 3u * 2u * 4u * 17u);
}

/** The production serializer retains global identities within its exact byte budget. */
TEST(Test__Qwen35MoEGraph, PipelineStagePrefixRoundTripUsesGlobalLayerIdentity)
{
    for (const int first : {0, 32, 40, 64})
    {
        SCOPED_TRACE(first);
        Qwen35MoEGraph graph(makeMoEConfig(), nullptr);
        auto &table = Qwen35MoEPrefixRuntimeTestPeer::install(graph, "stage", first);
        table.hostLayerState(first).decode_histogram[0] = 11;
        table.hostLayerState(first + 1).decode_histogram[1] = 17;
        std::vector<uint8_t> archive;
        ASSERT_TRUE(graph.capturePrefixCacheRuntimeState(archive, nullptr));
        ASSERT_FALSE(archive.empty());
        EXPECT_EQ(archive.size(), graph.prefixCacheRuntimeStateCapacity());
        uint32_t wire_version = 0;
        std::memcpy(&wire_version, archive.data() + 8, sizeof(wire_version));
        PrefixFingerprintMaterial material;
        graph.appendPrefixCacheFingerprintMaterial(material);
        EXPECT_TRUE(hasFingerprintField(material, "graph.portable_runtime_version",
                                        std::to_string(wire_version)));
        table.hostLayerState(first).decode_histogram[0] = 101;
        table.hostLayerState(first + 1).decode_histogram[1] = 107;
        ASSERT_TRUE(graph.restorePrefixCacheRuntimeState(archive, nullptr));
        EXPECT_EQ(table.hostLayerState(first).decode_histogram[0], 11u);
        EXPECT_EQ(table.hostLayerState(first + 1).decode_histogram[1], 17u);
        EXPECT_EQ(table.firstModelLayer(), first);
    }
}

/** Equal row counts and expert counts cannot substitute for model-stage identity. */
TEST(Test__Qwen35MoEGraph, PipelineStagePrefixRejectsSameSizedForeignStage)
{
    Qwen35MoEGraph source(makeMoEConfig(), nullptr);
    auto &source_table = Qwen35MoEPrefixRuntimeTestPeer::install(source, "stage", 32);
    source_table.hostLayerState(32).decode_histogram[0] = 11;
    std::vector<uint8_t> archive;
    ASSERT_TRUE(source.capturePrefixCacheRuntimeState(archive, nullptr));
    for (const int first : {0, 31, 33, 40})
    {
        Qwen35MoEGraph destination(makeMoEConfig(), nullptr);
        auto &table = Qwen35MoEPrefixRuntimeTestPeer::install(destination, "stage", first);
        table.hostLayerState(first).decode_histogram[0] = 101;
        EXPECT_FALSE(destination.restorePrefixCacheRuntimeState(archive, nullptr));
        EXPECT_EQ(table.hostLayerState(first).decode_histogram[0], 101u);
        EXPECT_EQ(table.hostLayerState(first).active_epoch, 0u);
    }
}

/** Malformed suffixes are rejected before any earlier valid table is applied. */
TEST(Test__Qwen35MoEGraph, PipelineStagePrefixAuthenticatesWholeArchiveBeforeRestore)
{
    Qwen35MoEGraph graph(makeMoEConfig(), nullptr);
    auto &first = Qwen35MoEPrefixRuntimeTestPeer::install(graph, "a", 32);
    auto &second = Qwen35MoEPrefixRuntimeTestPeer::install(graph, "b", 32);
    first.hostLayerState(32).decode_histogram[0] = 11;
    second.hostLayerState(32).decode_histogram[0] = 17;
    std::vector<uint8_t> archive;
    ASSERT_TRUE(graph.capturePrefixCacheRuntimeState(archive, nullptr));
    ASSERT_EQ(archive.size(), graph.prefixCacheRuntimeStateCapacity());
    first.hostLayerState(32).decode_histogram[0] = 101;
    second.hostLayerState(32).decode_histogram[0] = 107;
    // Two equal-sized table records follow the fixed magic/version/top-k/count
    // header. Locating the second record by the first captured key length keeps
    // the negative controls independent of unordered-map iteration order.
    constexpr size_t archive_header = 8 + 3 * sizeof(uint32_t);
    uint32_t key_bytes = 0;
    std::memcpy(&key_bytes, archive.data() + archive_header, sizeof(key_bytes));
    ASSERT_EQ(key_bytes, 1u);
    const size_t table_bytes = (archive.size() - archive_header) / 2;
    const size_t second_record = archive_header + table_bytes;
    const size_t second_layer = second_record + 3 * sizeof(uint32_t) + key_bytes;
    const auto unchanged = [&] {
        EXPECT_EQ(first.hostLayerState(32).decode_histogram[0], 101u);
        EXPECT_EQ(second.hostLayerState(32).decode_histogram[0], 107u);
        EXPECT_EQ(first.hostLayerState(32).active_epoch, 0u);
        EXPECT_EQ(second.hostLayerState(32).active_epoch, 0u);
    };
    for (const size_t bytes : {size_t{1}, size_t{8}, archive_header - 1,
                              second_record, second_record + 1, second_layer,
                              second_layer + 1, archive.size() - 1})
    {
        SCOPED_TRACE(bytes);
        EXPECT_FALSE(graph.restorePrefixCacheRuntimeState(
            std::span<const uint8_t>(archive.data(), bytes), nullptr));
        unchanged();
    }
    auto trailing = archive;
    trailing.push_back(0);
    EXPECT_FALSE(graph.restorePrefixCacheRuntimeState(trailing, nullptr));
    unchanged();
    auto foreign = archive;
    const int32_t foreign_layer = 40;
    std::memcpy(foreign.data() + second_layer, &foreign_layer, sizeof(foreign_layer));
    EXPECT_FALSE(graph.restorePrefixCacheRuntimeState(foreign, nullptr));
    unchanged();
    auto duplicate = archive;
    duplicate[second_record + sizeof(uint32_t)] = archive[archive_header + sizeof(uint32_t)];
    EXPECT_FALSE(graph.restorePrefixCacheRuntimeState(duplicate, nullptr));
    unchanged();
    auto obsolete = archive;
    const uint32_t old_version = 5;
    std::memcpy(obsolete.data() + 8, &old_version, sizeof(old_version));
    EXPECT_FALSE(graph.restorePrefixCacheRuntimeState(obsolete, nullptr));
    unchanged();
    ASSERT_TRUE(graph.restorePrefixCacheRuntimeState(archive, nullptr));
    EXPECT_EQ(first.hostLayerState(32).decode_histogram[0], 11u);
    EXPECT_EQ(second.hostLayerState(32).decode_histogram[0], 17u);
}

TEST(Test__Qwen35MoEGraph, PrefixFingerprintMaterialIncludesExpertOverlayTopology)
{
    GraphConfig config = makeMoEConfig();
    config.moe.routed_expert_plan = makeOverlayPlan("cold_cpu");
    config.moe.routed_expert_plan->routed_tiers[0]
        .resolved_live_experts_per_layer = {2};
    config.moe.expert_overlay_runtime_plan = resolveMoEExpertOverlayRuntimePlan(
        config.moe.routed_expert_plan,
        MoEExpertOverlayRuntimeResolverOptions{
            .current_world_rank = 0,
            .validate_mvp_root_reachability = false,
        });

    Qwen35MoEGraph graph_builder(config, nullptr);
    PrefixFingerprintMaterial material;
    graph_builder.appendPrefixCacheFingerprintMaterial(material);

    EXPECT_TRUE(hasFingerprintField(material, "expert_overlay.plan.enabled", "true"));
    EXPECT_TRUE(hasFingerprintField(material, "expert_overlay.plan.continuation_domain", "continuation"));
    EXPECT_TRUE(hasFingerprintField(material, "expert_overlay.plan.shared_expert_domain", "shared"));
    EXPECT_TRUE(hasFingerprintField(material, "expert_overlay.plan.routed_tier.0.domain", "cold_cpu"));
    EXPECT_TRUE(hasFingerprintField(
        material,
        "expert_overlay.plan.routed_tier.0.resolved_live_experts_per_layer.count",
        "1"));
    EXPECT_TRUE(hasFingerprintField(
        material,
        "expert_overlay.plan.routed_tier.0.resolved_live_experts_per_layer.0",
        "2"));
    EXPECT_TRUE(hasFingerprintField(material, "expert_overlay.plan.expert_domain.0.participant.1",
                                    GlobalDeviceAddress::cpu(1, "node0").toString()));
    EXPECT_TRUE(hasFingerprintField(material, "expert_overlay.runtime.enabled", "true"));
    EXPECT_TRUE(hasFingerprintField(material, "expert_overlay.runtime.domain.3.name", "cold_cpu"));
    EXPECT_TRUE(hasFingerprintField(material, "expert_overlay.runtime.domain.3.participant.1.world_rank", "1"));
    EXPECT_TRUE(hasFingerprintField(material, "expert_overlay.runtime.routed_tier.0.domain_name", "cold_cpu"));

    const uint64_t original_hash = hashPrefixFingerprintFields("moe", material.moe);

    GraphConfig changed_config = makeMoEConfig();
    changed_config.moe.routed_expert_plan = makeOverlayPlan("warm_rocm");
    changed_config.moe.expert_overlay_runtime_plan = resolveMoEExpertOverlayRuntimePlan(
        changed_config.moe.routed_expert_plan,
        MoEExpertOverlayRuntimeResolverOptions{
            .current_world_rank = 0,
            .validate_mvp_root_reachability = false,
        });

    Qwen35MoEGraph changed_graph_builder(changed_config, nullptr);
    PrefixFingerprintMaterial changed_material;
    changed_graph_builder.appendPrefixCacheFingerprintMaterial(changed_material);
    const uint64_t changed_hash = hashPrefixFingerprintFields("moe", changed_material.moe);

    EXPECT_NE(changed_hash, original_hash)
        << "Changing routed expert overlay domains must invalidate MoE prefix-cache payloads";

}

TEST(Test__Qwen35MoEGraph, PrefixFingerprintMaterialExcludesTransientRuntimeTables)
{
    GraphConfig config = makeMoEConfig();
    Qwen35MoEGraph graph_builder(config, nullptr);

    PrefixFingerprintMaterial material;
    graph_builder.appendPrefixCacheFingerprintMaterial(material);

    EXPECT_FALSE(hasFingerprintFieldWithPrefix(material, "graph.runtime_table"))
        << "MoE runtime tables are lazy graph-execution state and must not drift prefix keys";
    EXPECT_FALSE(hasFingerprintFieldWithPrefix(material, "runtime_table."))
        << "Prefix compatibility is represented by overlay/rebalance placement material instead";
    EXPECT_TRUE(hasFingerprintField(material, "graph.num_experts", "2"));
    EXPECT_TRUE(hasFingerprintField(material, "graph.top_k", "1"));
}

TEST(Test__Qwen35MoEGraph, ReusedRuntimeTableRegistersDecodeHistogramAfterLateControllerAttach)
{
    GraphConfig config = makeMoEConfig();
    config.n_layers = 1;
    config.total_n_layers = 1;
    config.moe.num_experts = 4;
    config.moe.top_k = 2;
    TestableQwen35MoEGraph graph_builder(config, nullptr);

    FakeRuntimeTable table;
    table.counts = {3, 0, 2, 1};

    graph_builder.registerRuntimeTableHistogramSyncForTesting("cuda:0", &table);

    DecodeExpertHistogramConfig hist_config;
    hist_config.num_layers = 1;
    hist_config.num_experts = 4;
    hist_config.top_k = 2;
    hist_config.window_size = 1;
    hist_config.sockets = {DeviceId(DeviceType::CPU, 0), DeviceId(DeviceType::CPU, 1)};
    hist_config.ownership = MoELayeredExpertOwnership::uniform(
        1, 2, {0, 1, 0, 1});
    DecodeExpertHistogram histogram(hist_config);
    graph_builder.setDecodeHistogramForTesting(&histogram);

    graph_builder.registerRuntimeTableHistogramSyncForTesting("cuda:0", &table);
    graph_builder.registerRuntimeTableHistogramSyncForTesting("cuda:0", &table);

    int fake_stream = 0;
    table.recordDecodeHistogramProducerStream(&fake_stream);
    histogram.recordTokenBoundary(0);
    ASSERT_TRUE(histogram.windowFull());
    ASSERT_TRUE(histogram.syncRuntimeHistograms());

    EXPECT_EQ(table.sync_calls, 1);
    EXPECT_EQ(histogram.activationCount(0, 0), 3u);
    EXPECT_EQ(histogram.activationCount(0, 2), 2u);
    EXPECT_EQ(histogram.activationCount(0, 3), 1u);
}

TEST(Test__Qwen35MoEGraph, PrefillRuntimeTableDoesNotRegisterDecodeHistogramSync)
{
    GraphConfig config = makeMoEConfig();
    config.n_layers = 1;
    config.total_n_layers = 1;
    config.moe.num_experts = 4;
    config.moe.top_k = 2;
    TestableQwen35MoEGraph graph_builder(config, nullptr);

    DecodeExpertHistogramConfig hist_config;
    hist_config.num_layers = 1;
    hist_config.num_experts = 4;
    hist_config.top_k = 2;
    hist_config.window_size = 1;
    hist_config.sockets = {DeviceId(DeviceType::CPU, 0), DeviceId(DeviceType::CPU, 1)};
    hist_config.ownership = MoELayeredExpertOwnership::uniform(
        1, 2, {0, 1, 0, 1});
    DecodeExpertHistogram histogram(hist_config);
    graph_builder.setDecodeHistogramForTesting(&histogram);

    FakeRuntimeTable prefill_only_table;
    prefill_only_table.counts = {7, 0, 0, 0};
    graph_builder.registerRuntimeTableHistogramSyncForTesting(
        "cuda:0#prefill",
        &prefill_only_table,
        MoERuntimeHistogramProducerRole::NotProducer);

    histogram.recordTokenBoundary(0);
    ASSERT_TRUE(histogram.windowFull());
    EXPECT_TRUE(histogram.syncRuntimeHistograms())
        << "Prefill-only runtime tables must not become decode histogram sync sources";
    EXPECT_EQ(prefill_only_table.sync_calls, 0);
    EXPECT_EQ(histogram.activationCount(0, 0), 0u);

    FakeRuntimeTable decode_table_without_stream;
    graph_builder.registerRuntimeTableHistogramSyncForTesting(
        "cuda:0#decode",
        &decode_table_without_stream,
        MoERuntimeHistogramProducerRole::ProductionDecode);
    EXPECT_THROW(
        (void)histogram.syncRuntimeHistograms(),
        std::runtime_error)
        << "Decode runtime-table sync should fail fast when no producer stream was recorded";
}

TEST(Test__Qwen35MoEGraph,
     ObserveMappedOverlayRegistersRootRuntimeHistogramSyncOnly)
{
    auto make_mapped_plan = [](bool same_node) {
        auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
        plan->enabled = true;
        plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan->continuation_domain = "gpu_hot";
        plan->shared_expert_domain = "gpu_hot";
        plan->residency_policy = RoutedExpertResidencyPolicy::RoutedTierRebalanced;
        plan->owner_order = RoutedExpertOwnerOrder::Ordinal;
        plan->authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
        plan->continuation_domain_spec.logical_root_participant = 0;

        RoutedExpertDomain hot;
        hot.name = "gpu_hot";
        hot.scope = ExecutionDomainScope::RANK_LOCAL;
        hot.owner_rank = 0;
        hot.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        hot.participants = {
            GlobalDeviceAddress{.hostname = "n0", .numa_node = 0, .device_type = DeviceType::CUDA, .device_ordinal = 0},
            GlobalDeviceAddress{.hostname = "n0", .numa_node = 0, .device_type = DeviceType::CUDA, .device_ordinal = 1},
        };
        RoutedExpertDomain cold;
        cold.name = "cpu_cold";
        cold.scope = ExecutionDomainScope::SINGLE;
        cold.owner_rank = 1;
        cold.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        cold.participants = {
            GlobalDeviceAddress{.hostname = same_node ? "n0" : "n1", .numa_node = 1, .device_type = DeviceType::CPU, .device_ordinal = 0},
        };
        plan->domains = {hot, cold};
        plan->routed_tiers = {
            RoutedExpertTier{.name = "tier_0", .domain = "gpu_hot", .priority = 0, .resolved_live_experts_per_layer = {2}},
            RoutedExpertTier{.name = "tier_1", .domain = "cpu_cold", .priority = 1, .fallback = true, .resolved_live_experts_per_layer = {2}},
        };
        plan->placements = {
            RoutedExpertLayerPlacement{.layer = 0, .routed_expert_tier = {0, 0, 1, 1}},
        };
        return plan;
    };

    auto run_case = [&](MoERebalanceRuntimeMode mode,
                        bool same_node,
                        int device_ordinal,
                        int tp_device_idx) -> uint64_t {
        const auto plan = make_mapped_plan(same_node);
        const auto owner_map = std::make_shared<MoEExpertOwnerMap>(MoEExpertOwnerMap::build(*plan));
        DecodeExpertHistogramConfig hist_config;
        hist_config.num_layers = 1;
        hist_config.num_experts = 4;
        hist_config.top_k = 2;
        hist_config.window_size = 16;
        hist_config.placement_ownership = owner_map;
        DecodeExpertHistogram histogram(hist_config);

        auto authority = std::make_shared<MoEOverlayResidencyAuthority>(
            MoEOverlayResidencyAuthority::Config{
                .initial_plan = *plan,
                .model_metadata = MoERoutedExpertModelMetadata{
                    .num_layers = 1,
                    .num_experts = 4,
                    .d_model = 4,
                    .routed_intermediate_size = 4,
                    .shared_intermediate_size = 4,
                    .has_shared_expert = true,
                    .routed_quant_type = "F32",
                    .shared_quant_type = "F32",
                },
                .maintenance_mode = mode,
                .histogram = &histogram,
                .perf_device = "CUDA/CPU",
            });
        auto mpi = std::make_shared<MockMPIContext>(/*rank=*/0, /*world_size=*/2);
        mpi->set_topology(MockMPITopology::createSimple(
            /*rank=*/0, /*world_size=*/2, /*ranks_per_node=*/same_node ? 2 : 1));

        GraphConfig config = makeMoEConfig();
        config.n_layers = 1;
        config.total_n_layers = 1;
        config.moe.num_experts = 4;
        config.moe.top_k = 2;
        config.tp_device_idx = tp_device_idx;
        config.moe.rebalance_config.mode = mode;
        config.moe.routed_expert_plan = plan;
        config.moe.overlay_mpi_ctx = mpi;
        config.moe.expert_overlay_residency_authority = authority;

        TestableQwen35MoEGraph graph_builder(config, nullptr);
        graph_builder.setDecodeHistogramForTesting(&histogram);

        DeviceMoERuntimeTable table(
            DeviceId::cuda(device_ordinal), /*num_layers=*/1, /*num_experts=*/4,
            /*top_k=*/2, /*mirror_to_device=*/false);
        auto *layer_state = table.deviceLayerState(0);
        layer_state->decode_histogram[0] = 5;
        layer_state->decode_histogram[2] = 3;
        layer_state->decode_histogram[3] = 2;
        int fake_stream = 0;
        table.recordDecodeHistogramProducerStream(&fake_stream);

        graph_builder.registerRuntimeTableHistogramSyncForTesting(
            "cuda:" + std::to_string(device_ordinal), &table);
        EXPECT_TRUE(histogram.syncRuntimeHistograms());
        return histogram.activationCount(0, 0) + histogram.activationCount(0, 1) +
               histogram.activationCount(0, 2) + histogram.activationCount(0, 3);
    };

    // Mapped Observe on continuation logical root drains exact counts once.
    EXPECT_EQ(run_case(MoERebalanceRuntimeMode::Observe, /*same_node=*/true, 0, 0), 10u);
    // TP sibling on the same mapped topology must NOT double-register.
    EXPECT_EQ(run_case(MoERebalanceRuntimeMode::Observe, /*same_node=*/true, 1, 1), 0u);
    // Dynamic mode must never attach a host runtime-table drain.
    EXPECT_EQ(run_case(MoERebalanceRuntimeMode::Dynamic, /*same_node=*/true, 0, 0), 0u);
    // Cross-node host-boundary overlay already publishes via MoEExpertDispatchStage.
    EXPECT_EQ(run_case(MoERebalanceRuntimeMode::Observe, /*same_node=*/false, 0, 0), 0u);
}

TEST(Test__Qwen35MoEGraph, RuntimeHistogramProducerPolicyIsSemanticNotPhysicalM)
{
    EXPECT_EQ(
        selectMoERuntimeHistogramProducerRole(
            MoERuntimeHistogramWorkload::SerialDecode,
            /*host_maintenance_collects=*/true),
        MoERuntimeHistogramProducerRole::ProductionDecode);
    EXPECT_EQ(
        selectMoERuntimeHistogramProducerRole(
            MoERuntimeHistogramWorkload::GroupedMainVerifier,
            /*host_maintenance_collects=*/true),
        MoERuntimeHistogramProducerRole::ProductionDecode)
        << "Accepted grouped-verifier rows are decode demand even when M > 1";
    EXPECT_EQ(
        selectMoERuntimeHistogramProducerRole(
            MoERuntimeHistogramWorkload::NonDecode,
            /*host_maintenance_collects=*/true),
        MoERuntimeHistogramProducerRole::NotProducer)
        << "Ordinary prefill and MTP sidecars must not feed decode demand";
    EXPECT_EQ(
        selectMoERuntimeHistogramProducerRole(
            MoERuntimeHistogramWorkload::GroupedMainVerifier,
            /*host_maintenance_collects=*/false),
        MoERuntimeHistogramProducerRole::NotProducer)
        << "Device-resident maintenance must not acquire a host drain";

    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t decode_branch = source.find("if (total_tokens == 1 &&");
    ASSERT_NE(decode_branch, std::string::npos);
    const size_t prefill_branch = source.find("else if (total_tokens > 1", decode_branch);
    ASSERT_NE(prefill_branch, std::string::npos);

    const size_t decode_call = source.find("moeRuntimeTableForDevice(", decode_branch);
    ASSERT_NE(decode_call, std::string::npos);
    ASSERT_LT(decode_call, prefill_branch);
    const size_t decode_call_end = source.find(");", decode_call);
    ASSERT_NE(decode_call_end, std::string::npos);
    const std::string decode_call_text =
        source.substr(decode_call, decode_call_end - decode_call);
    EXPECT_NE(decode_call_text.find("runtime_histogram_producer_role"), std::string::npos)
        << "Serial decode must consume the typed histogram producer policy";
    EXPECT_NE(source.find("device_side_graph_rebalance_candidate"), std::string::npos)
        << "Device-side graph rebalance must not register host histogram sync callbacks";
    EXPECT_NE(source.find("!device_side_graph_rebalance_candidate"), std::string::npos);
    EXPECT_EQ(source.find("env.moe_rebalance.device_rebalance_graph_controller"),
              std::string::npos)
        << "Homogeneous graph-stable GPU rebalance is topology-selected and cannot be redirected to host maintenance.";
    const size_t prefill_call = source.find("moeRuntimeTableForDevice(", prefill_branch);
    ASSERT_NE(prefill_call, std::string::npos);
    const size_t prefill_call_end = source.find(");", prefill_call);
    ASSERT_NE(prefill_call_end, std::string::npos);
    const std::string prefill_call_text =
        source.substr(prefill_call, prefill_call_end - prefill_call);
    EXPECT_NE(prefill_call_text.find("runtime_histogram_producer_role"), std::string::npos)
        << "M > 1 must use semantic workload policy so grouped verification registers while ordinary prefill does not";
}

/**
 * @brief Static graph lowering removes device histogram work at its source.
 *
 * The runtime table is also the durable placement authority in Static mode,
 * so table presence cannot be used as a proxy for evidence collection. This
 * test proves the configured maintenance mode is the single source of truth:
 * Off omits counters, while Observe and Dynamic retain them.
 */
TEST(Test__Qwen35MoEGraph, RuntimeHistogramCollectionFollowsMaintenanceMode)
{
    for (const auto &[mode, expected_collection] :
         std::array<std::pair<MoERebalanceRuntimeMode, bool>, 3>{
             std::pair{MoERebalanceRuntimeMode::Off, false},
             std::pair{MoERebalanceRuntimeMode::Observe, true},
             std::pair{MoERebalanceRuntimeMode::Dynamic, true}})
    {
        GraphConfig config = makeMoEConfig();
        config.n_layers = 1;
        config.total_n_layers = 1;
        config.moe.rebalance_config.mode = mode;

        TensorArena arena;
        auto layer = makeMoELayerWeights(arena);
        auto buffers = makeActivationBuffers(
            arena,
            /*tokens=*/1,
            config.d_model,
            config.moe.num_experts,
            config.moe.top_k);
        std::shared_ptr<PreparedWeightStore> prepared_admission;
        Qwen35MoEGraph builder(config, nullptr);
        prepared_admission=admitStandaloneCPUFFN(config,layer,builder);
        ComputeGraph graph = builder.buildFFNGraph(
            layer,
            buffers,
            /*layer_idx=*/0,
            /*seq_len=*/1,
            /*batch_size=*/1,
            DeviceId::cpu(),
            /*device_state_publication_stream=*/nullptr);

        const auto *node = graph.getNode("layer0_moe_routing");
        ASSERT_NE(node, nullptr);
        const auto *routing =
            dynamic_cast<const MoERoutingStage *>(node->stage.get());
        ASSERT_NE(routing, nullptr);
        EXPECT_EQ(
            routing->collectsDeviceRuntimeHistogramForTesting(),
            expected_collection)
            << "mode=" << moeRebalanceRuntimeModeToString(mode);
    }
}

TEST(Test__Qwen35MoEGraph, CurrentBatchLLEPPrefillCannotAliasDurableDecodeRuntime)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t identity_begin = source.find(
        "const MoERuntimeTableIdentity runtime_table_identity");
    ASSERT_NE(identity_begin, std::string::npos)
        << "MoE graph construction must select runtime ownership through a typed identity";
    const size_t decode_branch = source.find(
        "if (total_tokens == 1 &&", identity_begin);
    ASSERT_NE(decode_branch, std::string::npos);
    const std::string identity_policy =
        source.substr(identity_begin, decode_branch - identity_begin);
    EXPECT_NE(
        identity_policy.find("current_batch_llep_transfer_candidate"),
        std::string::npos);
    EXPECT_NE(
        identity_policy.find("MoERuntimeTableRole::CurrentBatchLLEPPrefill"),
        std::string::npos)
        << "Request-transient LLEP placement requires a prefill-only runtime table";
    EXPECT_NE(
        identity_policy.find("MoERuntimeTableRole::MainDecodeDurablePlacement"),
        std::string::npos)
        << "Static decode and Dynamic maintenance require the durable runtime table";

    const size_t key_function = source.find(
        "std::string MoERoutedFFNService::moeRuntimeTableKey(");
    ASSERT_NE(key_function, std::string::npos);
    const size_t table_function = source.find(
        "IMoERuntimeTable *MoERoutedFFNService::moeRuntimeTableForDevice(",
        key_function);
    ASSERT_NE(table_function, std::string::npos);
    const std::string key_policy =
        source.substr(key_function, table_function - key_function);
    EXPECT_NE(
        key_policy.find("#current_batch_llep_prefill"),
        std::string::npos);
    EXPECT_EQ(source.find("runtime_table_suffix"), std::string::npos)
        << "An untyped empty suffix can alias prefill and decode placement banks";
}

/**
 * @brief Keep request reset and prefix restore subordinate to the epoch authority.
 *
 * Durable placement and its transfer-slot payloads survive request boundaries.
 * The CurrentBatchLLEP child retains that exact ticket but owns a private
 * request-local override bank, so reset restores the child template while
 * leaving canonical main/MTP banks untouched. Prefix blobs likewise cannot
 * snapshot or restore placement behind the shared device selector.
 */
TEST(Test__Qwen35MoEGraph,
     DurableOverlayPlacementSurvivesResetAndIsExcludedFromPrefixPayloads)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t reset_begin =
        source.find("void MoERoutedFFNService::resetState(void *execution_stream)");
    const size_t prefix_reset_begin = source.find(
        "void MoERoutedFFNService::resetPrefixCacheRuntimeStateWithoutSnapshot(",
        reset_begin);
    const size_t prefix_capture_begin = source.find(
        "bool MoERoutedFFNService::capturePrefixCacheRuntimeState(",
        prefix_reset_begin);
    const size_t prefix_restore_begin = source.find(
        "MoERoutedFFNService::restorePrefixCacheRuntimeState(",
        prefix_capture_begin);
    ASSERT_NE(reset_begin, std::string::npos);
    ASSERT_NE(prefix_reset_begin, std::string::npos);
    ASSERT_NE(prefix_capture_begin, std::string::npos);
    ASSERT_NE(prefix_restore_begin, std::string::npos);

    const std::string request_reset =
        source.substr(reset_begin, prefix_reset_begin - reset_begin);
    EXPECT_NE(
        request_reset.find("!table->usesOverlayEpochTicket() ||"),
        std::string::npos)
        << "Request reset must preserve durable ticketed placement";
    EXPECT_NE(
        request_reset.find("table->overlayPlacementSource() != nullptr"),
        std::string::npos)
        << "Request reset must restore the ticketed LLEP child's private bank";
    EXPECT_EQ(
        request_reset.find("directory->resetRequestPublications"),
        std::string::npos)
        << "A shared transfer directory can still back a durable published bank";

    const std::string prefix_reset =
        source.substr(prefix_reset_begin, prefix_capture_begin - prefix_reset_begin);
    EXPECT_NE(
        prefix_reset.find("!table->usesOverlayEpochTicket() ||"),
        std::string::npos);
    EXPECT_NE(
        prefix_reset.find("table->overlayPlacementSource() != nullptr"),
        std::string::npos);
    EXPECT_EQ(
        prefix_reset.find("directory->resetRequestPublications"),
        std::string::npos);

    const std::string prefix_capture =
        source.substr(prefix_capture_begin, prefix_restore_begin - prefix_capture_begin);
    EXPECT_NE(
        prefix_capture.find("if (table->usesOverlayEpochTicket())"),
        std::string::npos)
        << "Main and MTP placement share one live RCU authority, not prefix payloads";

}

TEST(Test__Qwen35MoEGraph, PhaseSplitMTPSidecarDisablesGroupedSharedExpertDecodeShortcut)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t shared_params =
        source.find("SharedExpertFFNStage::Params shared_params;");
    ASSERT_NE(shared_params, std::string::npos)
        << "The shared-expert stage construction block must remain visible to this wiring guard.";
    const size_t shared_node =
        source.find("graph.addNode(prefix + \"shared_expert_ffn\"", shared_params);
    ASSERT_NE(shared_node, std::string::npos);
    const std::string shared_body = source.substr(shared_params, shared_node - shared_params);

    EXPECT_NE(shared_body.find("Phase-split MTP sidecars execute against the replicated dense-decode"),
              std::string::npos)
        << "The graph builder should explain why MTP sidecars do not use normal grouped shared-expert decode.";
    const size_t policy =
        shared_body.find("shared_params.disable_grouped_decode_shortcut");
    ASSERT_NE(policy, std::string::npos)
        << "Phase-split MTP verifier rows must request the SharedExpertFFNStage serial-decode oracle.";
    const size_t policy_end = shared_body.find(";", policy);
    ASSERT_NE(policy_end, std::string::npos);
    const std::string policy_assignment = shared_body.substr(policy, policy_end - policy);
    EXPECT_NE(policy_assignment.find("mtp_sidecar_context"), std::string::npos)
        << "Only MTP sidecar graphs should bypass the normal one-token decode shortcut.";
    EXPECT_NE(policy_assignment.find("core_.config().dense_tp_decode_replicated"), std::string::npos)
        << "The bypass is required when MTP reads from the replicated dense decode weight set.";
}

TEST(Test__Qwen35MoEGraph, MTPSidecarUsesReplicatedDecodeBindingsForSharedExpertRefs)
{
    std::string qwen35_graph_path = LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;
    const std::string moe_suffix = "models/qwen35moe/Qwen35MoEGraph.cpp";
    const size_t moe_suffix_pos = qwen35_graph_path.find(moe_suffix);
    ASSERT_NE(moe_suffix_pos, std::string::npos);
    qwen35_graph_path.replace(
        moe_suffix_pos,
        moe_suffix.size(),
        "models/qwen35/Qwen35Graph.cpp");

    std::ifstream qwen35_graph(qwen35_graph_path);
    ASSERT_TRUE(qwen35_graph.is_open()) << "Unable to open " << qwen35_graph_path;
    const std::string qwen35_source(
        (std::istreambuf_iterator<char>(qwen35_graph)),
        std::istreambuf_iterator<char>());

    const size_t mtp_builder =
        qwen35_source.find("ComputeGraph Qwen35Graph::buildMTPGraph(");
    ASSERT_NE(mtp_builder, std::string::npos);
    const size_t mtp_missing_checks =
        qwen35_source.find("const bool kv_cache_only = input.kv_cache_only;", mtp_builder);
    ASSERT_NE(mtp_missing_checks, std::string::npos);
    const std::string mtp_preamble =
        qwen35_source.substr(mtp_builder, mtp_missing_checks - mtp_builder);
    EXPECT_NE(
        mtp_preamble.find(
            "config_.mtpUsesReplicatedDenseSidecarBinding()"),
        std::string::npos)
        << "MTP sidecar graph construction must select its typed replicated-predictor binding view explicitly.";

    std::string qwen_base_path = LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;
    const size_t base_suffix_pos = qwen_base_path.find(moe_suffix);
    ASSERT_NE(base_suffix_pos, std::string::npos);
    qwen_base_path.replace(
        base_suffix_pos,
        moe_suffix.size(),
        "models/qwen/QwenGraphBase.cpp");

    const std::string qwen_base_source =
        llaminar2::test_support::readSourceFileOrFamily(qwen_base_path);
    ASSERT_FALSE(qwen_base_source.empty()) << "Unable to open " << qwen_base_path;
    const size_t merge_fn =
        qwen_base_source.find("LayerWeightBindings mergeDenseDecodeBindings(");
    ASSERT_NE(merge_fn, std::string::npos);
    const size_t merge_end = qwen_base_source.find("return base;", merge_fn);
    ASSERT_NE(merge_end, std::string::npos);
    const std::string merge_body =
        qwen_base_source.substr(merge_fn, merge_end - merge_fn);
    EXPECT_NE(merge_body.find("base.moe_gate_exps = pick("), std::string::npos);
    EXPECT_NE(merge_body.find("base.moe_up_exps = pick("), std::string::npos);
    EXPECT_NE(merge_body.find("base.moe_down_exps = pick("), std::string::npos);
    EXPECT_NE(merge_body.find("base.shared_expert_gate = pick("), std::string::npos);
    EXPECT_NE(merge_body.find("base.shared_expert_up = pick("), std::string::npos);
    EXPECT_NE(merge_body.find("base.shared_expert_down = pick("), std::string::npos);
    EXPECT_NE(merge_body.find("base.shared_expert_gate_inp = pick("), std::string::npos);
}

TEST(Test__Qwen35MoEGraph, DeviceSideRebalanceApplyPiggybacksOnRouting)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;
    std::string routing_stage_path = LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;
    const std::string graph_suffix = "models/qwen35moe/Qwen35MoEGraph.cpp";
    const size_t graph_suffix_pos = routing_stage_path.find(graph_suffix);
    ASSERT_NE(graph_suffix_pos, std::string::npos);
    routing_stage_path.replace(
        graph_suffix_pos,
        graph_suffix.size(),
        "execution/compute_stages/stages/MoERoutingStage.cpp");
    std::ifstream routing_in(routing_stage_path);
    ASSERT_TRUE(routing_in.is_open()) << "Unable to open " << routing_stage_path;
    const std::string routing_source(
        (std::istreambuf_iterator<char>(routing_in)),
        std::istreambuf_iterator<char>());

    EXPECT_NE(source.find("graph.addDependency(plan_node, prefix + \"ffn_norm\")"),
              std::string::npos)
        << "The graph-captured rebalance producer must run after ffn_norm and before layer-local apply.";
    EXPECT_EQ(source.find("graph.addDependency(prefix + \"ffn_norm\", plan_node)"),
              std::string::npos)
        << "Reversing this edge makes ffn_norm depend on the rebalance producer and breaks captured dataflow.";
    EXPECT_NE(source.find("route_params.device_rebalance_route_apply = true"),
              std::string::npos)
        << "Maintenance-graph mode should apply ready waves inside the route kernel, not through a standalone apply stage.";
    EXPECT_NE(routing_source.find("decodeRouteSelectWithReadyRebalanceApply"),
              std::string::npos)
        << "The routing stage must call the fused route/apply kernel entrypoint.";
    EXPECT_NE(source.find("MoE routing ready-wave apply piggyback"),
              std::string::npos)
        << "The graph builder should create the rebalance binding before the first routing node.";
    EXPECT_NE(source.find("graph.addDependency(graph_rebalance_apply_node, prefix + \"ffn_norm\")"),
              std::string::npos)
        << "The opt-in standalone apply fallback should still run after ffn_norm.";
    EXPECT_EQ(source.find("graph.addDependency(graph_rebalance_apply_node, prefix + \"moe_routing\")"),
              std::string::npos)
        << "Apply-after-routing makes hot-cache dispatch invisible until a later token.";

    auto readSource = [](const std::string &path)
    {
        std::ifstream source_in(path);
        EXPECT_TRUE(source_in.is_open()) << "Unable to open " << path;
        return std::string(
            (std::istreambuf_iterator<char>(source_in)),
            std::istreambuf_iterator<char>());
    };
    auto expectNoImmediateRouteApplyBarrier =
        [](const std::string &kernel_source, const std::string &path)
    {
        const std::string marker = "try_apply_ready_rebalance_wave_for_layer_thread0(";
        size_t pos = 0;
        while ((pos = kernel_source.find(marker, pos)) != std::string::npos)
        {
            const bool call_site =
                pos > 0 &&
                (kernel_source[pos - 1] == ' ' || kernel_source[pos - 1] == '\t');
            const size_t close = kernel_source.find(");", pos);
            ASSERT_NE(close, std::string::npos) << "Malformed route-apply call in " << path;
            const size_t next = kernel_source.find_first_not_of(" \t\r\n", close + 2);
            ASSERT_NE(next, std::string::npos) << "Unexpected EOF after route-apply call in " << path;
            if (call_site)
            {
                EXPECT_NE(kernel_source.compare(next, std::string("__syncthreads();").size(), "__syncthreads();"), 0)
                    << "Ready-wave route piggyback must not pay an unconditional no-op block barrier in "
                    << path;
            }
            pos = close + 2;
        }
    };
    std::string cuda_kernel_path = LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;
    cuda_kernel_path.replace(
        graph_suffix_pos,
        graph_suffix.size(),
        "kernels/cuda/moe/CUDAMoEKernels.cu");
    std::string rocm_kernel_path = LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;
    rocm_kernel_path.replace(
        graph_suffix_pos,
        graph_suffix.size(),
        "kernels/rocm/moe/ROCmMoEKernels.hip");
    expectNoImmediateRouteApplyBarrier(readSource(cuda_kernel_path), cuda_kernel_path);
    expectNoImmediateRouteApplyBarrier(readSource(rocm_kernel_path), rocm_kernel_path);
}

TEST(Test__Qwen35MoEGraph, DeviceSideRebalanceRejectsFixedPayloadArenas)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t selector = source.find("selectGraphRebalanceTransferMode");
    ASSERT_NE(selector, std::string::npos);
    const size_t payload_gate =
        source.find("device_rebalance_payload_sideband", selector);
    ASSERT_NE(payload_gate, std::string::npos)
        << "Bulk payload sideband requests must be rejected explicitly.";
    const size_t legacy_gate =
        source.find("allow_legacy_collective_rebalance_transfer", payload_gate);
    ASSERT_NE(legacy_gate, std::string::npos)
        << "Legacy fixed payload allgather requests must be rejected explicitly.";
    EXPECT_NE(source.find("fixed-size collective payload arenas move empty expert slots",
                          payload_gate),
              std::string::npos)
        << "Measured fixed-arena transfer moved mostly empty slots; selector must fail closed.";
    EXPECT_NE(source.find("Use CompactTransferSlots async maintenance for non-empty transfer-slot arrivals",
                          payload_gate),
              std::string::npos)
        << "The production path should use compact non-empty transfer slots.";
    EXPECT_NE(source.find("deviceMoERebalanceModeMovesFixedPayloadCapacity"),
              std::string::npos)
        << "Graph code should use the shared fixed-capacity transfer classifier instead of duplicating enum semantics.";
    const size_t selector_end =
        source.find("int gpuOrdinalForGraphDevice", selector);
    ASSERT_NE(selector_end, std::string::npos);
    const std::string selector_body =
        source.substr(selector, selector_end - selector);
    EXPECT_EQ(selector_body.find("DeviceMoERebalanceTransferMode::CollectiveSidebandPayload"),
              std::string::npos)
        << "The graph transfer selector must not choose fixed-size payload arenas.";
    EXPECT_EQ(selector_body.find("DeviceMoERebalanceTransferMode::LegacyCollectiveAllGather"),
              std::string::npos)
        << "The graph transfer selector must not choose legacy fixed-size payload allgather.";
    EXPECT_NE(selector_body.find("DeviceMoERebalanceTransferMode::CompactTransferSlots"),
              std::string::npos)
        << "The graph transfer selector should choose compact transfer slots for same-backend maintenance.";
}

TEST(Test__Qwen35MoEGraph, DeviceSideRebalanceMaintenanceSkipsDecodeHistogramSideband)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t producer_mode =
        source.find("const bool producer_runs_in_maintenance_graph");
    ASSERT_NE(producer_mode, std::string::npos);
    const size_t sideband_gate =
        source.find("const bool producer_can_use_collective_sideband", producer_mode);
    ASSERT_NE(sideband_gate, std::string::npos);
    const size_t sideband_backend =
        source.find("supportsCollectiveSidebandOnStreamGraphCapture", sideband_gate);
    ASSERT_NE(sideband_backend, std::string::npos);
    const std::string gate_body =
        source.substr(sideband_gate, sideband_backend - sideband_gate);

    EXPECT_NE(gate_body.find("!producer_runs_in_maintenance_graph"),
              std::string::npos)
        << "Async maintenance must not also attach histogram sidebands to decode collectives.";
    EXPECT_NE(gate_body.find("DeviceMoERebalanceTransferMode::CollectiveSidebandPayload"),
              std::string::npos)
        << "Decode-side histogram sidebands may exist only behind the now-refused fixed-payload mode.";
}

TEST(Test__Qwen35MoEGraph, GroupedMainVerifierCreatesDecodeMaintenanceBinding)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    EXPECT_NE(source.find("const bool grouped_main_verifier_layer"),
              std::string::npos)
        << "Grouped MTP main-model rows must be recognized as decode maintenance producers.";
    EXPECT_NE(
        source.find(
            "device_rebalance_decode_layer =\n            local_decode_layer || grouped_main_verifier_layer"),
        std::string::npos)
        << "Device maintenance binding must not require an M=1 graph when grouped MTP owns the main forward path.";
    EXPECT_NE(source.find("first_device_rebalance_decode_layer"),
              std::string::npos);
    EXPECT_NE(source.find("last_device_rebalance_decode_layer"),
              std::string::npos);
    EXPECT_EQ(source.find("local_decode_layer &&\n                (first_local_decode_layer"),
              std::string::npos)
        << "Route-boundary binding/apply must not retain the obsolete M=1-only gate.";
}

/**
 * @brief Lock in the standard single-GPU grouped-verifier runtime-table path.
 *
 * The standard routed branch used to initialize its full-local runtime bank for
 * M=1 decode only.  M>1 grouped verifier stages nevertheless requested deferred
 * accepted-route publication, so execution reached the publication boundary
 * without either runtime grouping or a route ledger.  This source-level graph
 * policy regression is device-free while ensuring both CUDA and ROCm retain the
 * same explicit verifier-owned binding.
 */
TEST(Test__Qwen35MoEGraph, GroupedMainVerifierBindsStandardGpuRuntimeGrouping)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    EXPECT_NE(
        source.find(
            "serial_decode_runtime_table_requested ||\n"
            "                     grouped_main_verifier_layer"),
        std::string::npos)
        << "M>1 main verifiers must initialize the standard GPU runtime bank";
    EXPECT_NE(
        source.find(
            "if (grouped_main_verifier_layer)\n"
            "                        expert_params.use_runtime_row_grouping = true;"),
        std::string::npos)
        << "The verifier route ledger and runtime grouper must share one table";
    EXPECT_NE(
        source.find(
            "local_decode_layer ||\n"
            "             grouped_main_verifier_layer ||"),
        std::string::npos)
        << "Apportioned LocalTP verifier rows need the same device runtime binding";
}

/**
 * @brief Keep mapped sparse route publication independent of residency mode.
 *
 * Static and Dynamic choose placement differently, but both reducers consume
 * the same final domain-local route ledger.  The original regression bound
 * that pointer for Static ordinary prefill while guarding its only producer
 * behind `device_resident_authority`.  This device-free architecture test
 * keeps the four captured workloads explicit and prevents policy mode from
 * re-entering the publication lifecycle.
 */
TEST(Test__Qwen35MoEGraph, CapturedOverlayRouteLedgerHasOneTypedProducerLifecycle)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t lifecycle = source.find(
        "enum class CapturedOverlayRouteLedgerWorkload");
    ASSERT_NE(lifecycle, std::string::npos);
    const size_t mutable_descriptors = source.find(
        "const bool dynamic_distributed_overlay_uses_mutable_descriptors",
        lifecycle);
    ASSERT_NE(mutable_descriptors, std::string::npos);
    const std::string lifecycle_body =
        source.substr(lifecycle, mutable_descriptors - lifecycle);

    EXPECT_NE(
        lifecycle_body.find("SerialDecode"), std::string::npos);
    EXPECT_NE(
        lifecycle_body.find("GroupedVerifier"), std::string::npos);
    EXPECT_NE(
        lifecycle_body.find("OrdinaryPrefill"), std::string::npos);
    EXPECT_EQ(
        lifecycle_body.find("device_resident_authority"),
        std::string::npos)
        << "Static and Dynamic must share route-ledger publication";
    EXPECT_NE(
        source.find(
            "captured_overlay_route_ledger_uses_grouped_publication"),
        std::string::npos)
        << "Ordinary prefill and grouped verification need one explicit "
           "runtime-grouping producer gate";
    EXPECT_EQ(
        source.find(
            "captured_distributed_overlay_dynamic_prefill_runtime_table"),
        std::string::npos)
        << "The retired Dynamic-only route publication gate must not return";
}

/**
 * @brief Distributed route evidence belongs to the GPU authority, not transport.
 *
 * Mapped and portable multi-rank continuations both consume the same device
 * runtime table. Keep the binding under the typed dispatch-authority gate so
 * changing transport cannot erase that certificate. Rank-local heterogeneous
 * execution must reach the same finalized route-evidence boundary; dispatch
 * itself is never an evidence authority.
 */
TEST(Test__Qwen35MoEGraph,
     DistributedOverlayAuthorityPinsRouteEvidenceForEveryTransport)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t transport_selection = source.find(
        "use_mapped_activation_parent =");
    ASSERT_NE(transport_selection, std::string::npos);
    const size_t authority_binding = source.find(
        "if (sparse_graph_contract.ownsDispatchAuthority())",
        transport_selection);
    ASSERT_NE(authority_binding, std::string::npos);
    const size_t follower_branch = source.find(
        "else if (!mapped_cuda_retained_m1 && !mapped_post && mapped_activation_topology &&",
        authority_binding);
    ASSERT_NE(follower_branch, std::string::npos);
    const std::string authority_body = source.substr(
        authority_binding,
        follower_branch - authority_binding);

    EXPECT_NE(
        authority_body.find("overlayRoutePlacementBinding"),
        std::string::npos);
    EXPECT_NE(
        authority_body.find("runtime_layer.route_participant_ids"),
        std::string::npos);
    EXPECT_NE(
        authority_body.find("bindMoERuntimeRouteWeights"),
        std::string::npos)
        << "Route evidence must use the typed workload projection instead of "
           "assuming grouped-route storage for serial decode";
    EXPECT_NE(
        authority_body.find(
            "captured_overlay_route_weight_projection"),
        std::string::npos)
        << "The captured workload must select the exact device weight producer";
    EXPECT_EQ(
        authority_body.find("if (use_mapped_activation_parent)"),
        std::string::npos)
        << "Pinned route evidence must not disappear on local-ticket or "
           "portable transports";
}

TEST(Test__Qwen35MoEGraph, DeviceSideRebalanceMaintenanceSelectsDecodeBindingByRole)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t finder =
        source.find("MoERoutedFFNService::findDeviceMoERebalanceMaintenanceBinding");
    ASSERT_NE(finder, std::string::npos);
    const size_t builder =
        source.find("ComputeGraph MoERoutedFFNService::buildDeviceMoERebalanceMaintenanceGraph",
                    finder);
    ASSERT_NE(builder, std::string::npos);
    const std::string finder_body = source.substr(finder, builder - finder);

    EXPECT_NE(finder_body.find("binding.role != GraphSideRebalanceBindingRole::DecodeMaintenance"),
              std::string::npos)
        << "Async decode maintenance must reject layer-local prefill LLEP bindings.";
    EXPECT_NE(finder_body.find("binding.workspace_name.rfind(\"moe_device_rebalance_\", 0)"),
              std::string::npos)
        << "Decode maintenance bindings must point at the domain-wide decode workspace.";
    EXPECT_NE(finder_body.find("multiple decode maintenance bindings"),
              std::string::npos)
        << "The graph builder must fail closed instead of making unordered binding selection.";

    const size_t builder_end =
        source.find("void MoERoutedFFNService::appendPrefixCacheFingerprintMaterial",
                    builder);
    ASSERT_NE(builder_end, std::string::npos);
    const std::string builder_body = source.substr(builder, builder_end - builder);

    EXPECT_NE(builder_body.find("findDeviceMoERebalanceMaintenanceBinding(device)"),
              std::string::npos)
        << "Maintenance graph construction must use the explicit decode-binding selector.";
    EXPECT_EQ(builder_body.find("std::find_if"), std::string::npos)
        << "Map-order selection can attach decode maintenance to a prefill LLEP binding.";

    const size_t prefill_binding =
        source.find("moe_graph_rebalance_bindings_[binding_key] = GraphSideRebalanceBinding{");
    ASSERT_NE(prefill_binding, std::string::npos);
    const size_t prefill_binding_end =
        source.find("return &moe_graph_rebalance_bindings_", prefill_binding);
    ASSERT_NE(prefill_binding_end, std::string::npos);
    const std::string prefill_binding_body =
        source.substr(prefill_binding, prefill_binding_end - prefill_binding);
    EXPECT_NE(prefill_binding_body.find(".role = prefill_transfer_binding_role"),
              std::string::npos)
        << "Layer-local prefill bindings must retain their exact current-batch or prefix-rehydration role.";

    const size_t prefill_role =
        source.find("const GraphSideRebalanceBindingRole prefill_transfer_binding_role");
    ASSERT_NE(prefill_role, std::string::npos);
    const size_t transport_candidate =
        source.find("const bool graph_rebalance_transport_candidate", prefill_role);
    ASSERT_NE(transport_candidate, std::string::npos);
    const std::string prefill_role_body =
        source.substr(prefill_role, transport_candidate - prefill_role);
    EXPECT_NE(prefill_role_body.find("GraphSideRebalanceBindingRole::CurrentBatchLLEPTransfer"),
              std::string::npos)
        << "A real current-batch LLEP transaction needs its own typed binding role.";
    EXPECT_NE(prefill_role_body.find("GraphSideRebalanceBindingRole::PrefixRuntimeRehydrationTransfer"),
              std::string::npos)
        << "Prefix rehydration must not alias current-batch row-assignment policy or evidence.";

    const size_t decode_binding =
        source.find("moe_graph_rebalance_bindings_[domain_key] = GraphSideRebalanceBinding{");
    ASSERT_NE(decode_binding, std::string::npos);
    const size_t decode_binding_end =
        source.find("graph_rebalance_plan_inserted = true", decode_binding);
    ASSERT_NE(decode_binding_end, std::string::npos);
    const std::string decode_binding_body =
        source.substr(decode_binding, decode_binding_end - decode_binding);
    EXPECT_NE(decode_binding_body.find("GraphSideRebalanceBindingRole::DecodeMaintenance"),
              std::string::npos)
        << "Decode graph-side rebalance bindings must be tagged as maintenance bindings.";
    EXPECT_EQ(decode_binding_body.find("GraphSideRebalanceBindingRole::CurrentBatchLLEPTransfer"),
              std::string::npos)
        << "The domain-wide decode binding must not be tagged as current-batch LLEP.";
    EXPECT_EQ(decode_binding_body.find("GraphSideRebalanceBindingRole::PrefixRuntimeRehydrationTransfer"),
              std::string::npos)
        << "The domain-wide decode binding must not be tagged as prefix rehydration.";
}

TEST(Test__Qwen35MoEGraph,
     CurrentBatchLLEPEconomyPolicyIsIndependentOfDurableResidencyMaintenance)
{
    const std::string source = llaminar2::test_support::readSourceFileOrFamily(LLAMINAR_QWEN35_MOE_GRAPH_SOURCE);
    ASSERT_FALSE(source.empty()) << "Unable to open " << LLAMINAR_QWEN35_MOE_GRAPH_SOURCE;

    const size_t config_builder = source.find("auto makeGraphRebalanceConfig =");
    ASSERT_NE(config_builder, std::string::npos);
    const size_t config_builder_end =
        source.find("auto graphRebalanceMovesFixedPayloadCapacity", config_builder);
    ASSERT_NE(config_builder_end, std::string::npos);
    const std::string config_body =
        source.substr(config_builder, config_builder_end - config_builder);

    EXPECT_NE(config_body.find("[&](GraphSideRebalanceBindingRole purpose)"),
              std::string::npos)
        << "Rebalance policy construction must require an explicit transaction role.";
    EXPECT_NE(config_body.find("if (current_batch_llep_policy &&"),
              std::string::npos)
        << "Current-batch LLEP must reject a graph without the declarative least-loaded policy.";

    const size_t decode_case = config_body.find(
        "case GraphSideRebalanceBindingRole::DecodeMaintenance:");
    const size_t current_batch_case = config_body.find(
        "case GraphSideRebalanceBindingRole::CurrentBatchLLEPTransfer:",
        decode_case);
    const size_t prefix_case = config_body.find(
        "case GraphSideRebalanceBindingRole::PrefixRuntimeRehydrationTransfer:",
        current_batch_case);
    ASSERT_NE(decode_case, std::string::npos);
    ASSERT_NE(current_batch_case, std::string::npos);
    ASSERT_NE(prefix_case, std::string::npos);

    const std::string decode_policy =
        config_body.substr(decode_case, current_batch_case - decode_case);
    const std::string current_batch_policy =
        config_body.substr(current_batch_case, prefix_case - current_batch_case);
    EXPECT_NE(decode_policy.find("deviceRebalanceConfigOrEnv("),
              std::string::npos)
        << "Durable decode maintenance must retain its configured economy floors.";
    EXPECT_EQ(current_batch_policy.find("deviceRebalanceConfigOrEnv("),
              std::string::npos)
        << "Durable residency thresholds must never suppress current-batch LLEP.";
    EXPECT_NE(current_batch_policy.find(".min_load_spread_improvement = 0u"),
              std::string::npos);
    EXPECT_NE(current_batch_policy.find(".min_load_spread_improvement_divisor = 0u"),
              std::string::npos);
    EXPECT_NE(current_batch_policy.find(".min_wave_spread_improvement_per_payload_slot = 0u"),
              std::string::npos);
    EXPECT_NE(current_batch_policy.find(
                  ".min_foreign_rows_per_critical_path_payload_slot = 0u"),
              std::string::npos);

    EXPECT_NE(config_body.find("if (current_batch_llep_policy)"),
              std::string::npos)
        << "LLEP alpha/lambda policy belongs exclusively to current-batch assignment.";
    EXPECT_NE(config_body.find("if (decode_maintenance_policy &&"),
              std::string::npos)
        << "Deferred runtime application must remain exclusive to decode maintenance.";
}

/**
 * @test CPU graph families borrow exact admitted engines and their final packed allocations.
 * @details Actual CPU NativeQuantised engines are prepared once, then the production
 * graph builder records prefill/decode for both logical NUMA owners. Replicated
 * ownership deliberately shadows domain aliases with a different sibling engine.
 */
TEST(Test__Qwen35MoEGraph, CPUOverlayGraphFamiliesReuseExactParticipantPackedEngines)
{
    using RegistryRole = ExpertGemmRegistry::WeightRole;
    const std::array roles{RegistryRole::GATE, RegistryRole::UP, RegistryRole::DOWN};
    struct Observation
    {
        const ITensorGemm *engine = nullptr;
        const uint8_t *storage = nullptr;
        size_t bytes = 0;
        size_t physical_bytes = 0;
        std::weak_ptr<ITensorGemm> lifetime;
        std::array<std::vector<float>, 2> reference;
    };
    for (const bool replicated : {false, true})
    for (const bool reverse : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << "replicated=" << replicated << " reverse=" << reverse);
        auto plan = makeLocalTPApportionedOverlayPlan("cpu_prepared_identity");
        if (replicated)
            plan->domains[0].routed_compute_policy = RoutedExpertComputePolicy::Replicated;
        const auto runtime = resolveMoEExpertOverlayRuntimePlan(plan);
        const auto model = ModelContext::createForTesting("cpu_prepared_identity.gguf", nullptr, 2, true);
        ASSERT_TRUE(model);ASSERT_TRUE(model->concreteWeightManager());
        auto manager = model->concreteWeightManager();
        auto &registry = manager->expertGemmRegistry();
        const auto store = manager->preparedWeightStore();
        std::array<std::array<std::array<Observation, 3>, 2>, 2> original{};
        std::vector<std::shared_ptr<TensorBase>> sources;
        size_t prepared_physical_bytes = 0;
        const auto *format = native_quantised_formats::forQuantType("Q4_0");
        ASSERT_NE(format, nullptr);
        const auto admitted_projection = resolveExpertPreparedProjectionMemoryGeometry(32, 32,
            ExpertWeightFormat::nativeQuantised({format->codebook_id, format->is_superblock, true}));
        for (int participant = 0; participant < 2; ++participant)
        for (int expert = 0; expert < 2; ++expert)
        {
            if (!replicated && participant != expert)
                continue;
            for (size_t role = 0; role < roles.size(); ++role)
            {
                std::vector<uint8_t> native(32 * sizeof(Q4_0Block));
                for (int block_index = 0; block_index < 32; ++block_index)
                {
                    Q4_0Block block{};
                    block.d = 0x3c00u; // Exact FP16 scale one.
                    const uint8_t q = static_cast<uint8_t>(9 + (participant + expert + role) % 3);
                    std::fill(std::begin(block.qs), std::end(block.qs), static_cast<uint8_t>(q | (q << 4u)));
                    std::memcpy(native.data() + block_index * sizeof(block), &block, sizeof(block));
                }
                auto source = std::make_shared<Q4_0Tensor>(std::vector<size_t>{32, 32}, native);
                auto engine = llaminar::v2::kernels::KernelFactory::prepareExpertGemmLocal(
                    std::shared_ptr<const TensorBase>(source), DeviceId::cpu());
                ASSERT_TRUE(engine);
                const auto *packed = engine->exportCPUNativeQuantisedPackedWeights();
                ASSERT_TRUE(packed);ASSERT_NE(packed->interleavedBase(), nullptr);
                ASSERT_GT(packed->native_interleaved.size(), 0u);
                original[participant][expert][role] = {
                    engine.get(), packed->interleavedBase(), packed->native_interleaved.size(),
                    packed->native_interleaved.allocationBytes() + packed->payload.allocationBytes() +
                        packed->int8_flat.allocationBytes(), engine};
                const auto physical_bytes = original[participant][expert][role].physical_bytes;
                EXPECT_LE(physical_bytes, admitted_projection.cpu_bytes);
                prepared_physical_bytes += physical_bytes;
                // Record the actual admitted CPU program before graph setup.
                // Both row counts use nonzero inputs and expert-specific weights.
                CPUProjectionTestWorkspace recorded_workspace(
                    2, 32, cpuProjectionTestRequirements(2, {engine.get()}));
                for (int rows : {1, 2})
                {
                    FP32Tensor input({static_cast<size_t>(rows), 32});
                    FP32Tensor output({static_cast<size_t>(rows), 32});
                    for (int row = 0; row < rows; ++row)
                    for (int column = 0; column < 32; ++column)
                        input.mutable_data()[row * 32 + column] = (row + 1) * 0.125f + (column % 4) * 0.25f;
                    ASSERT_TRUE(engine->multiply_tensor(&input, &output, rows, 32, 32,
                        true, 1.f, 0.f, nullptr, nullptr, -1, recorded_workspace.get()));
                    auto &reference = original[participant][expert][role].reference[rows - 1];
                    reference.assign(output.data(), output.data() + rows * 32);
                    EXPECT_TRUE(std::any_of(reference.begin(), reference.end(), [](float value) { return value != 0.0f; }));
                }
                registry.registerEngineForParticipant("cpu_prepared_identity", DeviceId::cpu(), 0,
                    participant, 0, expert, roles[role], engine.get(), engine);
                registry.registerEngineForDomain("cpu_prepared_identity", DeviceId::cpu(), 0,
                    expert, roles[role], engine.get(), engine);
                sources.push_back(std::move(source));
            }
        }
        if (replicated)
        {
            EXPECT_NE(original[0][0][0].engine, original[1][0][0].engine);
            EXPECT_NE(original[0][0][0].storage, original[1][0][0].storage);
            // The domain alias now points at participant one. Participant zero
            // must still receive its own distinct execution allocation.
            EXPECT_EQ(registry.getEngineForDomain("cpu_prepared_identity", DeviceId::cpu(), 0, 0,
                RegistryRole::GATE), original[1][0][0].engine);
        }
        EXPECT_EQ(store->expertSlabCount(), 0u);
        EXPECT_EQ(store->totalPopulatedExperts(), 0u);
        MockLocalTPContext local;
        local.setDevices(reverse ? std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::cpu(1), GlobalDeviceAddress::cpu(0)} :
                                   std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
        local.setBackend(CollectiveBackendType::HOST);
        const auto graphConfig = [&](int child)
        {
            auto config = makeMoEConfig(&local);
            config.d_model = 32;
            config.moe.intermediate_size = 32;
            config.moe.has_shared_expert = false;
            config.dense_tp_enabled = false;
            config.tp_device_idx = config.local_rank = child;
            config.moe.routed_compute_policy = replicated ? RoutedExpertComputePolicy::Replicated : RoutedExpertComputePolicy::Apportioned;
            config.moe.routed_expert_plan = plan;
            config.moe.expert_overlay_runtime_plan = runtime;
            config.refreshMoEExecutionPolicy();
            return config;
        };
        TensorArena arena;
        LayerWeights layer;
        layer.ffn_norm = arena.fp32({32});
        layer.moe_gate = arena.fp32({2, 32});
        // These raw parents are deliberately available: the old graph path
        // repacked them rather than borrowing the already-admitted registry.
        layer.moe_gate_exps = arena.fp32({32, 32, 2});
        layer.moe_up_exps = arena.fp32({32, 32, 2});
        layer.moe_down_exps = arena.fp32({32, 32, 2});
        std::vector<ComputeGraph> retained_graphs;
        for (int replay = 0; replay < 2; ++replay)
        for (const auto phase : {ForwardExecutionPhase::Prefill, ForwardExecutionPhase::Decode})
        for (int child = 0; child < 2; ++child)
        {
            const int participant = local.devices()[child].numa_node;
            const int rows = phase == ForwardExecutionPhase::Prefill ? 2 : 1;
            TestableQwen35MoEGraph builder(model, nullptr, graphConfig(child));
            builder.setPreparedWeightStore(store.get());
            auto buffers = makeActivationBuffers(arena, rows, 32, 2, 1);
            auto graph = builder.buildFFNGraphForPhase(layer, buffers, 0, rows, 1, DeviceId::cpu(), phase);
            const auto *node = graph.getNode("layer0_moe_expert_ffn_overlay_fast");
            ASSERT_NE(node, nullptr);
            const auto *stage = dynamic_cast<const MoEExpertComputeStage *>(node->stage.get());
            ASSERT_NE(stage, nullptr);
            size_t graph_physical_bytes = 0;
            size_t participant_physical_bytes = 0;
            for (int expert = 0; expert < 2; ++expert)
            {
                const auto observed = stage->nativePreparedExpertObservationForTesting(expert);
                EXPECT_EQ(observed.resolution, MoEExpertWeightResolutionPolicy::PreparedRegistryOnly);
                EXPECT_FALSE(observed.has_raw_parents);
                const std::array engines{observed.gate, observed.up, observed.down};
                for (size_t role = 0; role < roles.size(); ++role)
                {
                    const auto &expected = original[participant][expert][role];
                    EXPECT_EQ(engines[role], expected.engine);
                    if (!expected.engine)
                        continue;
                    const auto *packed = engines[role]->exportCPUNativeQuantisedPackedWeights();
                    ASSERT_TRUE(packed);
                    EXPECT_EQ(packed->interleavedBase(), expected.storage);
                    EXPECT_EQ(packed->native_interleaved.size(), expected.bytes);
                    const auto physical_bytes = packed->native_interleaved.allocationBytes() +
                        packed->payload.allocationBytes() + packed->int8_flat.allocationBytes();
                    EXPECT_EQ(physical_bytes, expected.physical_bytes);
                    graph_physical_bytes += physical_bytes;
                    participant_physical_bytes += expected.physical_bytes;
                    FP32Tensor input({static_cast<size_t>(rows), 32});
                    FP32Tensor output({static_cast<size_t>(rows), 32});
                    for (int row = 0; row < rows; ++row)
                    for (int column = 0; column < 32; ++column)
                        input.mutable_data()[row * 32 + column] = (row + 1) * 0.125f + (column % 4) * 0.25f;
                    std::fill_n(output.mutable_data(), rows * 32, std::numeric_limits<float>::quiet_NaN());
                    // The observation API is const because it exposes immutable
                    // bindings. GEMM submission uses the existing mutable API
                    // for invocation-local CPU scratch; weights stay unchanged.
                    auto *engine = const_cast<ITensorGemm *>(engines[role]);
                    CPUProjectionTestWorkspace replay_workspace(
                        rows, 32, cpuProjectionTestRequirements(rows, {engine}));
                    ASSERT_TRUE(engine->multiply_tensor(&input, &output, rows, 32, 32,
                        true, 1.f, 0.f, nullptr, nullptr, -1, replay_workspace.get()));
                    const auto &reference = expected.reference[rows - 1];
                    ASSERT_EQ(reference.size(), static_cast<size_t>(rows * 32));
                    EXPECT_EQ(std::memcmp(output.data(), reference.data(), reference.size() * sizeof(float)), 0);
                }
            }
            EXPECT_EQ(graph_physical_bytes, participant_physical_bytes);
            EXPECT_LE(graph_physical_bytes, prepared_physical_bytes);
            // No second prepared slab family or populated engine appears as
            // graph families are recorded and replayed in different phases.
            EXPECT_EQ(store->expertSlabCount(), 0u);
            EXPECT_EQ(store->totalPopulatedExperts(), 0u);
            retained_graphs.push_back(std::move(graph));
        }
        // Prefill and decode are separate consumers of one participant bank.
        // Departing one consumer must drop its own reference, never release the
        // allocation while a sibling graph or canonical registry still uses it.
        auto stageAt = [&](size_t graph_index)
        {
            auto *node = retained_graphs.at(graph_index).getNode("layer0_moe_expert_ffn_overlay_fast");
            return dynamic_cast<MoEExpertComputeStage *>(node->stage.get());
        };
        auto *prefill = stageAt(0);
        auto *decode = stageAt(2);
        ASSERT_NE(prefill, nullptr);
        ASSERT_NE(decode, nullptr);
        const int participant = local.devices()[0].numa_node;
        const int moved_expert = replicated ? 0 : participant;
        std::vector<bool> resident(2, replicated);
        resident[moved_expert] = true;
        auto departed = resident;
        departed[moved_expert] = false;
        const auto replaySibling = [&]()
        {
            const auto observed = decode->nativePreparedExpertObservationForTesting(moved_expert);
            const std::array engines{observed.gate, observed.up, observed.down};
            for (size_t role = 0; role < roles.size(); ++role)
            {
                auto *engine = const_cast<ITensorGemm *>(engines[role]);
                ASSERT_EQ(engine, original[participant][moved_expert][role].engine);
                const auto *packed = engine->exportCPUNativeQuantisedPackedWeights();
                ASSERT_NE(packed, nullptr);
                EXPECT_EQ(packed->interleavedBase(), original[participant][moved_expert][role].storage);
                FP32Tensor input({1, 32});
                FP32Tensor output({1, 32});
                for (int column = 0; column < 32; ++column)
                    input.mutable_data()[column] = 0.125f + (column % 4) * 0.25f;
                std::fill_n(output.mutable_data(), 32, std::numeric_limits<float>::quiet_NaN());
                CPUProjectionTestWorkspace workspace(1, 32, cpuProjectionTestRequirements(1, {engine}));
                ASSERT_TRUE(engine->multiply_tensor(&input, &output, 1, 32, 32,
                    true, 1.f, 0.f, nullptr, nullptr, -1, workspace.get()));
                const auto &reference = original[participant][moved_expert][role].reference[0];
                EXPECT_EQ(std::memcmp(output.data(), reference.data(), 32 * sizeof(float)), 0);
            }
        };
        for (int reset = 0; reset < 2; ++reset)
        {
            (void)prefill->releaseDepartedExperts(departed);
            prefill->applyExpertMask(departed);
            EXPECT_EQ(prefill->nativePreparedExpertObservationForTesting(moved_expert).gate, nullptr);
            replaySibling();
            // A transferred/prepared publication supplies shared final engines.
            // Every cached graph adopts those same allocations on re-arrival.
            std::unordered_map<int, PreparedExpertEngines> arrivals;
            arrivals.emplace(moved_expert, PreparedExpertEngines{
                original[participant][moved_expert][0].lifetime.lock(),
                original[participant][moved_expert][1].lifetime.lock(),
                original[participant][moved_expert][2].lifetime.lock()});
            ASSERT_TRUE(prefill->registerAndPrepareNewExperts(resident, nullptr, &arrivals));
            prefill->applyExpertMask(resident);
            EXPECT_EQ(prefill->nativePreparedExpertObservationForTesting(moved_expert).gate,
                original[participant][moved_expert][0].engine);
            arrivals.clear();
            replaySibling();
            EXPECT_EQ(store->expertSlabCount(), 0u);
            EXPECT_EQ(store->totalPopulatedExperts(), 0u);
        }
        // Deliberately present coarse sibling aliases to the service context.
        // A participant registry consumer must ignore these during arrival and
        // must not replace/retire their independently owned canonical slots.
        {
            PreparedWeightStore coarse_store(ModelContextId{9876});
            auto context = prefill->buildWeightContext();
            context.prepared_store = &coarse_store;
            const std::array store_roles{WeightRole::MoEExpertGate,
                WeightRole::MoEExpertUp, WeightRole::MoEExpertDown};
            std::array<ExpertSlabRef, 3> slabs;
            for (size_t role = 0; role < roles.size(); ++role)
            {
                ExpertSlabDescriptor descriptor;
                descriptor.layer_idx = 0;
                descriptor.role = store_roles[role];
                descriptor.device = DeviceId::cpu();
                descriptor.num_experts = 2;
                descriptor.local_expert_start = 0;
                descriptor.local_expert_count = 2;
                descriptor.rows_per_expert = 32;
                descriptor.cols_per_expert = 32;
                slabs[role] = coarse_store.registerExpertSlab(descriptor);
                auto sibling = original[participant][moved_expert][(role + 1) % 3].lifetime.lock();
                ExpertArrival arrival;
                arrival.expert_id = moved_expert;
                arrival.engine = sibling.get();
                arrival.engine_lifetime = sibling;
                arrival.derivation = WeightDerivationKind::RebalancedExpertReplica;
                coarse_store.registerArrivedExperts(slabs[role], {arrival});
            }
            context.gate_slab_ref = slabs[0];
            context.up_slab_ref = slabs[1];
            context.down_slab_ref = slabs[2];
            (void)MoEExpertWeightService::releaseDepartedExperts(context, departed);
            for (size_t role = 0; role < roles.size(); ++role)
                EXPECT_EQ(coarse_store.expertGemmKernel(slabs[role], moved_expert),
                    original[participant][moved_expert][(role + 1) % 3].engine);
            std::unordered_map<int, PreparedExpertEngines> arrivals;
            arrivals.emplace(moved_expert, PreparedExpertEngines{
                original[participant][moved_expert][0].lifetime.lock(),
                original[participant][moved_expert][1].lifetime.lock(),
                original[participant][moved_expert][2].lifetime.lock()});
            ASSERT_TRUE(MoEExpertWeightService::registerAndPrepareNewExperts(
                context, resident, nullptr, &arrivals));
            const auto observed = prefill->nativePreparedExpertObservationForTesting(moved_expert);
            const std::array actual{observed.gate, observed.up, observed.down};
            for (size_t role = 0; role < roles.size(); ++role)
            {
                EXPECT_EQ(actual[role], original[participant][moved_expert][role].engine);
                EXPECT_EQ(coarse_store.expertGemmKernel(slabs[role], moved_expert),
                    original[participant][moved_expert][(role + 1) % 3].engine);
            }
            (void)MoEExpertWeightService::releaseDepartedExperts(context, departed);
            replaySibling();
        }
        (void)prefill->releaseDepartedExperts(departed);
        prefill->applyExpertMask(departed);
        replaySibling();

        // An exact owner tuple does not authenticate a wrong projection shape.
        // Sweep both N and K of all roles, restoring the canonical bank after
        // every rejection so no negative control contaminates another case.
        for (size_t role = 0; role < roles.size(); ++role)
        for (int changed_dimension = 0; changed_dimension < 2; ++changed_dimension)
        {
            const size_t n = changed_dimension == 0 ? 33 : 32;
            const size_t k = changed_dimension == 1 ? 33 : 32;
            auto source = std::make_shared<FP32Tensor>(std::vector<size_t>{n, k});
            auto wrong = llaminar::v2::kernels::KernelFactory::prepareExpertGemmLocal(
                std::shared_ptr<const TensorBase>(source), DeviceId::cpu());
            ASSERT_TRUE(wrong);
            registry.registerEngineForParticipant("cpu_prepared_identity", DeviceId::cpu(), 0,
                participant, 0, moved_expert, roles[role], wrong.get(), wrong);
            TestableQwen35MoEGraph invalid(model, nullptr, graphConfig(0));
            invalid.setPreparedWeightStore(store.get());
            auto invalid_buffers = makeActivationBuffers(arena, 1, 32, 2, 1);
            EXPECT_THROW(invalid.buildFFNGraphForPhase(layer, invalid_buffers, 0, 1, 1,
                DeviceId::cpu(), ForwardExecutionPhase::Decode), std::invalid_argument);
            auto restored = original[participant][moved_expert][role].lifetime.lock();
            ASSERT_TRUE(restored);
            registry.registerEngineForParticipant("cpu_prepared_identity", DeviceId::cpu(), 0,
                participant, 0, moved_expert, roles[role], restored.get(), restored);
        }
        registry.clear();
        replaySibling();
        for (const auto &participant : original)
        for (const auto &expert : participant)
        for (const auto &role : expert)
            if (role.engine)
                EXPECT_FALSE(role.lifetime.expired()) << "Graph stage must retain the actual engine allocation";
        // A missing registry is a failed admission, never permission to repack
        // a fresh family from the still-available raw parents.
        TestableQwen35MoEGraph missing(model, nullptr, graphConfig(0));
        missing.setPreparedWeightStore(store.get());
        auto buffers = makeActivationBuffers(arena, 2, 32, 2, 1);
        EXPECT_THROW(missing.buildFFNGraphForPhase(layer, buffers, 0, 2, 1, DeviceId::cpu(),
            ForwardExecutionPhase::Prefill), std::runtime_error);
        retained_graphs.clear();
        for (const auto &participant : original)
        for (const auto &expert : participant)
        for (const auto &role : expert)
            if (role.engine)
                EXPECT_TRUE(role.lifetime.expired()) << "No hidden second authority may retain the engine";
    }
}

/** @test All-GPU TP4 needs its real canonical reduction, never an invented external sparse return. */
TEST(Test__Qwen35MoEGraph, CapturedLocalTPZeroExternalQuotaPreservesCanonicalPublication)
{
    for (const auto external : {DeviceId::cpu(), DeviceId::cuda(0)}) {
        auto plan = makeROCmPhaseSplitApportionedOverlayPlan("rocm_continuation");
        plan->continuation_domain_spec.setDensePolicy(DenseParallelPolicy::TensorParallel);
        plan->routed_tiers.front().fallback = false;
        plan->routed_tiers.front().resolved_live_experts_per_layer = {2};
        plan->domains.push_back(expertDomain("external_experts", ExecutionDomainScope::SINGLE,
            external.is_cpu() ? CollectiveBackendType::HOST : CollectiveBackendType::NCCL,
            RoutedExpertComputePolicy::Apportioned,
            {external.is_cpu() ? GlobalDeviceAddress::cpu(0) : GlobalDeviceAddress::cuda(0)}, {}));
        plan->routed_tiers.push_back({.name = "external", .domain = "external_experts", .priority = 10,
            .max_experts_per_layer = 2, .memory_budget_bytes = 4096, .fallback = true,
            .resolved_live_experts_per_layer = {0}});
        const auto local = MoEExpertOwnerMap::build(*plan);
        EXPECT_FALSE(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(*plan, local, 0, MoERebalanceRuntimeMode::Off, ""));
        EXPECT_FALSE(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(*plan, local, 0, MoERebalanceRuntimeMode::Dynamic, ""));
        // A mutable tier without its admitted zero quota cannot be erased by an initially empty mask.
        auto unfrozen = *plan;
        unfrozen.routed_tiers.back().resolved_live_experts_per_layer.clear();
        EXPECT_THROW(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(unfrozen, local, 0,
            MoERebalanceRuntimeMode::Dynamic), std::logic_error);
        // A separately admitted positive external quota requires a real CPU or mapped return.
        auto moved = *plan;
        moved.placements.front().routed_expert_tier = {0, 1};
        moved.routed_tiers.front().resolved_live_experts_per_layer = {1};
        moved.routed_tiers.back().resolved_live_experts_per_layer = {1};
        const auto remote = MoEExpertOwnerMap::buildTransition(moved, local);
        EXPECT_TRUE(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(moved, remote, 0, MoERebalanceRuntimeMode::Off));
        EXPECT_TRUE(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(moved, remote, 0, MoERebalanceRuntimeMode::Dynamic));
        EXPECT_TRUE(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(moved, remote, 0,
            MoERebalanceRuntimeMode::Dynamic, "original_completed_sparse_return"));
        EXPECT_THROW(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(moved, remote, 0,
            MoERebalanceRuntimeMode::Dynamic, ""), std::runtime_error);
        // A legal dynamic swap changes expert IDs, not the original per-tier physical quota.
        auto swapped = moved;
        swapped.placements.front().routed_expert_tier = {1, 0};
        const auto next = MoEExpertOwnerMap::buildTransition(swapped, remote);
        EXPECT_TRUE(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(swapped, next, 0,
            MoERebalanceRuntimeMode::Dynamic, "original_completed_sparse_return"));
        EXPECT_THROW(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(swapped, next, 0,
            MoERebalanceRuntimeMode::Dynamic, ""), std::runtime_error);
        EXPECT_THROW(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(moved, local, 0,
            MoERebalanceRuntimeMode::Dynamic), std::logic_error);
        EXPECT_THROW(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(*plan, local, 1,
            MoERebalanceRuntimeMode::Off), std::logic_error);
    }
}

/** @test Frozen empty tiers do not manufacture a CPU capture boundary, including PP layer offsets. */
TEST(Test__Qwen35MoEGraph, AdmittedHostServiceOmitsOnlyPermanentlyEmptyTiers)
{
    MockMPIContext world(0, 1);
    for (const int first_layer : {0, 17}) {
        auto plan = makeROCmPhaseSplitApportionedOverlayPlan("rocm_continuation");
        plan->first_model_layer = first_layer;
        plan->continuation_domain_spec.setDensePolicy(DenseParallelPolicy::TensorParallel);
        plan->routed_tiers.front().fallback = false;
        plan->routed_tiers.front().resolved_live_experts_per_layer = {2, 2};
        plan->placements = {{.layer = first_layer, .routed_expert_tier = {0, 0}},
                            {.layer = first_layer + 1, .routed_expert_tier = {0, 0}}};
        plan->domains.push_back(expertDomain("cpu_experts", ExecutionDomainScope::SINGLE,
            CollectiveBackendType::HOST, RoutedExpertComputePolicy::Apportioned,
            {GlobalDeviceAddress::cpu(0)}, {}));
        plan->routed_tiers.push_back({.name = "external", .domain = "cpu_experts", .priority = 10,
            .max_experts_per_layer = 2, .memory_budget_bytes = 4096, .fallback = true,
            .resolved_live_experts_per_layer = {0, 0}});
        const auto local = MoEExpertOwnerMap::build(*plan);

        // Cold planning retains all authored services before it knows quotas.
        const auto planned = MoEOverlayHostServiceContract::resolve(*plan, local.participants(), world);
        ASSERT_TRUE(planned.hasHostBoundary());
        ASSERT_EQ(planned.localParticipants().size(), 1u);
        const auto admitted = MoEOverlayHostServiceContract::resolveAdmitted(*plan, local, world);
        EXPECT_FALSE(admitted.hasHostBoundary());
        EXPECT_TRUE(admitted.localParticipants().empty());
        EXPECT_TRUE(admitted.externalParticipants().empty());
        EXPECT_EQ(admitted.continuationTier(), planned.continuationTier());
        for (const bool authority : {false, true}) {
            EXPECT_EQ(admitted.captureEnvelope(authority), GraphNativeCaptureEnvelope::DeviceOwnedTimelineTransaction);
            DeviceGraphExecutor::DecodeCapturePolicy policy;
            policy.allow_cached_graph_replay = true;
            policy.heterogeneous_segmented_enabled = true;
            policy.graph_replay_plan_policy = DeviceGraphExecutor::GraphReplayPlanPolicy::AllowHeterogeneousBoundarySegmentation;
            ASSERT_TRUE(DeviceGraphCaptureController::constrainReplayPolicyToNativeEnvelope(
                admitted.captureEnvelope(authority), policy));
            EXPECT_EQ(policy.graph_replay_plan_policy, DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph);
            EXPECT_TRUE(policy.defer_final_sync);
            policy.allow_cached_graph_replay = false;
            EXPECT_FALSE(DeviceGraphCaptureController::constrainReplayPolicyToNativeEnvelope(
                admitted.captureEnvelope(authority), policy));
        }

        EXPECT_FALSE(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(*plan, local, first_layer,
            MoERebalanceRuntimeMode::Dynamic, ""));
        EXPECT_FALSE(Qwen35MoEPrefixRuntimeTestPeer::requiresReturn(*plan, local, first_layer + 1,
            MoERebalanceRuntimeMode::Dynamic, ""));

        // Empty current ownership cannot erase an unresolved future tier.
        auto unresolved = *plan;
        unresolved.routed_tiers.back().resolved_live_experts_per_layer.clear();
        EXPECT_TRUE(MoEOverlayHostServiceContract::resolveAdmitted(unresolved, local, world).hasHostBoundary());
        auto incomplete = *plan;
        incomplete.routed_tiers.back().resolved_live_experts_per_layer = {0};
        EXPECT_THROW(MoEOverlayHostServiceContract::resolveAdmitted(incomplete, local, world), std::logic_error);

        // One later layer's real contribution preserves the complete host service.
        auto positive = *plan;
        positive.routed_tiers.front().resolved_live_experts_per_layer = {2, 1};
        positive.routed_tiers.back().resolved_live_experts_per_layer = {0, 1};
        positive.placements.back().routed_expert_tier = {0, 1};
        const auto external = MoEExpertOwnerMap::buildTransition(positive, local);
        const auto active = MoEOverlayHostServiceContract::resolveAdmitted(positive, external, world);
        EXPECT_TRUE(active.hasHostBoundary());
        for (const bool authority : {false, true}) {
            const auto envelope = authority ? GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction
                                            : GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction;
            EXPECT_EQ(active.captureEnvelope(authority), envelope);
            EXPECT_EQ(planned.captureEnvelope(authority), envelope);
            DeviceGraphExecutor::DecodeCapturePolicy policy;
            policy.allow_cached_graph_replay = true;
            policy.heterogeneous_segmented_enabled = true;
            ASSERT_TRUE(DeviceGraphCaptureController::constrainReplayPolicyToNativeEnvelope(envelope, policy));
            EXPECT_EQ(policy.graph_replay_plan_policy,
                DeviceGraphExecutor::GraphReplayPlanPolicy::AllowHeterogeneousBoundarySegmentation);
            policy.heterogeneous_segmented_enabled = false;
            EXPECT_FALSE(DeviceGraphCaptureController::constrainReplayPolicyToNativeEnvelope(envelope, policy));
        }

        ASSERT_EQ(active.localParticipants().size(), 1u);
        EXPECT_EQ(active.localParticipants().front(), planned.localParticipants().front());
        EXPECT_THROW(MoEOverlayHostServiceContract::resolveAdmitted(*plan, external, world), std::logic_error);

        // Repeated projection cannot mutate the original declaration or owner map.
        EXPECT_FALSE(MoEOverlayHostServiceContract::resolveAdmitted(*plan, local, world).hasHostBoundary());
        EXPECT_TRUE(MoEOverlayHostServiceContract::resolve(*plan, local.participants(), world).hasHostBoundary());
    }
}

/** @test Reuse checks prepared records only for original dense or possibly-live expert owners. */
TEST(Test__Qwen35MoEGraph, AdmittedPreparedWeightAuthoritiesExcludeOnlyEmptyExternalEndpoints)
{
    for (const int first : {0, 17})
    for (const auto external : {DeviceId::cpu(), DeviceId::cuda(7), DeviceId::rocm(7)}) {
        auto plan = makeROCmPhaseSplitApportionedOverlayPlan("continuation");
        plan->first_model_layer = first;
        plan->routed_tiers.front().fallback = false;
        plan->routed_tiers.front().resolved_live_experts_per_layer = {2, 2};
        plan->placements = {{.layer = first, .routed_expert_tier = {0, 0}},
                            {.layer = first + 1, .routed_expert_tier = {0, 0}}};
        const auto address = external.is_cpu() ? GlobalDeviceAddress::cpu(0)
            : external.is_cuda() ? GlobalDeviceAddress::cuda(7) : GlobalDeviceAddress::rocm(7);
        plan->domains.push_back(expertDomain("external", ExecutionDomainScope::SINGLE,
            external.is_cpu() ? CollectiveBackendType::HOST : external.is_cuda() ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL,
            RoutedExpertComputePolicy::Apportioned, {address}, {}));
        plan->routed_tiers.push_back({.name = "empty", .domain = "external", .priority = 10,
            .max_experts_per_layer = 2, .memory_budget_bytes = 4096, .fallback = true,
            .resolved_live_experts_per_layer = {0, 0}});
        const auto execution = resolveMoEExpertOverlayExecutionPlan(plan,
            {.current_world_rank = 0, .world_size = 1});
        ASSERT_NE(std::find(execution.current_rank.local_devices.begin(), execution.current_rank.local_devices.end(), external),
            execution.current_rank.local_devices.end());
        const auto projected = admittedOverlayPreparedWeightDevices(*plan, execution);
        EXPECT_EQ(projected.size(), 4u);
        EXPECT_EQ(std::find(projected.begin(), projected.end(), external), projected.end());
        for (int gpu = 0; gpu < 4; ++gpu)
            EXPECT_NE(std::find(projected.begin(), projected.end(), DeviceId::rocm(gpu)), projected.end());
        // Runtime/source ownership remains the original five-device declaration.
        EXPECT_EQ(execution.current_rank.local_devices.size(), 5u);
        auto unresolved = *plan;
        for (auto& tier : unresolved.routed_tiers) tier.resolved_live_experts_per_layer.clear();
        EXPECT_EQ(admittedOverlayPreparedWeightDevices(unresolved, execution).size(), 5u);
        auto pre_admission = *plan;
        pre_admission.placements.clear();
        EXPECT_EQ(admittedOverlayPreparedWeightDevices(pre_admission, execution), execution.current_rank.local_devices);
        auto later = *plan;
        later.routed_tiers.front().resolved_live_experts_per_layer = {2, 1};
        later.routed_tiers.back().resolved_live_experts_per_layer = {0, 1};
        later.placements.back().routed_expert_tier = {0, 1};
        EXPECT_EQ(admittedOverlayPreparedWeightDevices(later, execution).size(), 5u);
        auto incomplete = *plan;
        incomplete.routed_tiers.back().resolved_live_experts_per_layer = {0};
        EXPECT_THROW(admittedOverlayPreparedWeightDevices(incomplete, execution), std::logic_error);
        // A zero routed quota cannot erase an independently authored shared expert owner.
        auto shared = std::make_shared<MoERoutedExpertPlacementPlan>(*plan);
        shared->shared_expert_domain = "external";
        const auto shared_execution = resolveMoEExpertOverlayExecutionPlan(shared,
            {.current_world_rank = 0, .world_size = 1});
        EXPECT_EQ(admittedOverlayPreparedWeightDevices(*shared, shared_execution).size(), 5u);
    }
}

namespace {
/** @brief Declared rank/NUMA membership only; no source geometry or execution admission is invented. */
std::shared_ptr<MoERoutedExpertPlacementPlan> preparedJointParticipantPlan(bool empty)
{
    auto plan=makeROCmPhaseSplitApportionedOverlayPlan("continuation");
    plan->routed_tiers[0].fallback=false;
    plan->routed_tiers[0].max_experts_per_layer=512;
    plan->routed_tiers[0].resolved_live_experts_per_layer={empty?512:64};
    plan->domains.push_back(expertDomain("joint_cpu",ExecutionDomainScope::NODE_LOCAL,CollectiveBackendType::MPI,
        RoutedExpertComputePolicy::TensorSharded,{GlobalDeviceAddress::cpu(0),GlobalDeviceAddress::cpu(1)},{0,1}));
    plan->routed_tiers.push_back({.name="fragments",.domain="joint_cpu",.priority=10,
        .max_experts_per_layer=448,.memory_budget_bytes=4096,.fallback=true,
        .resolved_live_experts_per_layer={empty?0:448}});
    plan->placements={{.layer=0,.routed_expert_tier=std::vector<int>(512,empty?0:1)}};
    if(!empty)std::fill_n(plan->placements[0].routed_expert_tier.begin(),64,0);
    return plan;
}
}
/** @test One expert per layer leaves the second CPU of its tier without any; only that CPU may have no prepared record. */
TEST(Test__Qwen35MoEGraph, AnExpertEndpointWithoutExpertsNeedsNoPreparedWeights)
{
    auto plan = makeROCmPhaseSplitApportionedOverlayPlan("continuation");
    plan->routed_tiers.front().fallback = false;
    plan->routed_tiers.front().max_experts_per_layer = 4;
    plan->routed_tiers.front().resolved_live_experts_per_layer = {3, 3};
    plan->domains.push_back(expertDomain("memory", ExecutionDomainScope::GLOBAL, CollectiveBackendType::MPI,
        RoutedExpertComputePolicy::Apportioned, {GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)}, {0, 1}));
    plan->routed_tiers.push_back({.name = "memory", .domain = "memory", .priority = 10, .max_experts_per_layer = 4, .memory_budget_bytes = 4096, .fallback = true,
        .resolved_live_experts_per_layer = {1, 1}});
    plan->placements = {{.layer = 0, .routed_expert_tier = {0, 0, 0, 1}}, {.layer = 1, .routed_expert_tier = {0, 0, 1, 0}}};
    const auto owners = MoEExpertOwnerMap::build(*plan);
    EXPECT_FALSE(overlayDeviceNeedsNoPreparedWeights(*plan, owners, 0, DeviceId::cpu()));
    EXPECT_TRUE(overlayDeviceNeedsNoPreparedWeights(*plan, owners, 1, DeviceId::cpu()));
    EXPECT_FALSE(overlayDeviceNeedsNoPreparedWeights(*plan, owners, 2, DeviceId::cpu())) << "not a member";
    // Cards of the dense layers need their records whatever experts they hold.
    plan->routed_tiers.front().resolved_live_experts_per_layer = {0, 0};
    plan->routed_tiers.back().resolved_live_experts_per_layer = {4, 4};
    plan->placements = {{.layer = 0, .routed_expert_tier = {1, 1, 1, 1}}, {.layer = 1, .routed_expert_tier = {1, 1, 1, 1}}};
    const auto all_on_cpus = MoEExpertOwnerMap::build(*plan);
    for (int gpu = 0; gpu < 4; ++gpu) EXPECT_FALSE(overlayDeviceNeedsNoPreparedWeights(*plan, all_on_cpus, 0, DeviceId::rocm(gpu)));
    EXPECT_FALSE(overlayDeviceNeedsNoPreparedWeights(*plan, all_on_cpus, 1, DeviceId::cpu()));
}

/** @test Prepared-record membership never constructs a whole-owner map for original joint CPU fragments. */
TEST(Test__Qwen35MoEGraph, PreparedJointParticipantProjectionDoesNotMintOwners)
{
    for(bool empty:{false,true}) {
        auto plan=preparedJointParticipantPlan(empty);
        for(int rank:{0,1}) {
            const auto execution=resolveMoEExpertOverlayExecutionPlan(plan,{.current_world_rank=rank,.world_size=2});
            const auto before=MoEExpertOwnerMap::initialBuildAttempts();
            const auto devices=admittedOverlayPreparedWeightDevices(*plan,execution);
            EXPECT_EQ(MoEExpertOwnerMap::initialBuildAttempts(),before);
            const auto cpu=std::find(devices.begin(),devices.end(),DeviceId::cpu());
            EXPECT_EQ(cpu!=devices.end(),!empty);
            EXPECT_EQ(plan->placements[0].routed_expert_tier.size(),512u);
            EXPECT_EQ(plan->routed_tiers[1].resolved_live_experts_per_layer[0],empty?0:448);
        }
    }
}
/** @test Descriptor projection rejects omitted/foreign/reordered members and contradicted frozen zero tiers. */
TEST(Test__Qwen35MoEGraph, PreparedParticipantDescriptorProjectionIsExact)
{
    auto plan=preparedJointParticipantPlan(false);
    const auto participants=MoEExpertOwnerMap::declaredParticipants(*plan,{.reject_tensor_sharded_domains=false});
    const auto before=MoEExpertOwnerMap::initialBuildAttempts();
    EXPECT_EQ(MoEOverlayHostServiceContract::admittedExpertParticipants(*plan,participants),participants);
    EXPECT_EQ(MoEExpertOwnerMap::initialBuildAttempts(),before);
    auto invalid=participants;invalid.pop_back();
    EXPECT_THROW(MoEOverlayHostServiceContract::admittedExpertParticipants(*plan,invalid),std::logic_error);
    invalid=participants;++invalid.back().world_rank;
    EXPECT_THROW(MoEOverlayHostServiceContract::admittedExpertParticipants(*plan,invalid),std::logic_error);
    invalid=participants;std::swap(invalid.front(),invalid.back());
    EXPECT_THROW(MoEOverlayHostServiceContract::admittedExpertParticipants(*plan,invalid),std::logic_error);
    invalid=participants;++invalid.back().address.numa_node;
    EXPECT_THROW(MoEOverlayHostServiceContract::admittedExpertParticipants(*plan,invalid),std::logic_error);
    auto empty=preparedJointParticipantPlan(true);
    const auto zero=MoEExpertOwnerMap::declaredParticipants(*empty,{.reject_tensor_sharded_domains=false});
    EXPECT_EQ(MoEOverlayHostServiceContract::admittedExpertParticipants(*empty,zero).size(),4u);
    auto unresolved=*empty;unresolved.routed_tiers[1].resolved_live_experts_per_layer.clear();
    EXPECT_EQ(MoEOverlayHostServiceContract::admittedExpertParticipants(unresolved,zero).size(),zero.size());
    empty->placements[0].routed_expert_tier.back()=1;
    EXPECT_THROW(MoEOverlayHostServiceContract::admittedExpertParticipants(*empty,zero),std::logic_error);
    EXPECT_EQ(MoEExpertOwnerMap::initialBuildAttempts(),before);
}

#include "CPUJointColocatedSerialArenaLifecycle.inc"

namespace
{
/** @brief Expose only the real cold epoch declaration, never GPU readiness or private state. */
class EarlyEpochMemoryGraph final : public Qwen35MoEGraph
{
public:
    using Qwen35MoEGraph::Qwen35MoEGraph;
    using Qwen35MoEGraph::moeOverlayEpochArenaConfig;
    using Qwen35MoEGraph::moeActivationBatchMemoryAuthority;
};
}

/** @test Early arena initialization consumes original model admission before any prepared store exists. */
TEST(Test__Qwen35MoEGraph, EarlyEpochMemoryAuthorityBeforePreparedWeightStoreLifecycle)
{
    for (int replay = 0; replay < 20; ++replay) {
        SCOPED_TRACE(replay);
        const auto declared = admitEpochArenaForTest({.device_id = DeviceId::cpu()});
        const auto memory = declared.memory_authority;
        const auto model = ModelContext::createForTesting("early_epoch_metadata_only.gguf", nullptr, 1, true);
        const auto manager = model->concreteWeightManager();
        ASSERT_NE(manager, nullptr);
        manager->installPhysicalMemoryAuthority(memory);
        ASSERT_FALSE(manager->preparedWeightStoreIfInitialized());
        EarlyEpochMemoryGraph graph(makeMoEConfig());
        graph.setModelContext(model);
        const auto early = graph.moeOverlayEpochArenaConfig(DeviceId::cpu());
        EXPECT_EQ(early.memory_authority, memory);
        EXPECT_EQ(early.initial_epoch, 1u);
        EXPECT_EQ(early.initial_bank, 1u);
        EXPECT_EQ(early.request_slot_capacity, 1u);
        EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation), 0u);
        {
            // The exact declaration consumed by the GPU creation site is also
            // valid for the real CPU arena. This tests actual PMA allocation and
            // retirement without replacing a backend or inventing GPU ownership.
            DeviceMoEOverlayEpochArena arena(early);
            EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExecutionWorkspace,
                PhysicalMemoryMaterializationKind::NewAllocation), arena.allocationBytes());
            EXPECT_EQ(arena.control()->finite_parent, arena.finiteParent());
        }
        EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation), 0u);
        EXPECT_FALSE(manager->preparedWeightStoreIfInitialized());
        auto late_store = std::make_shared<PreparedWeightStore>();
        manager->setPreparedWeightStore(late_store);
        graph.setPreparedWeightStore(late_store.get());
        EXPECT_EQ(late_store->physicalMemoryAuthority(), memory);
        EXPECT_EQ(graph.moeOverlayEpochArenaConfig(DeviceId::cpu()).memory_authority, memory);
    }
}

/** @test A materializing epoch cannot use missing admission, another device or a foreign late store. */
TEST(Test__Qwen35MoEGraph, EarlyEpochMemoryAuthorityRejectsMissingAndForeignOwners)
{
    // Ordinary metadata construction still needs no PMA; consumption is the
    // checked boundary. No base-class global binding requirement is introduced.
    EarlyEpochMemoryGraph graph(makeMoEConfig());
    EXPECT_THROW((void)graph.moeOverlayEpochArenaConfig(DeviceId::cpu()), std::logic_error);
    graph.setModelContext(ModelContext::createForTesting("no_manager.gguf", nullptr, 1, false));
    EXPECT_THROW((void)graph.moeOverlayEpochArenaConfig(DeviceId::cpu()), std::logic_error);
    const auto model = ModelContext::createForTesting("no_admission.gguf", nullptr, 1, true);
    graph.setModelContext(model);
    EXPECT_THROW((void)graph.moeOverlayEpochArenaConfig(DeviceId::cpu()), std::logic_error);
    const auto original = admitEpochArenaForTest({.device_id = DeviceId::cpu()}).memory_authority;
    model->concreteWeightManager()->installPhysicalMemoryAuthority(original);
    EXPECT_EQ(graph.moeOverlayEpochArenaConfig(DeviceId::cpu()).memory_authority, original);
    EXPECT_THROW((void)graph.moeOverlayEpochArenaConfig(DeviceId::cuda(0)), std::logic_error);
    PreparedWeightStore unbound;
    graph.setPreparedWeightStore(&unbound);
    EXPECT_THROW((void)graph.moeOverlayEpochArenaConfig(DeviceId::cpu()), std::logic_error);
    PreparedWeightStore foreign;
    const auto other = admitEpochArenaForTest({.device_id = DeviceId::cpu()}).memory_authority;
    foreign.installPhysicalMemoryAuthority(other);
    graph.setPreparedWeightStore(&foreign);
    EXPECT_THROW((void)graph.moeOverlayEpochArenaConfig(DeviceId::cpu()), std::logic_error);
    EXPECT_THROW(model->concreteWeightManager()->installPhysicalMemoryAuthority(other), std::logic_error);
    graph.setPreparedWeightStore(nullptr); // Release the borrowed test pointer before either local store dies.
    EXPECT_EQ(original->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExecutionWorkspace,
        PhysicalMemoryMaterializationKind::NewAllocation), 0u);
    EXPECT_EQ(other->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExecutionWorkspace,
        PhysicalMemoryMaterializationKind::NewAllocation), 0u);
}

/** @test The production FFN creation site must not materialize tickets for discarded workspace graphs. */
TEST(Test__Qwen35MoEGraph, WorkspaceDeclarationUsesOriginalTicketFactoryWithoutMappedArena)
{
    using Peer=Qwen35MoEPrefixRuntimeTestPeer;
    for(const auto device:{DeviceId::cuda(0),DeviceId::rocm(0)})
    {
        auto config=makeMoEConfig();config.default_device=device;
        Qwen35MoEGraph graph(config);
        ForwardInput input;input.device=device;input.batch_size=1;
        input.graph_submission_intent=ForwardGraphSubmissionIntent::WorkspaceDeclaration;
        for(const int rows:{1,3,17,512})
        {
            input.seq_len=rows;
            input.execution_phase=rows==1?ForwardExecutionPhase::Decode:ForwardExecutionPhase::Prefill;
            auto ticket=Peer::dispatchDeclaration(graph,input);
            ASSERT_TRUE(ticket->isWorkspaceDeclaration());
            EXPECT_TRUE(ticket->hasValidConstructionIdentity());
            EXPECT_FALSE(ticket->hasValidBoundIdentity());
            EXPECT_FALSE(ticket->isBound());
            EXPECT_FALSE(ticket->armCapturedPublication());
            EXPECT_EQ(Peer::mappedTicketArenas(graph),0u);
            EXPECT_THROW((void)ticket->ticket(),std::logic_error);
        }
        input.graph_submission_intent=static_cast<ForwardGraphSubmissionIntent>(255);
        EXPECT_THROW((void)Peer::dispatchDeclaration(graph,input),std::invalid_argument);
        EXPECT_EQ(Peer::mappedTicketArenas(graph),0u);
    }
}

/** @test Sidecar manifests retain the same purpose/geometry without orphan mapped tickets. */
TEST(Test__Qwen35MoEGraph, MTPWorkspaceDeclarationUsesOriginalTicketFactoryWithoutMappedArena)
{
    using Peer=Qwen35MoEPrefixRuntimeTestPeer;
    MTPForwardInput defaults;
    EXPECT_EQ(defaults.graph_submission_intent,ForwardGraphSubmissionIntent::Execute);
    EXPECT_EQ(mtpForwardConstructionInput(defaults).graph_submission_intent,
        ForwardGraphSubmissionIntent::Execute);
    for(const auto device:{DeviceId::cuda(0),DeviceId::rocm(0)})
    {
        auto config=makeMoEConfig();config.default_device=device;
        Qwen35MoEGraph graph(config);
        const int host_token=19,host_position=7;
        const std::vector<int> lengths{1};
        MTPForwardInput input;
        input.device=device;input.graph_submission_intent=ForwardGraphSubmissionIntent::WorkspaceDeclaration;
        input.draft_token_ids=&host_token;input.position_ids=&host_position;
        input.draft_token_ids_device=reinterpret_cast<const void*>(0x12340);
        input.position_ids_device=reinterpret_cast<const void*>(0x23450);
        input.device_state_publication_stream=reinterpret_cast<void*>(0x34560);
        input.sequence_lengths=&lengths;
        input.sequence_lengths_device=reinterpret_cast<const int32_t*>(0x45670);
        for(const bool kv_only:{false,true})for(const int rows:{1,3,17,512})
        {
            input.kv_cache_only=kv_only;input.seq_len=rows;
            const auto forward=mtpForwardConstructionInput(input);
            EXPECT_EQ(forward.graph_submission_intent,input.graph_submission_intent);
            EXPECT_EQ(forward.token_ids,nullptr);EXPECT_EQ(forward.position_ids,nullptr);
            EXPECT_EQ(forward.token_ids_device,input.draft_token_ids_device);
            EXPECT_EQ(forward.position_ids_device,input.position_ids_device);
            EXPECT_EQ(forward.sequence_lengths,input.sequence_lengths);
            EXPECT_EQ(forward.sequence_lengths_device,input.sequence_lengths_device);
            EXPECT_EQ(forward.device_state_publication_stream,input.device_state_publication_stream);
            EXPECT_EQ(forward.seq_len,rows);EXPECT_EQ(forward.device,device);
            EXPECT_EQ(forward.execution_phase,kv_only?ForwardExecutionPhase::Prefill:ForwardExecutionPhase::Decode);
            auto ticket=Peer::mtpDeclaration(graph,input);
            const auto original=Peer::dispatchDeclaration(graph,forward);
            EXPECT_EQ(ticket->allocationBytes(),original->allocationBytes());
            ASSERT_TRUE(ticket->hasValidConstructionIdentity());
            EXPECT_TRUE(ticket->isWorkspaceDeclaration());EXPECT_FALSE(ticket->isBound());
            EXPECT_EQ(Peer::mappedTicketArenas(graph),0u);
            EXPECT_FALSE(ticket->armCapturedPublication());
            EXPECT_THROW((void)ticket->ticket(),std::logic_error);
            ComputeGraph declaration;applyForwardGraphConstructionIntent(declaration,forward);
            EXPECT_TRUE(declaration.isWorkspaceDeclaration());
            EXPECT_THROW(declaration.requireExecutable(),std::invalid_argument);
            ComputeGraph moved=std::move(declaration);
            EXPECT_THROW(moved.requireExecutable(),std::invalid_argument);
        }
        input.graph_submission_intent=ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch;
        EXPECT_EQ(mtpForwardConstructionInput(input).graph_submission_intent,input.graph_submission_intent);
        input.graph_submission_intent=static_cast<ForwardGraphSubmissionIntent>(255);
        EXPECT_THROW((void)Peer::mtpDeclaration(graph,input),std::invalid_argument);
        EXPECT_EQ(Peer::mappedTicketArenas(graph),0u);
    }
    MTPForwardInput cpu;const int token=3,position=2;
    cpu.draft_token_ids=&token;cpu.position_ids=&position;
    const auto cpu_forward=mtpForwardConstructionInput(cpu);
    EXPECT_EQ(cpu_forward.token_ids,&token);EXPECT_EQ(cpu_forward.position_ids,&position);
}

/** @test Batch consumes the original prepared-store handoff, unlike earlier metadata-only epoch declaration. */
TEST(Test__Qwen35MoEGraph, ActivationBatchRequiresOriginalPreparedAuthorityContract)
{
    for(int replay=0;replay<20;++replay){
        SCOPED_TRACE(replay);
        const auto original=admitEpochArenaForTest({.device_id=DeviceId::cpu()}).memory_authority;
        const auto model=ModelContext::createForTesting("batch_original_prepared_metadata.gguf",nullptr,1,true);
        const auto manager=model->concreteWeightManager();
        ASSERT_NE(manager,nullptr);
        manager->installPhysicalMemoryAuthority(original);
        EarlyEpochMemoryGraph graph(makeMoEConfig());graph.setModelContext(model);
        ASSERT_FALSE(manager->preparedWeightStoreIfInitialized());
        EXPECT_THROW(graph.moeActivationBatchMemoryAuthority(DeviceId::cpu()),std::logic_error);
        EXPECT_EQ(graph.moeOverlayEpochArenaConfig(DeviceId::cpu()).memory_authority,original);
        const auto store=manager->preparedWeightStore();
        ASSERT_NE(store,nullptr);ASSERT_EQ(store->physicalMemoryAuthority(),original);
        graph.setPreparedWeightStore(store.get());
        EXPECT_EQ(graph.moeActivationBatchMemoryAuthority(DeviceId::cpu()),original);
        EXPECT_THROW(graph.moeActivationBatchMemoryAuthority(DeviceId::cuda(113)),std::logic_error);
        graph.setPreparedWeightStore(nullptr);
        EXPECT_THROW(graph.moeActivationBatchMemoryAuthority(DeviceId::cpu()),std::logic_error);
        PreparedWeightStore missing;
        graph.setPreparedWeightStore(&missing);
        EXPECT_THROW(graph.moeActivationBatchMemoryAuthority(DeviceId::cpu()),std::logic_error);
        PreparedWeightStore foreign;
        foreign.installPhysicalMemoryAuthority(admitEpochArenaForTest({.device_id=DeviceId::cpu()}).memory_authority);
        graph.setPreparedWeightStore(&foreign);
        EXPECT_THROW(graph.moeActivationBatchMemoryAuthority(DeviceId::cpu()),std::logic_error);
        graph.setPreparedWeightStore(store.get());
        EXPECT_EQ(graph.moeActivationBatchMemoryAuthority(DeviceId::cpu()),original);
        EXPECT_EQ(original->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation),0u);
    }
}

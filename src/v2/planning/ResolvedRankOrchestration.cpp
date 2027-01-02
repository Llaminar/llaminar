/**
 * @file ResolvedRankOrchestration.cpp
 * @brief Shared pure composition of rank compilation and expert authority binding.
 *
 * User topology is copied, resolved against observed hardware, and validated
 * before one result is returned. Simple multi-device MoE is normalized through
 * the same single-tier authority as explicit overlays. No frontend-specific
 * placement, fake model geometry, physical-byte arithmetic or MPI protocol lives
 * here. Runtime and automatic candidates therefore use identical role lowering.
 *
 * Local and global pipeline stages share the original rank-owned prepared
 * source and PMA handoff. Global topology remains immutable metadata; remote
 * execution, activation transport and model-context reuse are not impersonated.
 */
#include "planning/ResolvedRankOrchestration.h"
#include "execution/config/GPUServingSelection.h"
#include "planning/SpeculativePlacement.h"
#include "models/deepseek4/DeepSeekV4SpeculativePrice.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/RankMemoryPlanInputs.h"
#include "planning/TensorParallelSourceDeclaration.h"
#include "planning/DeepSeekV4DenseTPAdmission.h"
#include "planning/WeightShardGeometry.h"
#include "models/deepseek4/DeepSeekV4MappedShardDomain.h"
#include "models/deepseek4/DeepSeekV4SpeculativePlan.h"
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include "models/ModelCapabilities.h"
#include "execution/mpi_orchestration/IExecutionPlanBuilder.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "execution/global/NamedDomainGraphBuilder.h"
#include "execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "execution/global_pp/GlobalPPRankPlanBuilder.h"
#include "config/OrchestrationConfigParser.h"
#include "config/OrchestrationStartupPolicy.h"
#include "loaders/WeightIdentity.h"
#include "tensors/BlockStructures.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "utils/DebugEnv.h"
#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace llaminar2
{
    LocalGPUExpertKernelPolicy selectLocalGPUExpertKernelPolicy(
        const MoERoutedExpertPlacementPlan &plan, const ModelMemoryProfile &model, const ClusterInventory &inventory,
        bool whole_model, RoutedExpertComputePolicy requested_compute)
    {
        using Policy = LocalGPUExpertKernelPolicy;
        const auto domain = std::find_if(plan.domains.begin(), plan.domains.end(),
            [&](const auto &entry) { return entry.name == plan.continuation_domain; });
        if (domain == plan.domains.end() || domain->scope != ExecutionDomainScope::RANK_LOCAL ||
            domain->owner_rank < 0 || static_cast<size_t>(domain->owner_rank) >= inventory.ranks.size() ||
            domain->participants.empty() || !domain->world_ranks.empty())
            return Policy::Generic;

        // Binding authenticates the devices of a rank-local domain against
        // its single owner. Only cross-rank domains carry a participant map.
        const auto &rank = inventory.getRank(domain->owner_rank);
        const auto isMeasuredMI50 = [&](const auto &endpoint) {
            const auto device = endpoint.toLocalDeviceId();
            if (!device.is_rocm()) return false;
            const auto gpu = std::find_if(rank.gpus.begin(), rank.gpus.end(), [&](const auto &candidate) {
                return candidate.type == DeviceType::ROCm && candidate.local_device_id == device.ordinal;
            });
            if (gpu == rank.gpus.end() || gpu->compute_units != 60) return false;
            const std::string_view target(gpu->native_isa);
            return target.substr(0, target.find(':')) == "gfx906";
        };
        if (!std::all_of(domain->participants.begin(), domain->participants.end(), isMeasuredMI50))
            return Policy::Generic;

        // With a single complete tensor-sharded tier of four MI50s, preserve
        // the exact TP4 policy for TP4-width-specialized verifier/HC programs.
        // All other qualified gfx906 MI50 cohorts (e.g. 2xMI50+2xCPU, 1/2/3/8xMI50)
        // receive the topology-independent GFX906MI50 fast-kernel policy.
        const bool maySelectTensorSharded = requested_compute == RoutedExpertComputePolicy::TensorSharded ||
            requested_compute == RoutedExpertComputePolicy::Automatic;
        const bool isQFNMI50TP4 = whole_model &&
            model.flash_next && model.d_model == 2560 && model.expert_count == 512 &&
            model.expert_used_count == 10 && model.expert_feed_forward_length == 640 &&
            model.expert_shared_feed_forward_length == 640 &&
            plan.domains.size() == 1 && plan.routed_tiers.size() == 1 &&
            plan.shared_expert_domain == plan.continuation_domain &&
            plan.effectiveBaseModelDomain() == plan.continuation_domain &&
            plan.routed_tiers.front().domain == plan.continuation_domain &&
            maySelectTensorSharded &&
            (domain->routed_compute_policy == RoutedExpertComputePolicy::TensorSharded ||
             (requested_compute == RoutedExpertComputePolicy::Automatic &&
              domain->routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns)) &&
            domain->participants.size() == 4;
        return isQFNMI50TP4 ? Policy::QFNMI50TP4 : Policy::GFX906MI50;
    }

    namespace
    {
        /**
         * @brief Prove both tiers can use identical ordered Down partitions.
         * @param plan Original mapped expert topology.
         * @param model Original source information, including learned predictor tensors.
         * @return True if each source Down splits evenly into the same complete
         *         source and activation blocks on both cohorts.
         */
        bool hasIdenticalNativeMixedTierCuts(
            const MoERoutedExpertPlacementPlan& plan, const ModelMemoryProfile& model)
        {
            if (!hasMappedGPUCPUIntermediateShardTopology(plan))
                return false;
            const auto findDomain = [&](const std::string& name) {
                return std::find_if(plan.domains.begin(), plan.domains.end(),
                    [&](const auto& domain) { return domain.name == name; });
            };
            const auto gpu = findDomain(plan.continuation_domain);
            const auto cpu = findDomain(plan.routed_tiers.back().domain);
            const auto degree = gpu->participants.size();
            if (degree != cpu->participants.size())
                return false;

            bool foundDown = false;
            for (const auto& tensor : model.tensors)
            {
                if (inferWeightRole(tensor.name) != WeightRole::MoEExpertDown)
                    continue;
                foundDown = true;
                const auto* format = native_quantised_formats::forQuantType(tensor.quant_type);
                if (!format)
                    return false;
                const auto sourceBlock = nativeQuantisedSourceBlockElements(*format);
                const auto cutBlock = nativeQuantisedPreparedCutElements(*format);
                const auto grain = static_cast<std::size_t>(std::lcm(cutBlock, 32));
                if (tensor.K == 0 || tensor.K % sourceBlock != 0 ||
                    tensor.K % degree != 0 || (tensor.K / degree) % grain != 0)
                    return false;
            }
            return foundDown;
        }
    }

    deepseek4::DenseTPAdmission deepseek4::DenseTPAdmission::bind(const MoERoutedExpertPlacementPlan &plan,
        const PlanningModelMetadata &model, const OrchestrationConfig &config, int batchSize, const MTPRuntimeConfig &mtp)
    {
        const auto &profile = model.memoryProfile();
        const auto &original = profile.deepseek_v4.value();
        const auto bound = DenseDomain::bind(plan, original);
        if (bound.mappedService() && !hasIdenticalNativeMixedTierCuts(plan, profile))
            throw std::invalid_argument("DeepSeek-V4 mapped CPU and CUDA experts must retain identical source-aligned Down cuts");
        const bool precision_ok = bound.isCPU()
            ? (config.tp_allreduce_precision_override.empty() ||
               config.tp_allreduce_precision_override == "fp16" ||
               config.tp_allreduce_precision_override == "bf16" ||
               config.tp_allreduce_precision_override == "fp32")
            : (config.tp_allreduce_precision_override == "fp32");
        if (batchSize != 1 || retainsMTPGraphCapacity(mtp) || !precision_ok)
            throw std::invalid_argument("DeepSeek-V4 dense TP requires one ordinary request, FP32 collectives, and no predictor");
        const bool images = !config.mmproj_path.empty();
        if (bound.isCPU())
        {
            if (images)
                throw std::invalid_argument("DeepSeek-V4 CPU dense TP does not support --mmproj image prompts");
        }
        else
        {
            if (images && original.image_bank_rows == 0)
                throw std::invalid_argument("DeepSeek-V4 dense TP --mmproj requires a vision-capable checkpoint");
            if (!debugEnv().execution.gpu_graphs || !debugEnv().execution.prefill_graph_buckets)
                throw std::invalid_argument("DeepSeek-V4 dense TP requires captured decode and device-counted prefill buckets");
        }
        const auto degree = static_cast<int>(bound.domain().participants.size());
        if (bound.domain().routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
            !supportsOriginalRoutedIntermediateShardDegree(model, degree, bound.isCUDA()))
            throw std::invalid_argument("DeepSeek-V4 dense TP expert partition cuts original routed Down source blocks");
        std::vector<DeviceId> devices;
        for (const auto &member : bound.domain().participants) devices.push_back(member.toLocalDeviceId());
        const auto geometry = DeepSeekV4TensorParallelGeometry::partition(original, degree);
        const auto assignment = geometry.bindParticipants(devices, profile.d_ff, profile.vocab_size);
        // Nonempty groups alone do not guarantee a legal native Wo-B column
        // cut. Ask the same source-window resolver as PMA before the visitor
        // accepts a proposal; a split codebook block is not capacity exhaustion.
        const auto schema = SchemaFactoryRegistry::getWeightShardingConfig(profile.architecture);
        std::vector<WeightShardGeometryResolver> members;
        for (const auto &part : assignment.assignments())
            members.emplace_back(profile, part.device, part.local_rank, degree, part);
        bool found_attention_shard = false;
        for (const auto &tensor : profile.tensors)
            if (isDeepSeekV4AttentionShardDimension(schema.getDimensionType(tensor.name)))
            {
                found_attention_shard = true;
                for (const auto &member : members) (void)member.resolve(tensor);
            }
        if (!found_attention_shard)
            throw std::invalid_argument("DeepSeek-V4 dense TP requires original attention source metadata");
        auto bound_assignment = bound.isCUDA() || originalSharedExpertTPGeometry(profile, mtp).has_value()
            ? bindOriginalSharedExpertTP(profile, mtp, assignment)
            : assignment;
        return {bound, bound_assignment.withPromptEmbeddingPublication(
            images ? PromptEmbeddingPeerPublication::RootedBroadcast : PromptEmbeddingPeerPublication::None)};
    }

    GPUExpertIntermediateTiling selectGPUExpertIntermediateTiling(
        const MoERoutedExpertPlacementPlan& plan, const ModelMemoryProfile& model)
    {
        // Equal source-aligned cuts preserve the original partial-sum tree when
        // an expert moves between CPU and GPU. Coarse tiles would change that tree.
        if (hasIdenticalNativeMixedTierCuts(plan, model))
            return GPUExpertIntermediateTiling::BalancedNativeK32;
        const bool stationary_cuda_qfn =
            model.flash_next.has_value() &&
            hasStationaryTensorShardTopology(plan) &&
            std::all_of(plan.domains.begin(), plan.domains.end(), [](const auto& domain) {
                return !domain.participants.empty() &&
                    std::all_of(domain.participants.begin(), domain.participants.end(),
                        [](const auto& member) { return member.toLocalDeviceId().is_cuda(); });
            });
        return qfnGPUExpertPreferredIntermediateGrain(
            (plan.usesGFX906MI50Kernels() || stationary_cuda_qfn) ? 32 : 128) == 32
            ? GPUExpertIntermediateTiling::BalancedNativeK32 : GPUExpertIntermediateTiling::Coarse128;
    }

    namespace
    {
        /**
         * @brief Preserve every validation diagnostic in one fail-closed result.
         * @param errors Complete diagnostics from the existing compiler.
         * @param operation Phase name attached to the rejection.
         * @throws std::invalid_argument when any validation failed.
         */
        void requireValid(const std::vector<std::string> &errors, std::string_view operation)
        {
            if (errors.empty()) return;
            std::string message(operation);
            for (const auto &error : errors) message += "\n  - " + error;
            throw std::invalid_argument(message);
        }

        /**
         * @brief Install one hardware-resolved overlay using shared normalization.
         * @param config Private working copy; the caller's request is never edited.
         * @param inventory Observed rank and device ownership in this namespace.
         * @param origin Explicit declaration or model-driven LocalTP synthesis.
         * @param model Original model geometry.
         * @param whole_model Whether this binds an unsplit model instead of a projected PP child.
         * @throws std::invalid_argument when binding or normalization fails.
         */
        void bindOverlay(OrchestrationConfig &config, const ClusterInventory &inventory,
                         MoEExpertOverlayPlanInstallOrigin origin,
                         const ModelMemoryProfile &model, bool whole_model)
        {
            if (!config.moe_routed_expert_plan || !config.moe_routed_expert_plan->usesExpertOverlayAuthority())
                return;
            auto bound = bindMoEExpertOverlayPlanToClusterInventory(*config.moe_routed_expert_plan, inventory,
                resolvedMoEOverlayDiagnosticPrefillTransport());
            using Compute = RoutedExpertComputePolicy;
            const auto &requested = *config.moe_routed_expert_plan;
            const auto requested_domain = std::find_if(requested.domains.begin(), requested.domains.end(),
                [&](const auto &domain) { return domain.name == requested.continuation_domain; });
            auto compute = requested_domain == requested.domains.end()
                ? Compute::Unspecified : requested_domain->routed_compute_policy;
            if (compute == Compute::Unspecified)
                compute = config.routed_expert_compute_policy;
            // Simple TP synthesis cannot author tensor-sharded residency.
            // Keep the measured policy on its original, named tier authority.
            bound->local_gpu_expert_kernel_policy = selectLocalGPUExpertKernelPolicy(
                *bound, model, inventory,
                origin == MoEExpertOverlayPlanInstallOrigin::UserDeclaredDomains &&
                    whole_model && config.pp_degree == 1 && config.cpu_layers == 0 &&
                    supportsGPUIntermediateShardMaintenance(config.moe_rebalance.mode, /*mapped_ticket=*/false),
                compute);
            const auto bound_continuation = std::find_if(bound->domains.begin(), bound->domains.end(),
                [&](const auto &domain) { return domain.name == bound->continuation_domain; });
            // Only single-tier homogeneous MI50 cohorts under TensorSharded-compatible maintenance
            // may promote Automatic -> TensorSharded; multi-tier TieredOverlay continuations
            // already froze observed_route_transport = MappedSparse for Apportioned ownership.
            const bool allow_mi50_tensor_sharded =
                bound->usesGFX906MI50Kernels() && compute == Compute::Automatic &&
                bound->domains.size() == 1 && bound->routed_tiers.size() == 1 &&
                bound_continuation != bound->domains.end() &&
                bound_continuation->supportsRoutedExpertTensorSharding() &&
                supportsGPUIntermediateShardMaintenance(config.moe_rebalance.mode, /*mapped_ticket=*/false);
            if (allow_mi50_tensor_sharded)
            {
                for (auto &domain : bound->domains)
                    if (domain.name == bound->continuation_domain)
                        domain.routed_compute_policy = Compute::TensorSharded;
                for (auto &domain : bound->dense_domains)
                    if (domain.name == bound->continuation_domain)
                        domain.routed_compute_policy = Compute::TensorSharded;
            }
            bound->gpu_expert_intermediate_tiling = selectGPUExpertIntermediateTiling(*bound, model);
            requireValid(installResolvedMoEExpertOverlayPlan(config, std::move(bound), origin),
                         "Cannot install hardware-resolved ExpertOverlay topology");
        }

        /**
         * @brief Narrow the compiler result to its model-owned overlay role.
         * @param rank_plan Rank/shard facts produced by ExecutionPlanBuilder.
         * @param overlay Bound model topology, never a requested/unresolved map.
         * @param execution Exact continuation/follower ownership for this rank.
         * @throws std::invalid_argument if role and dense-domain geometry disagree.
         */
        void applyOverlayRole(RankExecutionPlan &rank_plan,
                              const MoERoutedExpertPlacementPlan &overlay,
                              const MoEExpertOverlayExecutionPlan &execution)
        {
            // An expert-only endpoint has no ordinary local TP/PP graph. Its
            // device set is owned by the overlay execution plan, not a made-up
            // continuation shard. Preserve the existing CPU control endpoint.
            if (!execution.ownsContinuationGraph())
            {
                rank_plan.local_tp_devices.clear();
                rank_plan.local_tp_weights.clear();
                rank_plan.local_tp_backend = CollectiveBackendType::AUTO;
                rank_plan.local_pp_devices.clear();
                rank_plan.local_pp_layer_boundaries.clear();
                rank_plan.local_pp_stage_tp_info.clear();
                rank_plan.primary_device = GlobalDeviceAddress::cpu();
                rank_plan.weight_shard = {};
                return;
            }
            const auto name = overlay.effectiveBaseModelDomain();
            const auto found = std::find_if(overlay.domains.begin(), overlay.domains.end(),
                [&](const auto &domain) { return domain.name == name; });
            if (found == overlay.domains.end() || found->participants.empty())
                throw std::invalid_argument("ExpertOverlay continuation domain '" + name + "' has no participants");
            const auto &domain = *found;
            const bool cpu_global_dense_continuation =
                domain.scope == ExecutionDomainScope::GLOBAL &&
                !domain.participants.empty() &&
                std::all_of(domain.participants.begin(), domain.participants.end(),
                    [](const auto &member) { return member.isCPU(); });
            if (domain.scope == ExecutionDomainScope::NODE_LOCAL ||
                cpu_global_dense_continuation)
            {
                if (overlay.continuation_domain_spec.effectiveDensePolicy() != DenseParallelPolicy::TensorParallel)
                    throw std::invalid_argument("ExpertOverlay cross-rank continuation requires dense_policy=tensor_parallel");
                const bool participates = std::any_of(rank_plan.my_domains.begin(), rank_plan.my_domains.end(),
                    [&](const auto &member) { return member.domain_name == name; });
                if (!participates || !rank_plan.usesGlobalTP() || rank_plan.global_tp_domain_size <= 1)
                    throw std::invalid_argument("ExpertOverlay continuation rank did not retain its cross-rank dense TP domain");
                // Cross-rank NodeTP/GlobalTP already owns exact CPU affinity, shard identity and
                // collective membership. Never turn it into another LocalTP.
                rank_plan.local_pp_devices.clear();
                rank_plan.local_pp_layer_boundaries.clear();
                rank_plan.local_pp_stage_tp_info.clear();
                return;
            }
            rank_plan.local_pp_devices.clear();
            rank_plan.local_pp_layer_boundaries.clear();
            rank_plan.local_pp_stage_tp_info.clear();
            rank_plan.primary_device = domain.participants.front();
            rank_plan.local_tp_backend = domain.backend;
            rank_plan.local_tp_weights = domain.weights;
            rank_plan.weight_shard = {};
            if (domain.scope == ExecutionDomainScope::RANK_LOCAL)
            {
                rank_plan.tp_scope = TPScope::RANK_LOCAL;
                rank_plan.local_tp_devices = domain.participants;
            }
            else
            {
                rank_plan.local_tp_devices.clear();
                rank_plan.local_tp_weights.clear();
                rank_plan.tp_scope = TPScope::AUTO;
            }
        }

        /**
         * @brief Validate local stage boundaries against the compiled main model.
         * @param plan Enclosing rank plan, including its real MPI boundary roles.
         * @param model Metadata whose main interval excludes appended predictors.
         * @throws std::invalid_argument for incomplete or foreign stage geometry.
         */
        void requirePipelineGeometry(const RankExecutionPlan &plan, const PlanningModelMetadata &model)
        {
            const auto count = plan.local_pp_devices.size();
            const auto &boundaries = plan.local_pp_layer_boundaries;
            if (count < 2 || boundaries.size() != count + 1 ||
                (!plan.local_pp_stage_tp_info.empty() && plan.local_pp_stage_tp_info.size() != count) ||
                plan.first_layer < 0 || plan.last_layer >= model.mainLayerCount() ||
                boundaries.front() != plan.first_layer || boundaries.back() != plan.last_layer + 1 ||
                std::adjacent_find(boundaries.begin(), boundaries.end(), std::greater_equal<int>{}) != boundaries.end())
                throw std::invalid_argument("ExpertOverlay local pipeline requires exact ordered main-model stage boundaries");
        }

        /**
         * @brief Project one already compiled child without inventing MPI neighbors.
         * @param parent Rank authority retaining the complete authored pipeline.
         * @param scope Exact owned main interval and global component roles.
         * @param participants Inventory-resolved devices of this child alone.
         * @param weights Authored TP workshare of these participants.
         * @param backend Authored collective backend of this child.
         * @return Memory-planning view; local boundary roles are validated by the enclosing pipeline.
         */
        RankExecutionPlan projectPipelineRank(const RankExecutionPlan &parent, const FactoryPPStageConfig &scope,
            const std::vector<GlobalDeviceAddress> &participants, const std::vector<float> &weights,
            CollectiveBackendType backend)
        {
            auto stage = parent;
            stage.first_layer = scope.first_layer;
            stage.last_layer = scope.last_layer - 1;
            stage.has_embedding = scope.has_embedding;
            stage.has_lm_head = scope.has_lm_head;
            stage.primary_device = participants.front();
            stage.local_pp_devices.clear();
            stage.local_pp_layer_boundaries.clear();
            stage.local_pp_stage_tp_info.clear();
            stage.local_pp_backend = CollectiveBackendType::AUTO;
            stage.local_tp_devices = participants;
            stage.local_tp_weights = weights;
            stage.local_tp_backend = backend;
            stage.tp_scope = TPScope::RANK_LOCAL;
            stage.global_tp_domain_id.reset();
            stage.global_tp_rank_in_domain = 0;
            stage.global_tp_domain_size = 1;
            stage.my_domains.clear();
            stage.weight_shard = {};
            return stage;
        }

        /**
         * @brief Project authored routed policies through the exact compiled domain identity.
         * @param parent Original request, before its domain table is retired in the child.
         * @param rank Actual original execution rank owning this stage.
         * @param participants Exact compiler-resolved local participants.
         * @param weights Compiler-resolved workshare, without another physical owner table.
         * @param backend Native collective authority selected by the compiler.
         * @param domain_name Authored name retained by the compiled stage, empty for flat PP.
         * @return Normalizer input; omitted fields retain the existing parent/default policy.
         * @throws std::invalid_argument If a named compiled stage lost its original declaration.
         *
         * Compute resolution remains in ExecutionDomainDefinition, as used by
         * the authority normalizer. This projection only preserves authored
         * typed values before child construction erases parent topology fields.
         */
        MoEExpertOverlayAuthorityPlanRequest pipelineStageAuthorityRequest(
            const OrchestrationConfig &parent, int rank,
            const std::vector<GlobalDeviceAddress> &participants,
            const std::vector<float> &weights, CollectiveBackendType backend,
            const std::string &domain_name)
        {
            MoEExpertOverlayAuthorityPlanRequest request{
                .model_has_routed_experts = true, .world_rank = rank,
                .local_tp_participants = participants, .local_tp_weights = weights,
                .local_tp_backend = backend,
                .routed_compute_policy = parent.routed_expert_compute_policy,
                .owner_order = parent.routed_expert_owner_order,
                .residency_maintenance = parent.moe_rebalance.mode};
            if (domain_name.empty()) return request;
            const DomainDefinition *authored = nullptr;
            for (const auto &domain : parent.domain_definitions)
                if (domain.name == domain_name)
                {
                    if (authored)
                        throw std::invalid_argument("Pipeline stage has duplicate authored execution-domain identity");
                    authored = &domain;
                }
            if (!authored)
                throw std::invalid_argument("Pipeline stage lost its authored execution-domain policy");
            if (authored->routed_compute_policy != RoutedExpertComputePolicy::Unspecified)
                request.routed_compute_policy = authored->routed_compute_policy;
            if (authored->routed_phase_policy != RoutedExpertPhasePolicy::Unspecified)
                request.routed_phase_policy = authored->routed_phase_policy;
            if (authored->routed_decode_assignment_policy != RoutedExpertAssignmentPolicy::Unspecified)
                request.routed_assignment_policy.decode = authored->routed_decode_assignment_policy;
            if (authored->routed_prefill_assignment_policy != RoutedExpertAssignmentPolicy::Unspecified)
                request.routed_assignment_policy.prefill = authored->routed_prefill_assignment_policy;
            return request;
        }

        /**
         * @brief Retire parent placement selectors before binding a child authority.
         * @param parent Immutable serving policy and authored pipeline intent.
         * @param participants Actual child participants, never a topology selector.
         * @param weights Child TP workshare, preserved in participant order.
         * @param backend Exact collective backend selected by the parent compiler.
         * @return Private child configuration retaining model, MTP and cache policy.
         */
        OrchestrationConfig projectPipelineConfig(const OrchestrationConfig &parent,
            const std::vector<GlobalDeviceAddress> &participants, const std::vector<float> &weights,
            CollectiveBackendType backend)
        {
            auto stage = parent;
            stage.device_mode = DeviceAssignmentMode::AUTO;
            stage.device_for_this_rank.reset();
            stage.device_for_this_rank_numa_explicit = false;
            stage.cpu_global_tp_all_local = false;
            stage.device_map.clear();
            stage.device_map_numa_explicit.clear();
            stage.domain_definitions.clear();
            stage.pp_stage_definitions.clear();
            stage.topology_string.clear();
            stage.topology_file_path.clear();
            stage.topology_tree.reset();
            stage.pp_degree = 1;
            stage.cpu_layers = 0;
            stage.cpu_layers_first = false;
            stage.tp_local_degree = 1;
            stage.tp_global_degree = 1;
            stage.tp_degree = static_cast<int>(participants.size());
            stage.tp_scope = TPScope::RANK_LOCAL;
            stage.tp_devices = participants;
            stage.tp_weights = weights;
            stage.default_backend = backend;
            return stage;
        }
    }

    ResolvedRankOrchestration::ResolvedRankOrchestration(
        OrchestrationConfig config, RankExecutionPlan rank_plan,
        std::optional<MoEExpertOverlayExecutionPlan> overlay_execution,
        MoEExpertOverlayAuthorityPlanDisposition origin)
        : config_(std::move(config)), rank_plan_(std::move(rank_plan)),
          overlay_execution_(std::move(overlay_execution)), overlay_origin_(origin) {}

    /**
     * @return Whether the authored sidecar placement is the replicated one DSpark runs.
     * @details `auto` is the CLI default and resolves to replicated-per-participant
     * for every non-QFN domain (ExecutionPlanBuilder), so it is accepted here;
     * only an explicit tensor-parallel request is rejected. The resolvers clear
     * `config.mtp` afterwards, so the value never reaches the plan builder.
     */
    static bool dsparkSidecarDenseReplicated(MTPSidecarDensePolicy policy) noexcept
    {
        return policy == MTPSidecarDensePolicy::Automatic || policy == MTPSidecarDensePolicy::ReplicatedPerParticipant;
    }

    /** @return "embedded nextn drafter" and the like, as used in every message about it. */
    static std::string drafterLabel(const DrafterPlanningPair &pair)
    {
        return std::string(drafterOriginName(pair.origin)) + ' ' + std::string(drafterMethodName(pair.method)) + " drafter";
    }

    bool ResolvedRankOrchestration::speculationRequired(const OrchestrationConfig &config, const PlanningModelMetadata &model)
    {
        const auto &pair = model.drafterPair();
        return pair && config.mtp_activation_policy != MTPActivationPolicy::Disabled &&
            (config.mtp_activation_policy == MTPActivationPolicy::Enabled || config.mtp.enabled ||
             pair->origin == DrafterOrigin::External);
    }

    /**
     * @return The cost-curve source for this placement, or None.
     * @details CPU uses its static baseline (with optional runtime calibration). Any single CUDA card or homogeneous
     * local CUDA tensor-parallel group calibrates its exact affine step cost ledger once at runtime startup on the live
     * GPU(s), model weights, and quantization, without hardcoding per-GPU cost curves.
     */
    static deepseek4::SpeculativeCostCurve speculativeCostCurve(const OrchestrationConfig &config, const DrafterPlanningPair &,
        deepseek4::SpeculativePlacement placement, const RankInventory &leader)
    {
        using Curve = deepseek4::SpeculativeCostCurve;
        const auto findCuda = [&](int ordinal) -> const DeviceInfo * {
            const auto found = std::ranges::find_if(leader.gpus, [&](const DeviceInfo &gpu) {
                return gpu.type == DeviceType::CUDA && gpu.local_device_id == ordinal; });
            return found != leader.gpus.end() ? &*found : nullptr;
        };
        if (placement == deepseek4::SpeculativePlacement::WholeDevice)
        {
            if (config.device_for_this_rank->device_type == DeviceType::CPU) return Curve::CPU;
            if (config.device_for_this_rank->device_type == DeviceType::CUDA)
                return findCuda(config.device_for_this_rank->device_ordinal) ? Curve::RuntimeCalibrated : Curve::None;
            return Curve::None;
        }
        if (placement != deepseek4::SpeculativePlacement::LocalCUDATensorParallel) return Curve::None;
        const auto &cards = config.moe_routed_expert_plan->domains.front().participants;
        if (cards.empty()) return Curve::None;
        const auto *first = findCuda(cards.front().device_ordinal);
        if (!first) return Curve::None;
        const bool homogeneous = std::ranges::all_of(cards, [&](const auto &card) {
            const auto *gpu = findCuda(card.device_ordinal);
            return gpu && gpu->compute_capability_major == first->compute_capability_major &&
                gpu->compute_capability_minor == first->compute_capability_minor &&
                gpu->compute_units == first->compute_units;
        });
        return homogeneous ? Curve::RuntimeCalibrated : Curve::None;
    }

    // The reasons are the same for a required and an automatic request; only
    // their effect differs.
    std::optional<std::string> ResolvedRankOrchestration::speculationUnsupported(
        const OrchestrationConfig &config, const PlanningModelMetadata &model, int worldSize, const RankInventory &leader)
    {
        if (!model.drafterPair()) throw std::logic_error("Speculation support was asked of a model without a drafter");
        const auto &pair = *model.drafterPair();
        const auto capabilities = modelCapabilitiesOf(model.memoryProfile().architecture);
        if (config.planning_mode == OrchestrationPlanningMode::Automatic)
            return "its placement is not resolved yet";
        const auto placement = deepseek4::speculativePlacement(config, worldSize);
        const bool mixed = placement == deepseek4::SpeculativePlacement::CUDATensorParallelWithCPUExperts;
        const bool sharded = mixed || placement == deepseek4::SpeculativePlacement::LocalCUDATensorParallel;
        const std::string supported = "it runs on one CPU NUMA node, one CUDA card, or two CUDA cards of one rank that share every layer, with or without one CPU expert shard per card; ";
        if (placement == deepseek4::SpeculativePlacement::Unsupported) return supported + "this placement is none of these";
        const auto backend = sharded ? DeviceType::CUDA : config.device_for_this_rank->device_type;
        const auto &admitted = pair.method == DrafterMethod::DSparkBlock ? capabilities.dspark : capabilities.nextn;
        if (!admitted.admits(backend)) return std::string(capabilities.drafter_message);
        std::size_t cards = sharded ? 0 : (backend == DeviceType::CUDA ? 1 : 0);
        if (sharded)
        {
            const auto &plan = *config.moe_routed_expert_plan;
            cards = std::ranges::find(plan.domains, plan.continuation_domain, &RoutedExpertDomain::name)->participants.size();
            if (std::cmp_not_equal(cards, capabilities.drafter_cuda_tensor_parallel_members))
                return supported + "it has not been qualified on " + std::to_string(cards) + " cards";
            if (mixed && !capabilities.drafter_cuda_cpu_experts) return supported + "CPU expert shards have not been qualified";
            if (mixed && config.serve_mode) return "a server with experts on CPUs does not draft yet";
        }
        else if (backend == DeviceType::CUDA && !capabilities.drafter_cuda_single_device)
            return supported + "it has not been qualified on one card";
        if (backend == DeviceType::CUDA && !pair.cudaContext)
            return "its dense matrices must be Q8_0 or BF16 on CUDA; export the drafter with --dense q8_0 or without --dense";
        if (backend == DeviceType::CUDA && !config.use_mmap) return "CUDA loads it from the mapped model file; remove --no-mmap";
        // Paged GPU serving opens one multi-seat session over 1 CUDA card or a CUDA TP group while keeping each graph's batch size at one.
        const bool paged_gpu_serving = config.servesRequests() &&
            (placement == deepseek4::SpeculativePlacement::LocalCUDATensorParallel ||
             (placement == deepseek4::SpeculativePlacement::WholeDevice && backend == DeviceType::CUDA)) &&
            gpuServingRefusal({.serving = true, .cuda_cards = static_cast<int>(cards), .drafter = true,
                .block_drafter = pair.method == DrafterMethod::DSparkBlock || pair.method == DrafterMethod::LearnedNextN,
                .architecture = model.memoryProfile().architecture}).empty();
        if (!paged_gpu_serving && (config.batch_size != 1 || config.mtp.max_request_batch != 1))
            return "it serves one request at a time";
        // Cards that each hold a shard of every expert have no other place for one, so the default of dynamic maintenance has nothing to do there.
        const bool stationary = config.moe_rebalance.mode == MoERebalanceRuntimeMode::Dynamic &&
            placement == deepseek4::SpeculativePlacement::LocalCUDATensorParallel && deepseek4::shardsEveryExpertOnce(config);
        if (sharded && !stationary && config.moe_rebalance.mode != MoERebalanceRuntimeMode::Off)
            return "its experts must stay in place; add --moe-residency-maintenance off";
        if (config.prefix_cache.enabled && config.prefix_cache.storage_mode != PrefixCacheStorageMode::Ram &&
            config.prefix_cache.storage_mode != PrefixCacheStorageMode::Tiered)
            return "its prefix cache requires RAM or tiered storage";
        if (config.mtp.terminal_head_policy != MTPTerminalHeadPolicy::Automatic &&
            config.mtp.terminal_head_policy != MTPTerminalHeadPolicy::MirroredFullVocabulary)
            return "it verifies with the whole-vocabulary target head";
        if (!dsparkSidecarDenseReplicated(config.mtp.sidecar_dense_policy)) return "its drafter is not tensor parallel";
        if (config.mtp.depth_policy.mode != MTPDepthPolicyMode::Fixed && config.mtp.depth_policy.mode != MTPDepthPolicyMode::Dynamic)
            return "its depth policy is fixed or dynamic";
        if (config.mtp.depth_policy.mode == MTPDepthPolicyMode::Dynamic && !deepseek4::hasSpeculativeTransactionPrice(
                pair.method, speculativeCostCurve(config, pair, placement, leader)))
            return "adaptive depth has no measured cost on this placement; add --mtp-depth-policy fixed";
        return std::nullopt;
    }

    /**
     * @brief Resolve speculation once: off, or one method, source and width family.
     * @param config Rank configuration; the recurrent MTP projection is cleared because the plan replaces it.
     * @param model Metadata with the authenticated descriptor of the one drafter source.
     * @param worldSize Execution ranks of the placement.
     * @param leader Observed devices of the rank that owns the dense layers.
     * @param note Receives what became of the drafter; the caller decides whether to print it.
     * @return The plan, or nullptr when speculation is off.
     * @throws std::invalid_argument If speculation is required (`--mtp`, `--mtp-model` or
     *         enabled configuration) but unsupported, or if an authored width is invalid.
     * @details An embedded drafter without a request is used wherever it is supported.
     * Elsewhere the target runs as if no drafter were packed, and the note says why.
     */
    static std::shared_ptr<const deepseek4::SpeculativePlan> resolveSpeculation(
        OrchestrationConfig &config, const PlanningModelMetadata &model, int worldSize, const RankInventory &leader,
        std::optional<ResolvedRankOrchestration::SpeculationNote> &note)
    {
        const auto &pair = *model.drafterPair();
        const auto authored = config.mtp;
        const std::string drafter = drafterLabel(pair);
        if (config.mtp_activation_policy == MTPActivationPolicy::Disabled)
        {
            if (authored.graph_capacity_draft_tokens != 0)
                throw std::invalid_argument("DeepSeek V4: --no-mtp cannot retain speculative graph capacity");
            config.mtp = {};
            return nullptr;
        }
        if (const auto reason = ResolvedRankOrchestration::speculationUnsupported(config, model, worldSize, leader))
        {
            if (ResolvedRankOrchestration::speculationRequired(config, model)) throw std::invalid_argument("DeepSeek V4: cannot use the " + drafter + ": " + *reason);
            note = {false, "running without speculation. The " + drafter + " is not used: " + *reason +
                ". --no-mtp silences this message; --mtp makes it an error"};
            config.mtp = {};
            config.mtp_activation_policy = MTPActivationPolicy::Disabled;
            return nullptr;
        }
        // An unsharded continuation owns every expert, and a stationary cohort a shard of each; there is no placement to maintain.
        config.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
        const bool fixed = authored.depth_policy.mode == MTPDepthPolicyMode::Fixed;
        const int limit = static_cast<int>(pair.proposalLimit);
        // DSpark computes its whole block at once. Each NextN proposal costs a
        // forward of its own, whether or not it is verified later, so its automatic cap stays at a few steps. On two
        // Hopper cards the third step costs more than it gains: after two accepted proposals only about 40 percent of the third are.
        const auto placement = deepseek4::speculativePlacement(config, worldSize);
        const auto costs = speculativeCostCurve(config, pair, placement, leader);
        const int steps = placement == deepseek4::SpeculativePlacement::LocalCUDATensorParallel ? 2 : 3;
        const int automatic = std::min({pair.method == DrafterMethod::DSparkBlock ? limit : std::min(limit, steps),
            static_cast<int>(pair.window) - 1, config.max_seq_len - 1});
        const int proposals = fixed ? authored.draft_tokens
            : authored.depth_policy.max_depth > 0 ? authored.depth_policy.max_depth
            : authored.graph_capacity_draft_tokens > 0 ? std::min(automatic, authored.graph_capacity_draft_tokens) : automatic;
        auto plan = deepseek4::SpeculativePlan::admit({.method = pair.method, .origin = pair.origin,
            .context = config.max_seq_len, .draftContext = static_cast<int>(pair.contextLimit), .proposalLimit = limit,
            .blockRows = static_cast<int>(pair.blockRows), .window = static_cast<int>(pair.window), .proposals = proposals,
            .retained = std::max(proposals, authored.graph_capacity_draft_tokens),
            .depth = fixed ? deepseek4::SpeculativeDepthPolicy::Fixed : deepseek4::SpeculativeDepthPolicy::ConfidenceCost,
            .costs = costs,
            .verification = authored.verify_mode});
        // Clear only the recurrent-layer capacity projection. The plan remains
        // active in the rank, and all weight, cache and factory quotes use it.
        config.mtp = {};
        note = {true, "speculative decoding with the " + drafter + ", " + (fixed ? "fixed depth " : "at most ") +
            std::to_string(proposals) + " draft tokens per step"};
        return std::make_shared<const deepseek4::SpeculativePlan>(std::move(plan));
    }

    ResolvedRankOrchestration ResolvedRankOrchestration::resolve(
        const OrchestrationConfig &requested, const PlanningModelMetadata &model,
        const ClusterInventory &inventory, IExecutionPlanBuilder &builder, int rank,
        OrdinaryTerminalProjectionCapacity terminal_projection)
    {
        if (inventory.world_size <= 0 || inventory.ranks.size() != static_cast<size_t>(inventory.world_size) ||
            rank < 0 || rank >= inventory.world_size)
            throw std::invalid_argument("Rank orchestration requires exact inventory membership");
        // Compilation may inspect any peer while resolving a domain. Validate
        // the complete rank namespace, not merely the current rank's record.
        for (int peer = 0; peer < inventory.world_size; ++peer)
            if (inventory.ranks[peer].rank != peer)
                throw std::invalid_argument("Rank orchestration requires exact inventory membership");

        auto config = requested;
        std::shared_ptr<const deepseek4::SpeculativePlan> speculation;
        std::optional<SpeculationNote> speculation_note;
        if (model.drafterPair())
            speculation = resolveSpeculation(config, model, inventory.world_size, inventory.ranks.front(), speculation_note);
        else
            resolveMTPStartupPolicy(config, model.memoryProfile());
        resolveModelCollectiveStartupPolicy(config, model.memoryProfile(), !inventory.hasAnyGPU());
        const auto geometry = model.executionModelConfig();
        bindOverlay(config, inventory, MoEExpertOverlayPlanInstallOrigin::UserDeclaredDomains,
            model.memoryProfile(), true);
        requireValid(builder.validateConfig(config, geometry, inventory), "Configuration validation failed");
        auto rank_plan = builder.buildPlanForRank(config, geometry, inventory, rank);
        // Install authored output demand before immutable child rank projections.
        rank_plan.runtime.ordinary_terminal_projection = terminal_projection;
        const bool overlay_routed_model =
            model.memoryProfile().expert_count > 0 &&
            model.memoryProfile().architecture != "nemochonk";
        if (overlay_routed_model && requiresNamedDomainGlobalGraph(config))
        {
            if (config.moe_routed_expert_plan)
                throw std::invalid_argument("MoE pipeline stages cannot inherit a model-wide expert authority");
            auto *compiler = dynamic_cast<ExecutionPlanBuilder *>(&builder);
            if (!compiler)
                throw std::invalid_argument("Cross-rank MoE pipeline requires its original topology compiler");
            auto global = compiler->buildGlobalPPTopology(config, geometry, inventory);
            requireValid(global.validate(), "Global MoE pipeline topology validation failed");
            if (std::any_of(global.stages.begin(), global.stages.end(), [](const auto &stage) {
                    return stage.inner_mode == InnerParallelism::LOCAL_PP ||
                        (stage.is_global_tp && (stage.per_rank_devices.empty() ||
                            std::any_of(stage.per_rank_devices.begin(),stage.per_rank_devices.end(),
                                [](const auto& device){return !device.isCPU();})));
                }))
                throw std::invalid_argument("MoE prepared global stages require original rank-local devices or a real cross-rank CPU domain");
            config.mtp.depth_defaults_profile = rank_plan.runtime.mtp.depth_defaults_profile;
            config.mtp.sidecar_dense_policy = rank_plan.runtime.mtp.sidecar_dense_policy;
            config.mtp.terminal_head_policy = rank_plan.runtime.mtp.terminal_head_policy;
            if (rank_plan.runtime.routed_expert_compute_policy == RoutedExpertComputePolicy::Automatic)
                rank_plan.runtime.routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;
            const auto actions = GlobalPPRankPlanBuilder::build(global, rank);
            ResolvedRankOrchestration result(config, rank_plan, std::nullopt,
                MoEExpertOverlayAuthorityPlanDisposition::SynthesizedPipeline);
            result.global_pipeline_ = global;
            result.speculation_note_ = speculation_note;
            for (const auto *action : actions.executeStages())
            {
                const auto original_stage=std::find_if(global.stages.begin(),global.stages.end(),
                    [&](const auto& stage){return stage.stage_id==action->stage_id;});
                if(original_stage==global.stages.end() || action->inner_mode==InnerParallelism::LOCAL_PP)
                    throw std::invalid_argument("MoE pipeline lost its original compiled stage");
                const auto& participants=action->is_global_tp?original_stage->per_rank_devices:action->devices;
                const auto& weights=action->is_global_tp?original_stage->tp_weights:action->tp_weights;
                if(participants.empty()) throw std::invalid_argument("MoE pipeline has no original stage participants");
                const FactoryPPStageConfig scope{
                    .first_layer = action->first_layer, .last_layer = action->last_layer + 1,
                    .has_embedding = action->has_embedding, .has_lm_head = action->has_lm_head,
                    .generation_domain = DeviceGenerationExecutionDomain::HostedBoundary};
                auto stage_config = projectPipelineConfig(config, participants, weights, action->backend);
                auto stage_rank = projectPipelineRank(rank_plan, scope, participants, weights, action->backend);
                auto authority_request=pipelineStageAuthorityRequest(config, rank, participants, weights,
                    action->backend,action->domain_name);
                std::optional<ExecutionDomainDefinition> cpu_domain;
                if(action->is_global_tp) {
                    if(original_stage->participating_ranks.size()!=participants.size() ||
                        action->tp_domain_size!=static_cast<int>(participants.size()) ||
                        action->tp_rank_in_domain<0 || action->tp_rank_in_domain>=action->tp_domain_size ||
                        original_stage->participating_ranks[action->tp_rank_in_domain]!=rank)
                        throw std::invalid_argument("CPU pipeline changed its original MPI domain membership");
                    int node=-1;
                    for(std::size_t i=0;i<participants.size();++i) {
                        const int owner=original_stage->participating_ranks[i];
                        if(owner<0 || owner>=inventory.world_size || !participants[i].isCPU())
                            throw std::invalid_argument("CPU pipeline has a foreign original domain rank");
                        const auto& observed=inventory.ranks.at(owner);
                        if(observed.rank!=owner || participants[i].hostname!=observed.hostname ||
                            participants[i].numa_node!=observed.cpu.numa_node || observed.cpu.numa_node<0 ||
                            (node>=0 && observed.node_id!=node))
                            throw std::invalid_argument("CPU pipeline requires its actual original node-local CPU NUMA owners");
                        node=observed.node_id;
                    }
                    cpu_domain.emplace();
                    cpu_domain->name=action->domain_name;
                    cpu_domain->scope=ExecutionDomainScope::NODE_LOCAL;
                    cpu_domain->participants=participants;
                    cpu_domain->weights=weights;
                    cpu_domain->backend=action->backend;
                    cpu_domain->ranks=original_stage->participating_ranks;
                    const auto original=std::find_if(rank_plan.my_domains.begin(),rank_plan.my_domains.end(),
                        [&](const auto& domain){return domain.domain_name==action->domain_name;});
                    if(original==rank_plan.my_domains.end() || original->my_index_in_domain!=action->tp_rank_in_domain)
                        throw std::invalid_argument("CPU pipeline lost its original compiled TP participation");
                    stage_rank.primary_device=action->device;
                    stage_rank.local_tp_devices.clear();stage_rank.local_tp_weights.clear();
                    stage_rank.global_tp_domain_id=original->domain_id;
                    stage_rank.global_tp_rank_in_domain=action->tp_rank_in_domain;
                    stage_rank.global_tp_domain_size=action->tp_domain_size;
                    stage_rank.weight_shard=action->weight_shard;
                    stage_rank.my_domains={*original};stage_rank.tp_scope=TPScope::NODE_LOCAL;
                    stage_config.tp_devices.clear();stage_config.tp_weights.clear();
                    stage_config.tp_scope=TPScope::NODE_LOCAL;
                    stage_config.tp_global_degree=action->tp_domain_size;
                    authority_request.has_cross_rank_tensor_parallel=true;
                }
                // These are stage-local memory claims. Only the retained
                // GlobalPPRankPlan owns inter-rank MPI edges and executes them.
                stage_rank.prev_rank.reset();
                stage_rank.next_rank.reset();
                stage_config.moe_routed_expert_plan = cpu_domain
                    ? normalizeMoEExpertOverlayPipelineStagePlan(authority_request,scope,*cpu_domain)
                    : normalizeMoEExpertOverlayPipelineStagePlan(authority_request,scope);
                // Child runtime consumes the normalized stage policy, including
                // an explicit domain override of the parent scalar setting.
                stage_config.routed_expert_compute_policy =
                    stage_config.moe_routed_expert_plan->domains.front().routed_compute_policy;
                bindOverlay(stage_config, inventory, MoEExpertOverlayPlanInstallOrigin::SynthesizedSimpleTP,
                    model.memoryProfile(), false);
                auto execution = resolveMoEExpertOverlayExecutionPlan(stage_config.moe_routed_expert_plan,
                    {.current_world_rank = rank, .world_size = inventory.world_size});
                applyOverlayRole(stage_rank, *stage_config.moe_routed_expert_plan, execution);
                stage_rank.runtime.routed_expert_compute_policy = stage_config.routed_expert_compute_policy;
                result.pipeline_stages_.push_back(ResolvedMoEPipelineStage(scope, std::move(stage_config),
                    std::move(stage_rank), std::move(execution), action->stage_id));
            }
            if (result.pipeline_stages_.empty())
                throw std::invalid_argument("MoE global pipeline rank owns no declared executable stage");
            return result;
        }
        if (overlay_routed_model && rank_plan.usesLocalPP())
        {
            if (rank_plan.usesGlobalTP() || rank_plan.usesPipelineParallel() || config.moe_routed_expert_plan)
                throw std::invalid_argument("Local MoE pipeline stages cannot inherit a cross-rank or model-wide expert authority");
            requireValid(rank_plan.validate(), "Pipeline plan validation failed");
            requirePipelineGeometry(rank_plan, model);
            config.mtp.depth_defaults_profile = rank_plan.runtime.mtp.depth_defaults_profile;
            config.mtp.sidecar_dense_policy = rank_plan.runtime.mtp.sidecar_dense_policy;
            config.mtp.terminal_head_policy = rank_plan.runtime.mtp.terminal_head_policy;
            // The parent only coordinates stages. Retain Automatic as authored
            // configuration intent so resolving the result again derives the
            // same per-stage policies; runnable child policies are all concrete.
            if (rank_plan.runtime.routed_expert_compute_policy == RoutedExpertComputePolicy::Automatic)
                rank_plan.runtime.routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;
            ResolvedRankOrchestration result(config, rank_plan, std::nullopt,
                MoEExpertOverlayAuthorityPlanDisposition::SynthesizedPipeline);
            for (size_t index = 0; index < rank_plan.local_pp_devices.size(); ++index)
            {
                const FactoryPPStageConfig scope{
                    .first_layer = rank_plan.local_pp_layer_boundaries[index],
                    .last_layer = rank_plan.local_pp_layer_boundaries[index + 1],
                    .has_embedding = rank_plan.has_embedding && index == 0,
                    .has_lm_head = rank_plan.has_lm_head && index + 1 == rank_plan.local_pp_devices.size(),
                    .generation_domain = declaredRankDeviceGenerationDomain(rank_plan)};
                const auto child = rank_plan.local_pp_stage_tp_info.empty()
                    ? RankExecutionPlan::LocalPPStageTPInfo{} : rank_plan.local_pp_stage_tp_info[index];
                const auto participants = child.devices.empty()
                    ? std::vector<GlobalDeviceAddress>{rank_plan.local_pp_devices[index]} : child.devices;
                if (participants.front() != rank_plan.local_pp_devices[index])
                    throw std::invalid_argument("ExpertOverlay pipeline primary device differs from its child TP participants");
                auto stage_config = projectPipelineConfig(config, participants, child.tp_weights, child.tp_backend);
                auto stage_rank = projectPipelineRank(rank_plan, scope, participants, child.tp_weights, child.tp_backend);
                stage_config.moe_routed_expert_plan = normalizeMoEExpertOverlayPipelineStagePlan(
                    pipelineStageAuthorityRequest(config, rank, participants,
                        child.tp_weights, child.tp_backend, child.domain_name), scope);
                // The normalized stage domain is the one concrete policy
                // authority. Parent scalar intent may explicitly differ and
                // must not leak into child runtime/graph preparation.
                stage_config.routed_expert_compute_policy =
                    stage_config.moe_routed_expert_plan->domains.front().routed_compute_policy;
                bindOverlay(stage_config, inventory, MoEExpertOverlayPlanInstallOrigin::SynthesizedSimpleTP,
                    model.memoryProfile(), false);
                auto execution = resolveMoEExpertOverlayExecutionPlan(stage_config.moe_routed_expert_plan,
                    {.current_world_rank = rank, .world_size = inventory.world_size});
                applyOverlayRole(stage_rank, *stage_config.moe_routed_expert_plan, execution);
                stage_rank.runtime.routed_expert_compute_policy = stage_config.routed_expert_compute_policy;
                // RankExecutionPlan::validate() describes an entire MPI rank:
                // no previous peer implies embedding ownership. A local stage
                // instead has the checked parent boundary, never a fake peer.
                result.pipeline_stages_.push_back(ResolvedMoEPipelineStage(scope, std::move(stage_config),
                    std::move(stage_rank), std::move(execution), static_cast<int>(index)));
            }
            return result;
        }
        const auto authority = normalizeMoEExpertOverlayAuthorityPlan({
            .requested_plan = config.moe_routed_expert_plan,
            .model_has_routed_experts = overlay_routed_model,
            .world_rank = rank,
            .local_tp_participants = rank_plan.local_tp_devices,
            .local_tp_weights = rank_plan.local_tp_weights,
            .local_tp_backend = rank_plan.local_tp_backend,
            .has_cross_rank_tensor_parallel = rank_plan.usesGlobalTP(),
            .has_pipeline_parallel = rank_plan.usesLocalPP() || rank_plan.usesPipelineParallel(),
            .routed_compute_policy = config.routed_expert_compute_policy,
            .owner_order = config.routed_expert_owner_order,
            .residency_maintenance = config.moe_rebalance.mode,
        });
        config.moe_routed_expert_plan = authority.plan;
        if (authority.synthesized())
        {
            // Synthesis changes the declarative domain inventory. Recompile
            // once before sealing; no consumer may retain the preliminary view.
            bindOverlay(config, inventory, MoEExpertOverlayPlanInstallOrigin::SynthesizedSimpleTP,
                model.memoryProfile(), true);
            requireValid(builder.validateConfig(config, geometry, inventory), "Implicit ExpertOverlay validation failed");
            rank_plan = builder.buildPlanForRank(config, geometry, inventory, rank);
            rank_plan.runtime.ordinary_terminal_projection = terminal_projection;
        }
        else if (config.routed_expert_compute_policy == RoutedExpertComputePolicy::Automatic)
        {
            // Without an overlay there is no multi-participant expert domain.
            // Seal single-device/dense execution before returning a runnable
            // plan; Automatic is admission intent, never runtime state.
            config.routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;
            rank_plan.runtime.routed_expert_compute_policy = config.routed_expert_compute_policy;
        }
        config.mtp.depth_defaults_profile = rank_plan.runtime.mtp.depth_defaults_profile;
        config.mtp.sidecar_dense_policy = rank_plan.runtime.mtp.sidecar_dense_policy;
        config.mtp.terminal_head_policy = rank_plan.runtime.mtp.terminal_head_policy;
        std::optional<MoEExpertOverlayExecutionPlan> overlay_execution;
        if (config.moe_routed_expert_plan && config.moe_routed_expert_plan->usesExpertOverlayAuthority())
        {
            overlay_execution.emplace(resolveMoEExpertOverlayExecutionPlan(config.moe_routed_expert_plan,
                MoEExpertOverlayExecutionPlanResolverOptions{.current_world_rank = rank, .world_size = inventory.world_size}));
            applyOverlayRole(rank_plan, *config.moe_routed_expert_plan, *overlay_execution);
        }
        // Only the final compiled continuation roster may own these intervals.
        // Both candidate PMA quotes and runtime source preparation borrow this
        // same immutable value, after simple MoE TP has normalized to overlay.
        const auto &profile = model.memoryProfile();
        const auto *overlay = config.moe_routed_expert_plan.get();
        // If the GPUs of this rank hold the whole model together, experts included, a server opens one session over them.
        if (overlay && config.servesRequests() && inventory.world_size == 1 && rank_plan.usesLocalTP() && !rank_plan.usesLocalPP() && !rank_plan.usesGlobalTP() &&
            overlay->routed_tiers.size() == 1 && overlay->domains.size() == 1 &&
            std::ranges::all_of(rank_plan.local_tp_devices, [](const auto &device) { return device.toLocalDeviceId().is_cuda(); }))
        {
            auto &runtime = rank_plan.runtime;
            runtime.gpu_serving_group_refusal = gpuServingRefusal({.serving = true, .cuda_cards = static_cast<int>(rank_plan.local_tp_devices.size()),
                .mtp = retainsMTPGraphCapacity(runtime.mtp), .drafter = static_cast<bool>(speculation),
                .block_drafter = speculation && (speculation->method() == DrafterMethod::DSparkBlock || speculation->method() == DrafterMethod::LearnedNextN),
                .architecture = profile.architecture});
            if (runtime.gpu_serving_group_refusal.empty()) runtime.gpu_serving_group_seats = std::exchange(runtime.batch_size, 1);
        }
        // With CPU experts only a server has a session. benchmark and oneshot keep the generation loop for one request.
        // Other models have no such session. They must pass here unchanged, because one exception ends the automatic search.
        else if (const auto mapped = profile.deepseek_v4 && overlay && config.serve_mode ? deepseek4::MappedShardDomain::bind(*overlay) : std::nullopt)
        {
            auto &runtime = rank_plan.runtime;
            runtime.gpu_serving_group_refusal = gpuServingRefusal({.serving = true, .cuda_cards = static_cast<int>(mapped->continuation.participants.size()),
                .mtp = retainsMTPGraphCapacity(runtime.mtp), .drafter = static_cast<bool>(speculation), .cpu_experts = true,
                .images = !config.mmproj_path.empty(), .architecture = profile.architecture});
            if (runtime.gpu_serving_group_refusal.empty() && runtime.batch_size > kMostGPUServingSeatsWithCPUExperts)
                runtime.gpu_serving_group_refusal = "a session with CPU experts runs at most " + std::to_string(kMostGPUServingSeatsWithCPUExperts) +
                    " requests together (--parallel " + std::to_string(runtime.batch_size) + ")";
            if (!runtime.gpu_serving_group_refusal.empty()) throw std::invalid_argument("Serving is refused: " + runtime.gpu_serving_group_refusal);
            runtime.overlay_serving_seats = std::exchange(runtime.batch_size, 1);
            if (mapped->continuation.owner_rank == rank) runtime.gpu_serving_group_seats = runtime.overlay_serving_seats;
        }
        if (profile.deepseek_v4 && rank_plan.usesLocalTP() && overlay && usesNativeSharedExpertTP(overlay))
        {
            // Other declared expert policies do not acquire a dense assignment;
            // topology admission rejects them instead of reinterpreting them.
            auto [bound, assignment] = deepseek4::DenseTPAdmission::bind(*overlay, model, config,
                rank_plan.runtime.batch_size, rank_plan.runtime.mtp);
            if (!bound.isCUDA() || rank_plan.local_tp_backend != CollectiveBackendType::NCCL || rank_plan.usesGlobalTP() ||
                rank_plan.usesLocalPP() || rank_plan.usesPipelineParallel() || rank_plan.first_layer != 0 ||
                (rank_plan.last_layer >= 0 && rank_plan.last_layer != profile.mainLayerCount() - 1) ||
                bound.domain().owner_rank != rank || bound.domain().participants != rank_plan.local_tp_devices)
                throw std::invalid_argument("DeepSeek-V4 dense TP requires the complete original CUDA continuation roster");
            // The tower is charged on, and loaded by, the first original member.
            if (!config.mmproj_path.empty() && rank_plan.primary_device != rank_plan.local_tp_devices.front())
                throw std::invalid_argument("DeepSeek-V4 dense TP image tower must own the first original continuation member");
            rank_plan.runtime.retained_local_tp_assignment = std::make_shared<const TensorParallelConfig>(std::move(assignment));
        }
        else if (profile.deepseek_v4 && rank_plan.usesGlobalTP() && overlay &&
                 rank_plan.primary_device.isCPU() &&
                 (!overlay_execution || overlay_execution->ownsContinuationGraph()) &&
                 overlay->continuation_domain_spec.effectiveDensePolicy() == DenseParallelPolicy::TensorParallel)
        {
            auto [bound, assignment] = deepseek4::DenseTPAdmission::bind(*overlay, model, config,
                rank_plan.runtime.batch_size, rank_plan.runtime.mtp);
            if (!bound.isCPU() || rank_plan.usesLocalTP() || rank_plan.usesLocalPP() || rank_plan.usesPipelineParallel() ||
                rank_plan.first_layer != 0 ||
                (rank_plan.last_layer >= 0 && rank_plan.last_layer != profile.mainLayerCount() - 1) ||
                static_cast<int>(bound.domain().participants.size()) != rank_plan.global_tp_domain_size ||
                rank_plan.global_tp_rank_in_domain < 0 ||
                rank_plan.global_tp_rank_in_domain >= static_cast<int>(bound.domain().world_ranks.size()) ||
                bound.domain().world_ranks[static_cast<std::size_t>(rank_plan.global_tp_rank_in_domain)] != rank)
                throw std::invalid_argument("DeepSeek-V4 CPU dense TP requires the complete original multi-rank CPU continuation roster");
            rank_plan.runtime.retained_local_tp_assignment = std::make_shared<const TensorParallelConfig>(std::move(assignment));
        }
        if (speculation) rank_plan.speculative_target_rows = speculation->comparisons() + 1;
        // An expert-only rank follows the target's rows; the drafter belongs to the continuation.
        if (speculation && overlay_execution && !overlay_execution->ownsContinuationGraph()) speculation.reset();
        if (speculation)
        {
            const bool sharded = rank_plan.usesLocalTP();
            if (rank_plan.usesGlobalTP() || rank_plan.usesPipelineParallel() || rank_plan.usesLocalPP() ||
                !rank_plan.has_embedding || !rank_plan.has_lm_head ||
                (sharded ? !overlay_execution || !rank_plan.runtime.retained_local_tp_assignment ||
                               rank_plan.primary_device.device_type != DeviceType::CUDA
                         : overlay_execution || !config.device_for_this_rank ||
                               rank_plan.primary_device.device_type != config.device_for_this_rank->device_type))
                throw std::logic_error("DeepSeek-V4 speculation lost its original continuation");
        }
        rank_plan.speculation = std::move(speculation);
        requireValid(rank_plan.validate(), "Plan validation failed");
        ResolvedRankOrchestration result(std::move(config), std::move(rank_plan),
                                         std::move(overlay_execution), authority.disposition);
        result.speculation_note_ = std::move(speculation_note);
        return result;
    }

    std::string ResolvedRankOrchestration::serveRefusal(const PlanningModelMetadata &model) const
    {
        const auto &runtime = rank_plan_.runtime;
        if (!config_.serve_mode || runtime.gpu_serving_group_seats > 0 || runtime.overlay_serving_seats > 0) return {};
        const auto *overlay = config_.moe_routed_expert_plan.get();
        // An expert-only rank gives the reason of the devices that compute the dense layers.
        auto owner = rank_plan_.primary_device;
        if (overlay)
            if (const auto domain = std::ranges::find(overlay->domains, overlay->continuation_domain, &RoutedExpertDomain::name);
                domain != overlay->domains.end() && !domain->participants.empty())
                owner = domain->participants.front();
        const auto device = owner.toLocalDeviceId();
        const std::string &architecture = model.memoryProfile().architecture;
        const bool block_drafter = rank_plan_.speculation && (rank_plan_.speculation->method() == DrafterMethod::DSparkBlock ||
            rank_plan_.speculation->method() == DrafterMethod::LearnedNextN);
        std::string reason = runtime.gpu_serving_group_refusal;
        if (reason.empty() && overlay)
        {
            reason = "a server needs one CUDA expert tier that holds every expert, or CUDA cards that share every expert with one CPU shard for each card; "
                "this placement has " + std::to_string(overlay->routed_tiers.size()) + " expert tier(s) in " + std::to_string(overlay->domains.size()) + " domain(s)";
        }
        else if (reason.empty())
        {
            const bool whole = device.is_cuda() && pipeline_stages_.empty() && !global_pipeline_ && !rank_plan_.usesGlobalTP() &&
                !rank_plan_.usesLocalTP() && !rank_plan_.usesLocalPP() && !rank_plan_.usesPipelineParallel();
            reason = gpuServingRefusal({.serving = true, .cuda_cards = whole ? 1 : 0, .mtp = retainsMTPGraphCapacity(runtime.mtp),
                .drafter = static_cast<bool>(rank_plan_.speculation), .block_drafter = block_drafter, .architecture = architecture});
            if (reason.empty()) return {};
        }
        if (auto refusal = oneAtATimeGPUServingRefusal(architecture, device.is_gpu(), device.is_cuda(), reason); !refusal.empty())
            return refusal;
        return oneAtATimeGPUDrafterRefusal(block_drafter && device.is_gpu(), reason);
    }
}

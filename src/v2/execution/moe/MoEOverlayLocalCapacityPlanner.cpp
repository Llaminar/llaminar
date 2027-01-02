/**
 * @file MoEOverlayLocalCapacityPlanner.cpp
 * @brief Rank-local fixed-memory BOM implementation for ExpertOverlay.
 *
 * This implementation mirrors OrchestrationRunner's production memory roles
 * while setting every routed-expert selection to zero. The resulting bytes
 * are therefore the immutable base of the global capacity inequality; exact
 * codebook-specific live and shadow expert bytes are added only by
 * MoEOverlayCapacityResolver. Pipeline groups share one fixed-owner assembly:
 * process archive backing is counted once and parent transfer endpoints remain
 * explicit even after each child has its own expert topology. Generation
 * domains and parent roles remain admission inputs through child projection.
 *
 * Ordinary single-domain native QFN TP shares original consumer declarations
 * with weight construction; separately retained dense/overlay families keep
 * their explicit full-bank demand and never recover from a selected-mode error.
 * CPU serial storage declarations survive admission and runtime projection.
 *
 * Local and global pipeline stages share the original rank-owned prepared
 * source and PMA handoff. Global topology remains immutable metadata; remote
 * execution, activation transport and model-context reuse are not impersonated.
 */
#include "planning/PlanningMemoryQuoteReuse.h"
#include "planning/WorkspaceMemoryEstimator.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "execution/local_execution/graph/PreparedFollowerCaptureTerminals.h"

#include "planning/PlanningObservedResource.h"
#include "MoEOverlayLocalCapacityPlanner.h"
#include "planning/ImmutableRowTableDescription.h"
#include "MoEIntermediateShardStaticGraphAdmission.h"
#include "MoEIntermediateShardArenaGeometry.h"
#include "models/deepseek4/DeepSeekV4GroupedRoutedSource.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchange.h"
#include "MoEOverlayActivationBatchResources.h"
#include "transfer/TransferEngine.h"
#include "models/deepseek4/DeepSeekV4ResidentAdmission.h"
#include "models/deepseek4/DeepSeekV4TensorParallelGeometry.h"
#include "models/deepseek4/DeepSeekV4MappedWidths.h"
#include "models/ModelCapabilities.h"
#include "MoEOverlayPhysicalLaneDemand.h"
#include "ExpertTierGpuPeerTransferLane.h"
#include "DeviceMoEOverlayEpochArena.h"
#include "loaders/NativeWeightLoadStaging.h"
#include "backends/NativeContextPreparation.h"
#include "utils/DebugEnv.h"
#include "planning/RankMemoryPlanInputs.h"
#include "planning/RankHardwareOwnership.h"
#include "planning/ResolvedRankOrchestration.h"
#include "planning/TensorParallelSourceDeclaration.h"
#include "MoEOverlayCPUServiceMeasurement.h"
#include "backends/RetainedParticipantGraphExecutable.h"
#include "MoEOverlayNoPeerResidency.h"
#include "collective/LocalTPCollectiveInventory.h"
#include "collective/DeviceCountedAllGather.h"
#include "collective/NativeCPUCollectiveProgram.h"
#include "collective/backends/ShmemSpinBackend.h"
#include "MoEExpertOwnerMap.h"
#include "MoEOverlayDeviceControllerTopology.h"

#include "planning/ActivationBufferSizing.h"
#include "planning/CapturedGraphMemoryEstimator.h"
#include "planning/MemoryPlanner.h"
#include "memory/CPUSerialExpertStorageLayout.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "planning/WeightMemoryEstimator.h"
#include "planning/WorkspaceMemoryEstimator.h"
#include "config/BackendSelector.h"
#include "utils/Logger.h"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Resolve an exact resource observation, preserving an exhausted device.
         * @param inventory Rank-owned discovery or live admission observation.
         * @param device Physical endpoint to price.
         * @return Total and currently available bytes; zero available is legitimate.
         * @throws std::invalid_argument for absent or inconsistent physical geometry.
         */
        [[nodiscard]] std::pair<std::size_t, std::size_t> inventoryMemory(
            const RankInventory &inventory,
            DeviceId device)
        {
            if (device.is_cpu())
            {
                const std::size_t total_bytes =
                    inventory.cpu.memory_bytes > 0
                        ? inventory.cpu.memory_bytes
                        : inventory.cpu_memory_bytes;
                if (total_bytes == 0)
                {
                    throw std::invalid_argument(
                        "ExpertOverlay CPU capacity inventory reports zero memory");
                }
                if (inventory.cpu.free_memory_bytes > total_bytes)
                {
                    throw std::invalid_argument(
                        "ExpertOverlay CPU available-memory observation exceeds physical capacity");
                }
                return {total_bytes, inventory.cpu.free_memory_bytes};
            }
            if (!device.is_gpu())
            {
                throw std::invalid_argument(
                    "ExpertOverlay local capacity requires CPU, CUDA, or ROCm resources");
            }
            const auto found = std::find_if(
                inventory.gpus.begin(), inventory.gpus.end(),
                [&](const auto &gpu)
                {
                    return gpu.type == device.type &&
                           gpu.local_device_id == device.ordinal;
                });
            if (found == inventory.gpus.end() ||
                found->memory_bytes == 0 ||
                found->free_memory_bytes > found->memory_bytes)
            {
                throw std::invalid_argument(
                    "ExpertOverlay rank inventory has no positive memory record for " +
                    device.toString());
            }
            return {found->memory_bytes, found->free_memory_bytes};
        }

        /** @return Canonical admission capacity after applying the explicit user ceiling. */
        [[nodiscard]] std::size_t usableMemory(
            std::size_t inventory_available,
            DeviceId device,
            const MoEOverlayLocalCapacityPlannerInput &input)
        {
            const auto &limit = device.is_cpu()
                                    ? input.max_cpu_memory_bytes
                                    : input.max_gpu_memory_bytes;
            return PhysicalMemoryAuthority::admissionCapacity(inventory_available, limit);
        }

        /** @brief Bind compute width and architecture to the same original inventory entry. */
        const DeviceInfo &inventoryGPU(const RankInventory &inventory, DeviceId device)
        {
            const auto found = std::find_if(
                inventory.gpus.begin(), inventory.gpus.end(),
                [&](const auto &gpu)
                {
                    return gpu.type == device.type &&
                           gpu.local_device_id == device.ordinal;
                });
            if (found == inventory.gpus.end())
            {
                throw std::invalid_argument(
                    "ExpertOverlay inventory has no compute geometry for " +
                    device.toString());
            }
            return *found;
        }

        /** @brief Return the rank's admitted CPU workers or the GPU's physical SM/CU count. */
        [[nodiscard]] int inventoryComputeUnits(const RankInventory &inventory, DeviceId device)
        {
            return device.is_cpu() ? inventory.cpuWorkerThreads() : inventoryGPU(inventory, device).compute_units;
        }

        [[nodiscard]] bool containsDevice(
            const std::vector<DevicePlanConfig> &configs,
            DeviceId device)
        {
            return std::any_of(
                configs.begin(), configs.end(), [&](const auto &config)
                { return config.device == device; });
        }
    } // namespace

    MoEOverlayCapturedGraphPlan
    resolveMoEOverlayCapturedGraphPlan(
        int model_layer_count,
        MoEOverlayAuthorityExecutionKind authority_execution,
        std::size_t model_graph_identity_count,
        std::size_t model_graph_topology_variant_count,
        std::size_t auxiliary_executable_count,
        std::size_t bounded_helper_executable_count)
    {
        if (model_layer_count <= 0)
        {
            throw std::invalid_argument(
                "ExpertOverlay captured graph inventory requires positive model layers");
        }
        if (authority_execution ==
            MoEOverlayAuthorityExecutionKind::Unresolved)
        {
            throw std::invalid_argument(
                "ExpertOverlay captured graph inventory requires a frozen authority topology");
        }

        std::size_t compilation_units_per_model_graph =
            model_graph_identity_count == 0u ? 0u : 1u;
        if ((model_graph_identity_count == 0u) !=
            (model_graph_topology_variant_count == 0u))
        {
            throw std::invalid_argument(
                "ExpertOverlay captured graph inventory requires topology variants exactly when model graphs are retained");
        }
        if (model_graph_identity_count != 0u &&
            authority_execution ==
                MoEOverlayAuthorityExecutionKind::HostResident)
        {
            const std::size_t layers =
                static_cast<std::size_t>(model_layer_count);
            if (layers == std::numeric_limits<std::size_t>::max())
            {
                throw std::overflow_error(
                    "ExpertOverlay captured graph segment count overflows size_t");
            }
            compilation_units_per_model_graph = layers + 1u;
        }

        return {
            .resident_executables = {
                .model_graph_identity_count = model_graph_identity_count,
                .model_graph_topology_variant_count =
                    model_graph_topology_variant_count,
                .auxiliary_executable_count = auxiliary_executable_count,
                .bounded_helper_executable_count = bounded_helper_executable_count,
            },
            .compilation = {
                .model_graph_identity_count = model_graph_identity_count,
                .model_graph_topology_variant_count =
                    model_graph_topology_variant_count,
                .compilation_units_per_model_graph =
                    compilation_units_per_model_graph,
            },
        };
    }

    void installMoEOverlayRuntimeGPUCapacityObservation(
        RankInventory &inventory,
        DeviceId device,
        std::size_t total_bytes,
        std::size_t free_bytes)
    {
        if (!device.is_gpu())
        {
            throw std::invalid_argument(
                "ExpertOverlay runtime capacity observation requires a CUDA or ROCm device");
        }
        if (total_bytes == 0 || free_bytes == 0 || free_bytes > total_bytes)
        {
            throw std::invalid_argument(
                "ExpertOverlay runtime capacity observation has invalid memory geometry for " +
                device.toString());
        }

        const auto found = std::find_if(
            inventory.gpus.begin(), inventory.gpus.end(),
            [&](const DeviceInfo &gpu)
            {
                return gpu.type == device.type &&
                       gpu.local_device_id == device.ordinal;
            });
        if (found == inventory.gpus.end())
        {
            throw std::invalid_argument(
                "ExpertOverlay runtime capacity observation names a device absent from rank " +
                std::to_string(inventory.rank) + ": " + device.toString());
        }

        /*
         * Replace both values as one observation. Mixing discovery-time total
         * memory with runtime free memory would make percentage reserves and
         * the final fit equation describe different allocator generations.
         */
        found->memory_bytes = total_bytes;
        found->free_memory_bytes = free_bytes;
    }

    std::string MoEOverlayLocalCapacityPlanner::physicalResourceId(
        int world_rank,
        DeviceId device)
    {
        if (world_rank < 0 || !device.is_valid())
        {
            throw std::invalid_argument(
                "ExpertOverlay physical resource identity requires a bound rank and device");
        }
        // DeviceId::toString intentionally renders every CPU as "CPU" for
        // logs. Distributed budget identities must retain its exact NUMA
        // ordinal, just like the typed rank/device allocator join key.
        return "overlay-rank=" + std::to_string(world_rank) +
               ";device=" + device.toString() +
               (device.is_cpu() ? ":" + std::to_string(device.ordinal) : "");
    }

    std::vector<MoEOverlayContinuationShard>
    MoEOverlayLocalCapacityPlanner::continuationShards(
        const RankExecutionPlan &rank_plan,
        OverlayRankExecutionKind execution_kind)
    {
        std::vector<MoEOverlayContinuationShard> shards;
        if (execution_kind !=
                OverlayRankExecutionKind::ContinuationAuthority &&
            execution_kind !=
                OverlayRankExecutionKind::ContinuationPeer)
            return shards;

        const auto append = [&shards](
            DeviceId device,
            int shard_index,
            int total_shards,
            int first_layer,
            int last_layer)
        {
            shards.push_back({
                .device = device,
                .shard_index = shard_index,
                .total_shards = total_shards,
                .first_layer = first_layer,
                .last_layer = last_layer,
            });
        };

        if (rank_plan.usesLocalPP())
        {
            const auto &devices = rank_plan.local_pp_devices;
            const auto &boundaries =
                rank_plan.local_pp_layer_boundaries;
            const auto &stage_tp = rank_plan.local_pp_stage_tp_info;
            if (boundaries.size() != devices.size() + 1u)
            {
                throw std::invalid_argument(
                    "ExpertOverlay LocalPP continuation has incomplete layer boundaries");
            }
            for (std::size_t stage = 0; stage < devices.size(); ++stage)
            {
                const int first_layer = boundaries[stage];
                const int last_layer = boundaries[stage + 1] - 1;
                if (stage < stage_tp.size() &&
                    stage_tp[stage].devices.size() > 1u)
                {
                    const int degree = static_cast<int>(
                        stage_tp[stage].devices.size());
                    for (int shard = 0; shard < degree; ++shard)
                    {
                        append(
                            stage_tp[stage]
                                .devices[static_cast<std::size_t>(shard)]
                                .toLocalDeviceId(),
                            shard,
                            degree,
                            first_layer,
                            last_layer);
                    }
                }
                else
                {
                    append(
                        devices[stage].toLocalDeviceId(),
                        0,
                        1,
                        first_layer,
                        last_layer);
                }
            }
            return shards;
        }

        if (rank_plan.usesLocalTP())
        {
            const int degree = static_cast<int>(
                rank_plan.local_tp_devices.size());
            for (int shard = 0; shard < degree; ++shard)
            {
                append(
                    rank_plan.local_tp_devices[
                        static_cast<std::size_t>(shard)]
                        .toLocalDeviceId(),
                    shard,
                    degree,
                    rank_plan.first_layer,
                    rank_plan.last_layer);
            }
            return shards;
        }

        append(
            rank_plan.primary_device.toLocalDeviceId(),
            rank_plan.weight_shard.shard_index,
            rank_plan.weight_shard.total_shards,
            rank_plan.first_layer,
            rank_plan.last_layer);
        return shards;
    }

    namespace
    {
        /** @brief Cold immutable declaration only; the existing runner owns the one real domain/context. */
        struct CPUJointFixedDeclaration {
            NativeCPUCollectiveProgram program;
            std::shared_ptr<const MoEExpertShardCohort> cohort;
            std::optional<size_t> member;
        };
        /** @brief Resolve original native source before quotas, never through a whole-owner map.
         * All retained layer classes must share the same physical serial H/localF
         * and original membership. Exact per-layer source authority stays with
         * preparation/registry leases rather than this allocation declaration.
         */
        std::optional<CPUJointFixedDeclaration> cpuJointFixedDeclaration(
            const MoEOverlayLocalCapacityPlannerInput& input) {
            const auto& plan=*input.overlay_plan;
            if(!MoEExpertOwnerMap::usesCPUJointFragments(plan))return std::nullopt;
            const RoutedExpertDomain* joint=nullptr;int ordinal=-1;
            for(size_t d=0;d<plan.domains.size();++d) {
                const auto& domain=plan.domains[d];
                if(domain.routed_compute_policy!=RoutedExpertComputePolicy::TensorSharded || domain.participants.size()<=1 ||
                   std::none_of(plan.routed_tiers.begin(),plan.routed_tiers.end(),[&](const auto& tier){return tier.domain==domain.name;}) ||
                   std::none_of(domain.participants.begin(),domain.participants.end(),[](const auto& address){return address.isCPU();}))continue;
                if(joint)throw std::invalid_argument("CPU joint first execution requires one original CPU shard domain/context");
                if((domain.scope!=ExecutionDomainScope::NODE_LOCAL && domain.scope!=ExecutionDomainScope::GLOBAL) ||
                   (domain.participants.size()<2 || domain.participants.size()>static_cast<size_t>(std::numeric_limits<int>::max())) ||
                   domain.world_ranks.size()!=domain.participants.size() ||
                   !std::all_of(domain.participants.begin(),domain.participants.end(),[](const auto& address){return address.isCPU();}))
                    throw std::invalid_argument("CPU joint fixed geometry requires original bound NODE_LOCAL or GLOBAL CPU membership");
                if(d>size_t(std::numeric_limits<int>::max()))throw std::overflow_error("CPU joint original domain ordinal exceeds native identity");
                joint=&domain;ordinal=static_cast<int>(d);
            }
            if(!joint)return std::nullopt;
            if(!input.cluster_inventory || input.original_expert_manifest.empty())
                throw std::invalid_argument("CPU joint fixed geometry requires original source manifest and cluster membership before quotas");
            const bool requires_pipeline_program =
                input.rank_plan->usesLocalPP() || input.rank_plan->usesPipelineParallel() ||
                !input.original_cpu_pipeline_programs.empty();
            if(joint->name==plan.continuation_domain && !input.original_cpu_stage_program)
            {
                if (requires_pipeline_program)
                    throw std::invalid_argument("CPU joint continuation requires its original admitted CPU pipeline stage program");
                if (!input.rank_plan->usesGlobalTP())
                    throw std::invalid_argument("Single-stage CPU joint continuation requires global TP ownership");
            }
            std::vector<MoEExpertShardCohort::Participant> members;
            for(const auto& declared:MoEExpertOwnerMap::declaredParticipants(plan,{.reject_tensor_sharded_domains=false}))
                if(declared.domain_name==joint->name) {
                    if(!declared.world_rank_known || declared.domain_participant_index!=static_cast<int>(members.size()))
                        throw std::invalid_argument("CPU joint fixed geometry lost original participant order/rank");
                    members.push_back({declared.participant_id,declared.world_rank,declared.address});
                }
            if(members.size()!=joint->participants.size())
                throw std::invalid_argument("CPU joint first execution requires one original routed tier for its source cohort");
            for(size_t i=0;i<members.size();++i) {
                const auto& actual=input.cluster_inventory->getRank(members[i].world_rank);
                if(actual.rank!=members[i].world_rank || (actual.cpu.type!=DeviceType::CPU || actual.cpu.local_device_id!=0) ||
                   (actual.cpu.numa_node>=0 && actual.cpu.numa_node!=members[i].address.numa_node))
                    throw std::invalid_argument("CPU joint fixed geometry differs from original rank/NUMA inventory");
                if(joint->scope==ExecutionDomainScope::NODE_LOCAL &&
                   input.cluster_inventory->connectionBetweenRanks(members.front().world_rank,members[i].world_rank).locality()==RankConnectionLocality::CrossNode)
                    throw std::invalid_argument("CPU joint NODE_LOCAL cohort crosses original physical node membership");
            }
            std::set<int> expected;
            for(int i=0;i<input.graph_family.main_layer_count;++i)expected.insert(input.graph_family.first_model_layer+i);
            expected.insert(input.graph_family.mtp_source_layers.begin(),input.graph_family.mtp_source_layers.end());
            std::vector<MoEOverlayLayerWeightManifest> retained;
            for(const auto& layer:input.original_expert_manifest)if(expected.contains(layer.layer_idx))retained.push_back(layer);
            if(retained.size()!=expected.size())throw std::invalid_argument("CPU joint fixed geometry omitted/duplicated original retained source layers");
            const auto& profile=*input.model_profile;
            auto cohort=CPUJointExpertRouteStorageLayout::checkedSerialCohort(retained,
                {.experts=profile.expert_count,.model_columns=profile.d_model,.intermediate_columns=profile.expert_feed_forward_length},
                members, joint->scope==ExecutionDomainScope::GLOBAL);
            std::vector<NativeCPUCollectiveProgram::Participant> native_members;
            std::optional<size_t> local;
            for(size_t i=0;i<members.size();++i) {
                native_members.push_back({members[i].world_rank,members[i].address});
                if(members[i].world_rank==input.rank_plan->rank)local=i;
            }
            auto program=NativeCPUCollectiveProgram::forBoundExpertShardDomain(
                ordinal,joint->backend,native_members);
            if(input.original_cpu_stage_program) {
                const auto& original=input.original_cpu_stage_program->nativeProgram();
                if(original.backend()!=program.backend() || original.participants().size()!=native_members.size() ||
                    !std::equal(native_members.begin(),native_members.end(),original.participants().begin()) ||
                    !input.rank_plan->usesGlobalTP() ||
                    input.original_cpu_stage_program->scope().first_layer!=input.rank_plan->first_layer ||
                    input.original_cpu_stage_program->scope().last_layer!=input.rank_plan->last_layer+1)
                    throw std::invalid_argument("CPU pipeline fixed source changed its original stage collective program");
                program=original;
            }
            return CPUJointFixedDeclaration{std::move(program),std::move(cohort),local};
        }

        /** @brief Distinct stage owners awaiting the shared MemoryPlanner transaction. */
        struct PreparedLocalCapacity
        {
            std::vector<DevicePlanConfig> device_inputs;
            std::set<DeviceId> resource_devices;
            std::set<DeviceId> endpoint_devices;
            MoEOverlayActivationChannelPlan activation_channel_plan;
            std::optional<CPUJointFixedDeclaration> cpu_joint;
        };

        /**
         * @brief Translate immutable stage policy into exact fixed allocation owners.
         * @param input Complete stage policy and source metadata.
         * @param transfer Parent-authenticated local pipeline edges, absent outside PP.
         * @param fixed_ple_pipeline Original storage/reader topology for the explicit fixed PP policy.
         * @return Device inputs and non-graph owners without a fit decision.
         */
        PreparedLocalCapacity prepareFixedOwners(
            const MoEOverlayLocalCapacityPlannerInput &input,
            const std::optional<PipelineStageTransferMemory> &transfer,
            const std::shared_ptr<const ImmutableFixedHeadPipelineProjection>& fixed_ple_pipeline)
        {
            if (!input.model_profile || !input.rank_plan ||
                !input.overlay_plan || !input.rank_inventory)
            {
                throw std::invalid_argument(
                    "ExpertOverlay local capacity planner requires model, rank, topology, and inventory authorities");
            }
            const auto &profile = *input.model_profile;
            const auto &rank_plan = *input.rank_plan;
            const auto &overlay_plan = *input.overlay_plan;
            const auto &inventory = *input.rank_inventory;
            const auto &family = input.graph_family;
            // Preserve original routed sidecars even when the source's published
            // block_count describes main layers only. The profile is the sole
            // authority for the ordinary-inline versus separate-source contract.
            const int main_layers = profile.mainLayerCount();
            const int total_layers = profile.totalLayerCount();
            if (!family.valid() || family.first_model_layer != overlay_plan.first_model_layer ||
                family.first_model_layer >= main_layers ||
                family.routedLayerCapacity() > total_layers - family.first_model_layer)
                throw std::invalid_argument("ExpertOverlay fixed memory requires its exact retained routed graph interval");
            // Match the storage-policy projection: a singleton stage cannot
            // move an expert, so it has no transaction-demand bank. This is
            // admission geometry only; runtime still seals complete residency.
            // Every movable host authority retains its exact evidence owner.
            const bool needs_host_demand =
                overlay_plan.authority_execution == MoEOverlayAuthorityExecutionKind::HostResident &&
                rank_plan.runtime.moe_rebalance.mode == MoERebalanceRuntimeMode::Dynamic &&
                !MoEOverlayNoPeerResidency::hasNoPeerTopology(overlay_plan);
            if (needs_host_demand != input.host_demand_memory.has_value())
                throw std::invalid_argument(
                    "ExpertOverlay host Dynamic capacity requires exactly its routing-evidence BOM; other authorities must not allocate a host mirror");
            if (input.host_demand_memory &&
                (input.host_demand_memory->geometry().num_layers != family.routedLayerCapacity() ||
                 input.host_demand_memory->geometry().num_experts != profile.expert_count ||
                 input.host_demand_memory->geometry().top_k != profile.expert_used_count))
                throw std::invalid_argument("ExpertOverlay routing-evidence BOM differs from model router geometry");
            if (profile.n_layers <= 0 || profile.expert_count <= 0 ||
                rank_plan.rank < 0 || inventory.rank != rank_plan.rank)
            {
                throw std::invalid_argument(
                    "ExpertOverlay local capacity planner received invalid model/rank geometry");
            }
            if (!input.captured_graph_plan.valid())
            {
                throw std::invalid_argument(
                    "ExpertOverlay local capacity planner requires one consistent captured-graph compile/residency plan");
            }
            if (retainsMTPGraphCapacity(rank_plan.runtime.mtp) &&
                input.resident_graph_rows > 0 &&
                input.resident_graph_rows <
                    resolveMTPRetainedTargetQueryRows(rank_plan.runtime.mtp))
            {
                throw std::invalid_argument(
                    "ExpertOverlay resident graph rows cannot hold the configured MTP verification ceiling: resident=" +
                    std::to_string(input.resident_graph_rows) +
                    " required=" + std::to_string(
                        resolveMTPRetainedTargetQueryRows(
                            rank_plan.runtime.mtp)));
            }

            auto cpu_joint=cpuJointFixedDeclaration(input);
            if(cpu_joint && !input.original_cpu_stage_program && (transfer || rank_plan.usesLocalPP() || rank_plan.usesPipelineParallel()))
                throw std::invalid_argument("CPU joint pipeline execution has no original shared context handoff; ordinary PP is unchanged");
            const auto bound =
                MoEOverlayCapacityAdmission::boundParticipants(overlay_plan);
            const auto continuation_shards =
                MoEOverlayLocalCapacityPlanner::continuationShards(rank_plan, input.rank_execution_kind);
            DeviceGenerationDomainDeclaration actual_generation;
            switch (input.generation_domain)
            {
            case DeviceGenerationExecutionDomain::HostedBoundary:
                actual_generation.requireHostedBoundary();
                break;
            case DeviceGenerationExecutionDomain::NativeDomain:
                break;
            default:
                throw std::invalid_argument("ExpertOverlay fixed memory has an unknown generation domain");
            }
            if (input.generation_parent_role != MTPGenerationParentRole::Controller &&
                input.generation_parent_role != MTPGenerationParentRole::PipelineFollower)
                throw std::invalid_argument("ExpertOverlay fixed memory has an unknown generation parent owner");
            for (const auto &participant : bound) actual_generation.observe(participant.device.type);
            for (const auto &shard : continuation_shards) actual_generation.observe(shard.device.type);
            if (actual_generation.domain() != input.generation_domain)
                throw std::invalid_argument("ExpertOverlay fixed memory underdeclares its mixed generation boundary");
            // Every native consumer shares this input's captured graph plan.
            // Check uniformity before a common inventory is converted to bytes.
            std::optional<MTPVerifierGraphFamily> gpu_family;
            const auto authenticateFamily = [&](DeviceId device)
            {
                if (!device.is_gpu()) return;
                const auto family = resolveMTPVerifierGraphFamily(mtpVerifierExecutionRole(
                    declaredDeviceGenerationExecutionPolicy(device.type, input.generation_domain)));
                if (gpu_family && *gpu_family != family)
                    throw std::invalid_argument("ExpertOverlay fixed memory has nonuniform GPU verifier owners");
                gpu_family = family;
            };
            for (const auto &participant : bound) authenticateFamily(participant.device);
            for (const auto &shard : continuation_shards) authenticateFamily(shard.device);
            if (!continuation_shards.empty() &&
                (rank_plan.first_layer != family.first_model_layer ||
                 rank_plan.last_layer != family.first_model_layer + family.main_layer_count - 1))
                throw std::invalid_argument("ExpertOverlay continuation memory interval differs from its retained main graph");
            const std::size_t local_gpu_graph_owners = static_cast<std::size_t>(
                std::count_if(continuation_shards.begin(), continuation_shards.end(),
                    [](const MoEOverlayContinuationShard &shard)
                    { return shard.device.is_gpu(); }));
            /* Rank locality, not tier priority, determines whether the retained
             * graph needs a cross-rank activation channel. Keep this predicate in
             * the channel planner so capacity admission and runtime preflight
             * cannot silently classify a same-tier peer differently. */
            const bool has_remote_activation_participant =
                MoEOverlayActivationChannelPlanner::requiresActivationChannels(
                    overlay_plan);
            MoEOverlayActivationChannelPlan activation_channel_plan;
            if (has_remote_activation_participant)
            {
                if (!input.cluster_inventory ||
                    input.activation_channel_row_capacity <= 0 ||
                    input.activation_graph_family_count == 0u)
                {
                    throw std::invalid_argument(
                        "Distributed ExpertOverlay capacity requires the complete activation-channel topology and graph geometry");
                }
                activation_channel_plan =
                    MoEOverlayActivationChannelPlanner::plan({
                        .placement_plan = &overlay_plan,
                        .cluster_inventory = input.cluster_inventory,
                        .row_capacity = static_cast<std::size_t>(
                            input.activation_channel_row_capacity),
                        .d_model = profile.d_model,
                        .top_k = profile.expert_used_count,
                        .graph_family_count =
                            input.activation_graph_family_count,
                        .original_native_slots = input.original_native_slots,
                    });
            }
            std::set<DeviceId> endpoint_devices;
            std::map<DeviceId, int> endpoint_participant_counts;
            for (const auto &participant : bound)
            {
                if (participant.world_rank == rank_plan.rank)
                {
                    endpoint_devices.insert(participant.device);
                    auto &count = endpoint_participant_counts[participant.device];
                    if (count == std::numeric_limits<int>::max())
                    {
                        throw std::overflow_error(
                            "ExpertOverlay local participant count exceeds int");
                    }
                    ++count;
                }
            }
            std::set<DeviceId> resource_devices = endpoint_devices;
            if (input.require_host_memory_authority || needs_host_demand || cpu_joint || !input.original_cpu_pipeline_programs.empty())
                resource_devices.insert(DeviceId::cpu());
            for (const auto &charge : activation_channel_plan.staging_charges)
            {
                if (charge.world_rank == rank_plan.rank)
                    resource_devices.insert(charge.device);
            }

            const std::vector<int> no_routed_experts(
                // Entries stay global-source indexed, including source48. Every
                // routed parent receives an explicit zero residency in this fixed
                // contribution; quotas charge its experts in the same PMA later.
                static_cast<std::size_t>(total_layers), 0);
            const DenseParallelPolicy continuation_dense_policy =
                overlay_plan.continuation_domain_spec.effectiveDensePolicy();
            const bool continuation_uses_dense_tp =
                denseParallelPolicyEnablesTP(continuation_dense_policy);
            std::vector<DevicePlanConfig> configs;
            // One immutable route authority is shared by all continuation shards.
            std::shared_ptr<const DeviceCountedAllGatherTopology> projection_topology;
            const auto makeConfig = [&](
                DeviceId device,
                int shard_index,
                int total_shards,
                DeviceExecutionMemoryRole role)
            {
                const auto [total_bytes, available_bytes] =
                    inventoryMemory(inventory, device);
                DevicePlanConfig config;
                config.native_ordering_events=input.native_ordering_events;
                config.native_graph_objects=input.native_graph_objects;
                config.native_pipeline_maintenance_budget = input.native_pipeline_maintenance_budget && device.is_gpu() &&
                    role == DeviceExecutionMemoryRole::ContinuationGraph;
                config.world_rank = rank_plan.rank;
                config.device = device;
                // Concrete attention policy is resolved once after this input is fully authored.
                config.qfn_hc_up_activation = profile.flash_next
                    ? debugEnv().gemm.qfn_hc_up_activation
                    : QuantizedActivationOperandPrecision::SingleQ8;
                config.qfn_gdn_output_activation = profile.flash_next
                    ? debugEnv().gemm.qfn_gdn_output_activation
                    : QuantizedActivationOperandPrecision::SingleQ8;
                config.qfn_fa_output_activation = profile.flash_next
                    ? debugEnv().gemm.qfn_fa_output_activation
                    : QuantizedActivationOperandPrecision::SingleQ8;
                config.qfn_gdn_qkv_activation = profile.flash_next
                    ? debugEnv().gemm.qfn_gdn_qkv_activation
                    : QuantizedActivationOperandPrecision::SingleQ8;
                config.device_total_bytes = total_bytes;
                {
                    const auto observed = withObservedBacking(
                        {.world_rank = rank_plan.rank, .device = device, .total_bytes = total_bytes,
                         .admission_available_bytes = available_bytes}, inventory);
                    config.device_memory_backing = observed.backing;
                    config.device_pool_available_bytes = observed.pool_available_bytes;
                }
                config.device_free_bytes = usableMemory(
                    available_bytes, device, input);
                if (device.is_gpu())
                {
                    if (!input.gpu_weight_load.has_value() ||
                        input.gpu_weight_load->maximum_source_bytes == 0)
                    {
                        throw std::invalid_argument(
                            "ExpertOverlay GPU capacity requires a complete model-specific weight-load contract for " +
                            device.toString());
                    }
                    /*
                     * The zero-persistent-weight bill isolates the two transient
                     * components. Persistent dense and expert weights are charged
                     * by MemoryPlanner and the global quota resolver respectively;
                     * charging them here would double-count them.
                     */
                    const auto load_geometry =
                        resolveGPUWeightLoadMemoryGeometry(
                        input.gpu_weight_load->maximum_source_bytes,
                        input.gpu_weight_load->policy);
                    config.weight_load_staging = {
                        .device_bytes = load_geometry.staging_bytes,
                        .host_bytes = load_geometry.host_staging_bytes,
                    };
                    config.ordinary_weight_load_geometry = load_geometry;
                }
                if (device.is_cpu())
                {
                    config.device_compute_units = inventory.cpuWorkerThreads();
                    config.cpu_execution = inventory.cpu_execution;
                }
                else
                {
                    const auto &gpu = inventoryGPU(inventory, device);
                    config.device_compute_units = gpu.compute_units;
                    if (profile.deepseek_v4 && device.is_cuda() && total_shards > 1)
                        config.observed_cuda = ObservedCUDAArchitecture{device,
                            gpu.compute_capability_major, gpu.compute_capability_minor, gpu.compute_units};
                }
                // Overlay pricing needs exact dispatch geometry, including for a
                // remote original rank whose architecture is supplied above.
                config.runtime_device_policy_available = device.is_gpu();
                if (device.is_gpu())
                {
                    config.graph_snapshot_memory =
                        input.graph_snapshot_memory;
                    if (config.graph_snapshot_memory.valid())
                    {
                        const auto &mtp = rank_plan.runtime.mtp;
                        const auto family = resolveMTPVerifierGraphFamily(mtpVerifierExecutionRole(
                            declaredDeviceGenerationExecutionPolicy(device.type, input.generation_domain)));
                        const auto query_programs = profile.sparseQueryProgramCount();
                        const MTPGraphOwnerPlan graph_owners(mtp, family, input.generation_parent_role, query_programs);
                        const auto arenas = ServingSnapshotArenaInventory::ordinary(
                            true, graph_owners.retainsGraphCapacity(), graph_owners.sidecarGraphSlots(),
                            graph_owners.retainsGraphCapacity() ? graph_owners.requestCapacity() : 0u, query_programs);
                        // PreparedInactive retains both lean and diagnostic executables,
                        // but lean graphs contain no snapshot arena. One frozen
                        // diagnostic namespace owns the role populations above.
                        config.graph_snapshot_memory.serving_arenas = arenas;
                        config.graph_snapshot_memory.retained_main_forward_arena_count = arenas.mainOwners();
                        config.graph_snapshot_memory.retained_forward_arena_count = arenas.allOwners();
                    }
                    if (config.graph_snapshot_memory.effective_kv)
                    {
                        // Segments import into retained forward parents. Charge
                        // those independent identities, never every segment or
                        // rank ticket, plus the separately retained sidecars.
                        config.graph_snapshot_memory.effective_kv->retained_arena_count =
                            config.graph_snapshot_memory.retained_forward_arena_count;
                    }
                }
                config.shard_index = shard_index;
                config.total_shards = total_shards;
                config.first_layer = rank_plan.first_layer;
                config.last_layer = rank_plan.last_layer;
                config.owns_embedding =
                    role == DeviceExecutionMemoryRole::ContinuationGraph &&
                    rank_plan.has_embedding;
                config.batch_size = rank_plan.runtime.batch_size;
                config.ordinary_terminal_projection = rank_plan.runtime.ordinary_terminal_projection;
                config.max_seq_len = rank_plan.runtime.max_seq_len;
                config.activation_seq_len =
                    input.resident_graph_rows > 0 &&
                            (device.is_gpu() ||
                             role == DeviceExecutionMemoryRole::RoutedExpertParticipant)
                        ? std::min(
                              std::max(1, rank_plan.runtime.max_seq_len),
                              input.resident_graph_rows)
                        : resolveActivationBufferSeqLen(
                              config.max_seq_len, device);
                /*
                 * DevicePlanConfig describes resident setup bytes, not whether the
                 * next request executes MTP. A positive disabled capacity therefore
                 * reserves the same shifted state and verifier workspace as the
                 * enabled runner that will later reuse this physical authority.
                 */
                config.mtp_enabled =
                    retainsMTPGraphCapacity(rank_plan.runtime.mtp);
                config.mtp_shifted_kv_head_layout =
                    resolveMTPShiftedKVHeadLayout(
                        rank_plan.runtime.mtp,
                        /*dense_tensor_parallel=*/total_shards > 1,
                        total_shards);
                config.mtp_target_query_rows =
                    std::max(
                        1,
                        resolveMTPRetainedTargetQueryRows(
                            rank_plan.runtime.mtp));
                config.generation_request_capacity =
                    std::max(1, rank_plan.runtime.mtp.max_request_batch);
                config.mtp_terminal_logits_layout =
                    resolveMTPTerminalLogitsLayout(
                        total_shards > 1,
                        rank_plan.runtime.mtp.terminal_head_policy);
                /*
                 * Use the production selector as the single AUTO authority. The
                 * estimator accepts activation precision names case-insensitively,
                 * including TQ8 for the asymmetric TQ cache's key codec.
                 */
                config.kv_precision = activationPrecisionToString(
                    resolveKVCacheStoragePrecision(
                        rank_plan.runtime.kv_cache_precision,
                        device.is_cpu()));
                config.prefix_cache = rank_plan.runtime.prefix_cache;
                const bool owns_host_prefix_tier =
                    role == DeviceExecutionMemoryRole::ContinuationGraph &&
                    config.prefix_cache.enabled &&
                    config.prefix_cache.storage_mode !=
                        PrefixCacheStorageMode::Device;
                if (device.is_gpu() &&
                    (owns_host_prefix_tier ||
                     config.weight_load_staging.host_bytes != 0u || profile.flash_next.has_value()))
                {
                    // Match the actual rank-local host allocator. NUMA binding
                    // controls placement, not DeviceId's CPU ordinal.
                    const auto [host_total, host_available] =
                        inventoryMemory(inventory, DeviceId::cpu());
                    config.associated_host_memory = PhysicalMemoryResource{
                        .world_rank = rank_plan.rank,
                        .device = DeviceId::cpu(),
                        .total_bytes = host_total,
                        .admission_available_bytes = usableMemory(
                            host_available, DeviceId::cpu(), input),
                    };
                }
                if (total_shards > 1 && profile.n_kv_heads > 0)
                {
                    config.local_kv_heads = profile.n_kv_heads < total_shards
                        ? profile.n_kv_heads
                        : std::max(1, profile.n_kv_heads / total_shards);
                }
                config.routed_expert_compact_buffer_lifetime =
                    RoutedExpertCompactBufferLifetime::SerialFamilyPerParticipant;
                const auto participant_count =
                    endpoint_participant_counts.find(device);
                config.serial_routed_expert_participant_count =
                    participant_count == endpoint_participant_counts.end()
                        ? 0
                        : participant_count->second;
                if (device.is_cpu() &&
                    role == DeviceExecutionMemoryRole::RoutedExpertParticipant)
                {
                    // Every local GPU continuation runner materializes an
                    // independent CPU graph workspace. The physical CPU resource
                    // is shared, but those blocks may be live concurrently.
                    config.concurrent_workspace_owners =
                        std::max<std::size_t>(1u, local_gpu_graph_owners);
                }
                const int overlay_segment_rows = std::min(
                    std::max(1, config.activation_seq_len),
                    rank_plan.runtime.moe_routed_prefill
                        .overlay_segment_rows);
                // Without a recurrent MTP policy a wider target forward can only come from a target-owned drafter.
                const int routed_decode_rows =
                    config.mtp_enabled ? config.mtp_target_query_rows : rank_plan.speculative_target_rows;
                config.serial_routed_expert_compact_rows = std::max(
                    overlay_segment_rows,
                    routed_decode_rows);
                if(device.is_cpu() && config.serial_routed_expert_participant_count>0)
                {
                    const auto &capture=debugEnv().execution;
                    const bool exact = profile.deepseek_v4 && deepseek4::requiresExactMappedWidths(&overlay_plan);
                    if(!exact && capture.prefill_graph_max_cached_buckets<=int(kExpertOverlayPrefillGraphIdentityReserve))
                        throw std::invalid_argument("CPU serial admission has no retained prefill identity budget");
                    // Project the CUDA exchange's actual width inventory, not
                    // the padded default ladder. Restriction to a smaller common
                    // capacity retains every power of two and that exact maximum.
                    const auto inventory = exact ? exactPrefillGraphWidths(overlay_segment_rows) : capture.prefill_graph_bucket_sizes;
                    const auto limit = exact ? exactPrefillGraphCacheEntries(overlay_segment_rows,
                        capture.prefill_graph_max_cached_buckets_explicit
                            ? std::optional{capture.prefill_graph_max_cached_buckets} : std::nullopt)
                        : static_cast<std::size_t>(capture.prefill_graph_max_cached_buckets);
                    auto admission=std::make_shared<CPUSerialExpertStorageAdmission>();
                    admission->allocator={rank_plan.rank,device};
                    for(const auto &endpoint:bound)
                        if(endpoint.world_rank==rank_plan.rank && endpoint.device==device)
                            admission->participant_ids.push_back(endpoint.participant_id);
                    std::sort(admission->participant_ids.begin(),admission->participant_ids.end());
                    // Where the grid of the logical root sends and receives the rows of the CPUs for all cards: only when several ranks share
                    // the experts do the graphs of the other cards leave out the CPU stages, with their own copy of these roots.
                    const int serving=modelCapabilitiesOf(profile.architecture).root_grid_serves_cpu_experts && input.cluster_inventory && input.cluster_inventory->world_size>1 ? std::max(0,overlay_plan.continuation_domain_spec.logical_root_participant) : -1;
                    for(const auto &controller:continuation_shards)
                        if(serving<0 || controller.shard_index==serving)
                            admission->controller_devices.push_back(controller.device);
                    if(admission->controller_devices.empty()) admission->controller_devices.push_back(device);
                    std::sort(admission->controller_devices.begin(),admission->controller_devices.end());
                    admission->controller_devices.erase(std::unique(admission->controller_devices.begin(),
                        admission->controller_devices.end()),admission->controller_devices.end());
                    std::optional<CPUJointExpertRouteStorageLayout> joint_routes;
                    if(cpu_joint) {
                        if(!cpu_joint->member || admission->participant_ids.size()!=1 ||
                           admission->participant_ids.front()!=cpu_joint->cohort->participants()[*cpu_joint->member].participant_id)
                            throw std::invalid_argument("CPU joint fixed roots require their sole original local participant");
                        joint_routes.emplace(cpu_joint->cohort,*cpu_joint->member,
                            static_cast<size_t>(std::max(overlay_segment_rows,routed_decode_rows)),profile.expert_used_count);
                    }
                    const bool canonical_routes=!joint_routes || joint_routes->isRoot();
                    const int local_intermediate=joint_routes?joint_routes->intermediate():profile.expert_feed_forward_length;
                    admission->envelope=std::make_shared<const CPUSerialExpertStorageEnvelope>(device,
                        overlay_segment_rows,routed_decode_rows,
                        profile.d_model,profile.expert_used_count,inventory,
                        exact ? 1 : capture.prefill_graph_min_seq,
                        limit-kExpertOverlayPrefillGraphIdentityReserve,
                        canonical_routes,
                        continuation_shards.empty()?CPUSerialExpertFamilyPolicy::PublishedSchedule:
                            CPUSerialExpertFamilyPolicy::LocalPowerOfTwo,
                        local_intermediate,profile.expert_count,std::move(joint_routes));
                    config.cpu_serial_expert_storage=std::move(admission);
                    config.concurrent_workspace_owners=config.cpu_serial_expert_storage->controller_devices.size();
                }
                config.execution_role = role;
                if (role == DeviceExecutionMemoryRole::ContinuationGraph)
                {
                    // The continuation spec owns dense layout, while the named
                    // routed domain owns expert projection layout. A dense-only
                    // continuation has no routed projection bank to replace.
                    for (const auto &domain : overlay_plan.domains)
                        if (domain.name == overlay_plan.continuation_domain)
                        {
                            config.routed_compute_policy = domain.routed_compute_policy;
                            const bool native_shard = device.is_gpu() && rank_plan.usesLocalTP() &&
                                continuation_uses_dense_tp && total_shards > 1 &&
                                domain.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded;
                            const auto shard_path = selectGPUIntermediateShardGraphPath(&overlay_plan, device,
                                native_shard, profile.deepseek_v4.has_value(), config.mtp_enabled);
                            config.routed_projection_workspace = routedProjectionWorkspaceOwnership(shard_path);
                            if (shard_path == GPUIntermediateShardGraphPath::NativeShardWithoutCompactEndpoint)
                                config.routed_expert_compact_buffer_lifetime = RoutedExpertCompactBufferLifetime::NoCompactEndpoint;
                            config.cuda_qfn_persistent_megakernels =
                                device.is_cuda() &&
                                profile.flash_next.has_value() &&
                                (hasStationaryTensorShardTopology(overlay_plan) ||
                                 hasMappedGPUCPUIntermediateShardTopology(overlay_plan));
                            config.rocm_qfn_persistent_megakernels =
                                device.is_rocm() &&
                                profile.flash_next.has_value() &&
                                domain.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded;
                            config.local_gpu_expert_kernel_policy = overlay_plan.local_gpu_expert_kernel_policy;
                            config.gpu_expert_intermediate_tiling = overlay_plan.gpu_expert_intermediate_tiling;
                            if (domain.routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns)
                            {
                                if (domain.scope != ExecutionDomainScope::RANK_LOCAL || domain.owner_rank != inventory.rank)
                                    throw std::invalid_argument("Projection staging requires exact rank-local membership");
                                std::vector<DeviceId> devices;
                                for (const auto &address : domain.participants) devices.push_back(address.toLocalDeviceId());
                                if (!projection_topology)
                                    projection_topology = std::make_shared<const DeviceCountedAllGatherTopology>(
                                        DeviceCountedAllGatherTopology::resolve(inventory, devices));
                                config.projection_exchange_topology = projection_topology;
                            }
                        }
                    // Dense replicas borrow the prepared predictor experts from
                    // this frozen overlay instead of owning raw expert parents.
                    config.mtp_routed_expert_weight_authority =
                        overlay_plan.usesExpertOverlayAuthority()
                            ? MTPRoutedExpertWeightAuthority::ExpertOverlay
                            : MTPRoutedExpertWeightAuthority::SidecarParticipant;
                    config.additional_weight_sets =
                        resolveAdditionalPersistentWeightSets(
                            overlay_plan.continuation_domain_spec
                                .effectiveDensePolicy(),
                            total_shards,
                            rank_plan.runtime.mtp);
                }
                config.weight_residency =
                    role == DeviceExecutionMemoryRole::ContinuationGraph
                        ? DeviceWeightResidency::
                              continuationWithSelectedRoutedExperts(
                                  profile.expert_count, no_routed_experts)
                        : DeviceWeightResidency::selectedRoutedExpertsOnly(
                              profile.expert_count, no_routed_experts);
                resolveQwenSparseAttentionDeviceProgram(profile, config, rank_plan.runtime);
                return config;
            };

            /**
             * Install the graph/weight authority's exact local TP assignment into
             * auto-capacity accounting. This is deliberately shared through
             * TensorParallelConfig rather than reimplementing remainder or GQA
             * replication rules in the capacity planner.
             */
            const auto bindRankLocalTPAssignment = [&profile,&rank_plan,&overlay_plan](
                DevicePlanConfig &config,
                const std::vector<GlobalDeviceAddress> &participants,
                const std::vector<float> &configured_weights)
            {
                if (participants.size() <= 1u)
                    return;

                std::vector<DeviceId> devices;
                devices.reserve(participants.size());
                for (const auto &participant : participants)
                    devices.push_back(participant.toLocalDeviceId());
                if (modelCapabilitiesOf(profile.architecture).dense_tensor_parallel == ModelDenseTensorParallel::OriginalDomainFP32)
                {
                    const auto &retained = rank_plan.runtime.retained_local_tp_assignment;
                    if (!retained || retained->worldSize() != static_cast<int>(devices.size()) ||
                        !std::equal(devices.begin(), devices.end(), retained->assignments().begin(),
                            [](DeviceId device, const DeviceShardingAssignment &member) { return device == member.device; }))
                        throw std::invalid_argument("ExpertOverlay BOM lacks the original dense TP assignment of the model");
                    config.bindTensorParallelAssignment(retained->forRank(config.shard_index));
                    return;
                }
                std::vector<float> weights = configured_weights;
                if (weights.empty())
                    weights.assign(devices.size(), 1.0f);

                const bool complete_main=overlay_plan.domains.size()==1 &&
                    rank_plan.usesLocalTP() && !rank_plan.usesLocalPP() &&
                    !rank_plan.usesGlobalTP() && !rank_plan.prev_rank && !rank_plan.next_rank &&
                    rank_plan.first_layer==0 && (rank_plan.last_layer<0 || rank_plan.last_layer==profile.mainLayerCount()-1);
                std::optional<TensorParallelAssignmentDeclaration> source;
                if(profile.architecture=="qwen4exp")source=resolveProfileTPDeclaration(profile,
                    complete_main?TensorParallelMainPlacement::FullMainRankLocal:TensorParallelMainPlacement::OtherDeclared,
                    rank_plan.runtime.mtp,overlay_plan.continuation_domain_spec.effectiveDensePolicy(),devices);
                auto assignments=source?source->partition(devices,weights,profile.d_ff,profile.vocab_size):
                    TensorParallelConfig::proportionalSplit(devices,weights,profile.n_heads,profile.n_kv_heads,profile.d_ff,profile.vocab_size);
                if (usesNativeSharedExpertTP(&overlay_plan))
                    assignments = bindOriginalSharedExpertTP(profile, rank_plan.runtime.mtp, assignments);
                config.bindTensorParallelAssignment(
                    assignments.forRank(config.shard_index));
            };

            for (const auto &shard : continuation_shards)
            {
                /*
                 * A LocalTP context can be retained solely as the sparse expert
                 * collective.  It does not make the dense graph tensor-parallel.
                 * Publish the dense model's actual physical layout into the BOM:
                 * replicated participants each own shard 0/1, while TP policies
                 * preserve the execution plan's exact participant coordinates.
                 * This same typed policy drives runtime's
                 * bindLocalTPContextWithoutDenseSharding() path, so preflight and
                 * materialization cannot disagree about which bytes are whole.
                 */
                const int dense_shard_index =
                    continuation_uses_dense_tp ? shard.shard_index : 0;
                const int dense_total_shards =
                    continuation_uses_dense_tp ? shard.total_shards : 1;
                auto config = makeConfig(
                    shard.device,
                    dense_shard_index,
                    dense_total_shards,
                    DeviceExecutionMemoryRole::ContinuationGraph);
                config.first_layer = shard.first_layer;
                config.last_layer = shard.last_layer;
                config.owns_embedding =
                    rank_plan.has_embedding && shard.first_layer == 0;
                if (rank_plan.usesLocalTP())
                {
                    std::vector<DeviceId> tp_devices;
                    tp_devices.reserve(rank_plan.local_tp_devices.size());
                    for (const auto &participant : rank_plan.local_tp_devices)
                        tp_devices.push_back(participant.toLocalDeviceId());
                    config.local_tp_backend = BackendSelector::resolve(
                        rank_plan.local_tp_backend, tp_devices);
                    if (continuation_uses_dense_tp)
                    {
                        bindRankLocalTPAssignment(
                            config,
                            rank_plan.local_tp_devices,
                            rank_plan.local_tp_weights);
                    }
                }
                else if (rank_plan.usesLocalPP())
                {
                    const auto &boundaries =
                        rank_plan.local_pp_layer_boundaries;
                    for (std::size_t stage = 0;
                         stage < rank_plan.local_pp_stage_tp_info.size() &&
                         stage + 1u < boundaries.size();
                         ++stage)
                    {
                        const auto &stage_tp =
                            rank_plan.local_pp_stage_tp_info[stage];
                        if (stage_tp.devices.size() <= 1u ||
                            boundaries[stage] != config.first_layer ||
                            boundaries[stage + 1u] - 1 != config.last_layer)
                        {
                            continue;
                        }
                        std::vector<DeviceId> tp_devices;
                        tp_devices.reserve(stage_tp.devices.size());
                        for (const auto &participant : stage_tp.devices)
                            tp_devices.push_back(
                                participant.toLocalDeviceId());
                        config.local_tp_backend = BackendSelector::resolve(
                            stage_tp.tp_backend, tp_devices);
                        if (continuation_uses_dense_tp)
                        {
                            bindRankLocalTPAssignment(
                                config,
                                stage_tp.devices,
                                stage_tp.tp_weights);
                        }
                        break;
                    }
                }
                else if (rank_plan.usesGlobalTP() &&
                         continuation_uses_dense_tp &&
                         dense_total_shards > 1)
                {
                    if (profile.deepseek_v4)
                    {
                        if (const auto &retained = rank_plan.runtime.retained_local_tp_assignment;
                            retained && retained->worldSize() == dense_total_shards)
                        {
                            config.bindTensorParallelAssignment(retained->forRank(config.shard_index));
                        }
                        else
                        {
                            std::vector<DeviceId> tp_devices(
                                static_cast<size_t>(dense_total_shards), config.device);
                            auto assignments = DeepSeekV4TensorParallelGeometry::partition(
                                    *profile.deepseek_v4, dense_total_shards)
                                .bindParticipants(tp_devices, profile.d_ff, profile.vocab_size);
                            if (originalSharedExpertTPGeometry(profile, rank_plan.runtime.mtp).has_value())
                                assignments = bindOriginalSharedExpertTP(profile, rank_plan.runtime.mtp, assignments);
                            config.bindTensorParallelAssignment(assignments.forRank(config.shard_index));
                        }
                    }
                    else if (profile.n_heads > 0 && profile.n_kv_heads > 0 &&
                             profile.d_ff > 0 && profile.vocab_size > 0)
                    {
                        std::vector<DeviceId> tp_devices(
                            static_cast<size_t>(dense_total_shards), config.device);
                        const auto assignments = TensorParallelConfig::equalSplit(
                            dense_total_shards,
                            profile.n_heads,
                            profile.n_kv_heads,
                            profile.d_ff,
                            profile.vocab_size,
                            tp_devices);
                        config.bindTensorParallelAssignment(
                            assignments.forRank(config.shard_index));
                    }
                }
                if (transfer)
                {
                    if (transfer->requiresHostMemory(config.device) && !config.associated_host_memory)
                    {
                        const auto [total, available] = inventoryMemory(inventory, DeviceId::cpu());
                        config.associated_host_memory = PhysicalMemoryResource{
                            .world_rank = rank_plan.rank, .device = DeviceId::cpu(),
                            .total_bytes = total,
                            .admission_available_bytes = usableMemory(available, DeviceId::cpu(), input)};
                    }
                    transfer->bind(config,input.resident_graph_rows);
                }
                resource_devices.insert(config.device);
                configs.push_back(std::move(config));
            }

            /* A tier-only device owns its sparse graph workspace but no dense state. */
            for (const DeviceId device : endpoint_devices)
            {
                if (containsDevice(configs, device))
                    continue;
                configs.push_back(makeConfig(
                    device,
                    0,
                    1,
                    DeviceExecutionMemoryRole::RoutedExpertParticipant));
            }

            const auto ngram_topology = fixed_ple_pipeline
                ? ImmutableRowTableTPTopology::HomogeneousPipelineRankLocal
                : immutableRowTableTPTopology(profile, rank_plan);
            if (fixed_ple_pipeline) {
                for (auto& config : configs) {
                    if (config.execution_role != DeviceExecutionMemoryRole::ContinuationGraph)
                        continue;
                    const PhysicalMemoryAllocatorIdentity identity{config.world_rank, config.device};
                    (void)fixed_ple_pipeline->owner(identity);
                    config.ngram_fixed_head_pipeline = fixed_ple_pipeline;
                }
            }
            if(const auto table=immutableRowTableDescription(profile))
            {
                for(auto &config:configs)
                    if(config.execution_role==DeviceExecutionMemoryRole::ContinuationGraph&&
                        table->readersIn(config.first_layer,config.last_layer<0?std::numeric_limits<int>::max():config.last_layer))
                    {
                        config.ngram_tp_topology=ngram_topology;
                        config.ngram_execution_policy=rank_plan.runtime.ngram_table_policy;
                    if (rank_plan.runtime.ngram_table_policy.isGPUAdaptive())
                        config.ngram_gpu_peer_access = ImmutableRowTableDirectedTransportPolicy::observe(
                            rank_plan.runtime.ngram_table_policy.gpu_adaptive.placement, inventory);
                        config.ngram_lookup_schedule=rank_plan.runtime.ngram_lookup_schedule;
                        config.ngram_host_placement=ImmutableRowTableHostPlacement::fromObservedNUMANode(rank_plan.numa_node);
                        config.ngram_table_placement=rank_plan.runtime.ngram_table_placement;
                    }
            }
            for(auto& config:configs)if(config.device.is_cpu()) {
                const auto joint=config.cpu_serial_expert_storage
                    ? config.cpu_serial_expert_storage->envelope->admitted()->jointRoutes():std::optional<CPUJointExpertRouteStorageLayout>{};
                if(joint)config.native_source_placement=joint->packed().placement();
                else if(input.native_source_placement)config.native_source_placement=*input.native_source_placement;
                if(!input.gpu_weight_load)continue;
                if(!joint && !input.native_source_placement)
                    throw std::invalid_argument("Fresh CPU source staging requires its original loader allocation placement");
                config.native_weight_load_staging=quoteCPUWeightSourceStaging(profile,config,input.gpu_weight_load->policy,
                    input.weight_precision,config.native_source_placement);
                config.weight_load_staging.host_bytes=config.native_weight_load_staging
                    ? config.native_weight_load_staging->physical_bytes:0;
            }
            // CPU service demand belongs to this same fixed-owner transaction,
            // before expert quotas or lowest-priority table placement. Reused
            // runtime plans retain their original declaration session unchanged.
            if (rank_plan.runtime.retained_host_services) {
                if (rank_plan.runtime.retained_host_services->worldRank() != rank_plan.rank)
                    throw std::logic_error("ExpertOverlay CPU services crossed original rank authority");
                for (auto& config : configs)
                    config.retained_host_services = rank_plan.runtime.retained_host_services;
            } else {
                if (!input.cluster_inventory)
                    throw std::invalid_argument("ExpertOverlay CPU services require the original cluster topology");
                (void)MemoryPlanner::declareRetainedHostServices(profile, configs, rank_plan.rank,
                    &overlay_plan, *input.cluster_inventory, input.retained_host_services);
            }
            // This SAME fixed-owner assembly precedes the ORIGINAL global expert
            // quota resolver. Native birth must never spend a post-quota slack estimate.
            for(auto& config:configs){
                config.native_context_preparation=rank_plan.runtime.native_context_preparation;
                config.rank_ordered_resources=rankOrderedResourcesForDevice(rank_plan.runtime.rank_ordered_resources,config.device);
                for(const auto& native:rank_plan.runtime.native_collective_memory)
                    if(native.device==config.device)config.native_collective_bytes=native.bytes;
                if(!config.native_context_preparation)continue;
                const auto& source=config.native_context_preparation;
                if(source->memory()->worldRank()!=rank_plan.rank)throw std::logic_error("ExpertOverlay source crossed original rank authority");
                if(config.device.is_gpu()){
                    config.adoptDeviceResource(source->originalResource(config.device));
                }
                if(config.associated_host_memory)config.associated_host_memory=source->originalResource(DeviceId::cpu());
            }
            // Select one family for the entire cohort before pricing prepared weights
            // and arena planes. CPU experts, other source encodings and different
            // shard widths have their own original-weight execution contract.
            if (profile.deepseek_v4 && rank_plan.usesLocalTP() && !rank_plan.usesLocalPP() &&
                !retainsMTPGraphCapacity(rank_plan.runtime.mtp) &&
                deepseek4::groupedRoutedModelGeometry(*profile.deepseek_v4) &&
                // The local BOM alone cannot exclude a CPU expert on another rank.
                std::all_of(overlay_plan.domains.begin(), overlay_plan.domains.end(), [](const auto &domain) {
                    return std::all_of(domain.participants.begin(), domain.participants.end(),
                        [](const auto &member) { return member.device_type == DeviceType::CUDA; });
                }) &&
                std::all_of(configs.begin(), configs.end(), [](const auto &cfg) { return cfg.device.is_cuda(); }) &&
                std::all_of(rank_plan.local_tp_devices.begin(), rank_plan.local_tp_devices.end(),
                    [](const auto &participant) { return participant.toLocalDeviceId().is_cuda(); }))
            {
                constexpr auto grouped = deepseek4::CountedRoutedArithmetic::GroupedBF16;
                const auto nativeShard = [](const DevicePlanConfig &config) {
                    return config.routed_projection_workspace ==
                        RoutedProjectionWorkspaceOwnership::NativeDeepSeekV4CUDAIntermediateShard;
                };
                const auto sourceEncodings = [&] {
                    unsigned compressed = 0, indexed = 0;
                    for (int layer = 0; layer < profile.mainLayerCount(); ++layer)
                    {
                        const auto prefix = "blk." + std::to_string(layer) + ".";
                        const auto find = [&](std::string_view suffix) {
                            const auto name = prefix + std::string(suffix);
                            return std::find_if(profile.tensors.begin(), profile.tensors.end(),
                                [&](const auto &tensor) { return tensor.name == name; });
                        };
                        for (const auto &[suffix, encoding] : deepseek4::groupedRoutedOriginalEncodings)
                        {
                            const auto t = find(suffix);
                            if (t == profile.tensors.end() || t->quant_type != encoding) return false;
                        }
                        // The planner has aggregate layer counts, not a layer policy.
                        // Require whole role sets in the same layer and count them once.
                        const auto complete = [&](const auto &roles, unsigned &count) {
                            unsigned found = 0;
                            for (const auto suffix : roles)
                            {
                                const auto t = find(suffix);
                                if (t == profile.tensors.end()) continue;
                                if (t->quant_type != "BF16") return false;
                                ++found;
                            }
                            if (found) ++count;
                            return !found || found == roles.size();
                        };
                        const auto prior = compressed;
                        const auto priorIndex = indexed;
                        if (!complete(deepseek4::groupedCompressorSources, compressed) ||
                            !complete(deepseek4::groupedIndexerSources, indexed) ||
                            (indexed != priorIndex && compressed == prior)) return false;
                    }
                    const auto &geometry = *profile.deepseek_v4;
                    return indexed == geometry.csa_layers && compressed == geometry.csa_layers + geometry.hca_layers;
                };
                const auto supportsGrouped = [&](const DevicePlanConfig &cfg) {
                    const auto &observed = cfg.observed_cuda.value();
                    observed.require(cfg.device);
                    return deepseek4::hasGroupedRoutedPost(deepseek4::deepSeekV4CountedRoutedPost({.cuda = true,
                        .sm_major = observed.sm_major, .sm_minor = observed.sm_minor,
                        .boundary = deepseek4::PostAttentionBoundary::LocalIntermediateShard,
                        .routed_arithmetic = grouped}));
                };
                const auto nativeCount = static_cast<std::size_t>(std::count_if(configs.begin(), configs.end(), nativeShard));
                // A speculative service uses the same family: its verifier rows are then ordinary decode rows (DeepSeekV4VerifierUndo.h),
                // which read the E4M3 index keys of grouped prefill. One arithmetic serves prefill, verification and serial decode.
                const bool admitted = nativeCount == rank_plan.local_tp_devices.size() && sourceEncodings() &&
                    std::all_of(configs.begin(), configs.end(), [&](const auto &cfg) {
                        if (!nativeShard(cfg)) return true;
                        if (!supportsGrouped(cfg)) return false;
                        const auto shard = MoEIntermediateShardArenaGeometry::resolve(profile,
                            cfg.total_shards, cfg.shard_index, cfg.tensor_parallel_assignment, cfg.first_layer,
                            cfg.last_layer < 0 ? profile.mainLayerCount() - 1 : std::min(cfg.last_layer, profile.mainLayerCount() - 1),
                            cfg.gpu_expert_intermediate_tiling, cfg.mtp_shifted_kv_head_layout);
                        return shard.routedIntermediate() == 1024 && shard.sharedIntermediate() == 1024;
                    });
                if (admitted)
                    for (auto &cfg : configs)
                        if (nativeShard(cfg)) cfg.deepseek_v4_resolved_routed_prefill_arithmetic = grouped;
            }
            if (input.declare_serving)
                for (auto &cfg : configs)
                    if (cfg.device.is_cuda() && cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph)
                        input.declare_serving(cfg, static_cast<int>(rank_plan.local_tp_devices.size()));
            if (rank_plan.speculation)
            {
                const auto owner = [](const DevicePlanConfig &cfg) {
                    return cfg.device.is_cuda() && cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph;
                };
                const auto members = std::count_if(configs.begin(), configs.end(), owner);
                if (!input.declare_speculation || members != static_cast<std::ptrdiff_t>(rank_plan.local_tp_devices.size()))
                    throw std::invalid_argument("DeepSeek-V4 speculation requires every member of the local CUDA tensor-parallel domain");
                for (auto &cfg : configs)
                    if (owner(cfg)) input.declare_speculation(cfg, static_cast<int>(members));
            }
            return {.device_inputs = std::move(configs), .resource_devices = std::move(resource_devices),
                .endpoint_devices = std::move(endpoint_devices), .activation_channel_plan = std::move(activation_channel_plan),
                .cpu_joint=std::move(cpu_joint)};
        }

        /**
         * @brief Add stage-local controller, channel and probe owners to its fixed BOM.
         * @param input Exact source policy retained during the common transaction.
         * @param prepared Validated stage device/channel ownership.
         * @param fixed_memory This stage's distinct MemoryPlanner contribution.
         * @param quote_original_process_pool Whether this group first owns the original native CPU process pool.
         * @param quoted_native_contexts Already contributed physical birth identities across this shared group.
         * @return Bound fixed contribution consumed by joint expert admission.
         */
        MoEOverlayLocalCapacityPlannerResult completeFixedOwners(
            const MoEOverlayLocalCapacityPlannerInput &input,
            PreparedLocalCapacity prepared, MemoryPlan fixed_memory,bool quote_original_process_pool,
            std::set<std::pair<int,DeviceId>>& quoted_native_contexts)
        {
            const auto &profile = *input.model_profile;
            const auto &rank_plan = *input.rank_plan;
            const auto &inventory = *input.rank_inventory;
            const auto &family = input.graph_family;
            auto &resource_devices = prepared.resource_devices;
            const auto &endpoint_devices = prepared.endpoint_devices;
            MoEOverlayLocalCapacityPlannerResult result;
            result.resident_graph_rows = input.resident_graph_rows;
            result.host_demand_memory = input.host_demand_memory;
            result.activation_batch_inventory = input.activation_batch_inventory;
            result.activation_channel_plan =
                std::move(prepared.activation_channel_plan);
            result.fixed_memory_plan = std::move(fixed_memory);
            // Retain the actual participant geometry for cost/work projection.
            // Consumers must not reconstruct TP/PP ownership from rank counts or
            // turn these fixed-BOM inputs into a second live allocation ledger.
            result.device_inputs = std::move(prepared.device_inputs);

            // Auxiliary owners charge the exact same allocator observation as
            // the fixed graph BOM, including GB10's shared host pool and the
            // original observation adopted during native context preparation.
            const auto resourceFor = [&](DeviceId device) -> PhysicalMemoryResource
            {
                if (const auto *fixed = result.fixed_memory_plan.physicalPlan().find({rank_plan.rank, device}))
                    return fixed->resource();
                const auto [total, available] = inventoryMemory(inventory, device);
                return withObservedBacking({rank_plan.rank, device, total,
                    usableMemory(available, device, input)}, inventory);
            };
            PhysicalMemoryPlanBuilder physical_plan_builder;
            // SERVING POOL (host owner line, exact typed demand, added ONCE for
            // this rank when the fail-closed owner decision produced it).
            if (input.serving_pool_demand_bytes)
            {
                // CANONICAL host-resource authority (same as every other host
                // contributor): inventory observation + usableMemory (explicit
                // CPU ceiling honored), not raw free bytes.
                const auto inventory = input.cluster_inventory
                    ? &input.cluster_inventory->ranks.at(input.rank_plan->rank)
                    : input.rank_inventory;
                const auto [total, available] = inventoryMemory(*inventory, DeviceId::cpu());
                const PhysicalMemoryResource host_res{
                    .world_rank = input.rank_plan->rank,
                    .device = DeviceId::cpu(),
                    .total_bytes = total,
                    .admission_available_bytes = usableMemory(available, DeviceId::cpu(), input)};
                physical_plan_builder.add(
                    host_res, PhysicalMemoryOwner::ServingResponsePool,
                    *input.serving_pool_demand_bytes);
            }
            for (const auto &device_plan : result.fixed_memory_plan.devices)
            {
                resource_devices.insert(device_plan.device());
                // Each proposed row quotes the canonical BOM. Keep per-device
                // geometry at TRACE so rejected candidates cannot flood the
                // definitive admission summary or its physical deficits.
                LOG_TRACE(
                    "[MoEOverlayCapacity] fixed component BOM device="
                    << device_plan.device().toString()
                    << " weights=" << device_plan.weight_bytes()
                    << " additional_weights="
                    << device_plan.additional_weight_bytes()
                    << " kv_cache=" << device_plan.kv_cache_bytes()
                    << " persistent_state="
                    << device_plan.persistent_state_bytes()
                    << " prefix_staging="
                    << device_plan.prefix_cache_staging_bytes()
                    << " prefix_device_hot="
                    << device_plan.prefix_cache_device_hot_bytes()
                    << " collective=" << device_plan.collective_bytes()
                    << " activations=" << device_plan.activation_bytes()
                    << " workspace=" << device_plan.workspace_bytes()
                    << " retained_workspace="
                    << device_plan.retained_workspace_bytes()
                    << " total=" << device_plan.total_bytes());
                physical_plan_builder.add(device_plan.bom());
            }

            // A follower GPU cohort owns its original native context once,
            // independently of serial prepared-service probes. Continuation
            // collective ownership is already contributed by MemoryPlanner.
            for(const auto& domain:input.overlay_plan->domains) {
                if(domain.name==input.overlay_plan->continuation_domain ||
                   domain.routed_compute_policy!=RoutedExpertComputePolicy::TensorSharded ||
                   domain.participants.size()<2 || domain.owner_rank!=rank_plan.rank)
                    continue;
                const bool any_gpu=std::any_of(domain.participants.begin(),domain.participants.end(),
                    [](const auto& member){return member.isGPU();});
                if(!any_gpu)continue;
                if(domain.scope!=ExecutionDomainScope::RANK_LOCAL ||
                   !std::all_of(domain.participants.begin(),domain.participants.end(),
                       [&](const auto& member){return member.isGPU() &&
                           member.device_type==domain.participants.front().device_type;}))
                    throw std::invalid_argument("GPU expert native context BOM lost original rank-local homogeneous membership");
                std::vector<DeviceId> devices;
                for(const auto& member:domain.participants)devices.push_back(member.toLocalDeviceId());
                const auto backend=BackendSelector::resolve(domain.backend,devices);
                if(backend!=CollectiveBackendType::NCCL && backend!=CollectiveBackendType::RCCL)
                    throw std::invalid_argument("GPU expert native context BOM requires original NCCL/RCCL");
                const int expert_collective_rows = std::max(
                    1,
                    input.resident_graph_rows > 0
                        ? std::min(std::max(1, rank_plan.runtime.max_seq_len), input.resident_graph_rows)
                        : resolveActivationBufferSeqLen(rank_plan.runtime.max_seq_len, devices.front()));
                const auto collective=CollectiveMemoryEstimator::localTP(
                    expert_collective_rows,profile.d_model,backend);
                for(const auto device:devices) {
                    if(!resource_devices.contains(device))
                        throw std::invalid_argument("GPU expert native context BOM omitted an original local resource");
                    physical_plan_builder.add(resourceFor(device),
                        PhysicalMemoryOwner::LocalCollective,collective.perDeviceBytes());
                }
            }

            if(input.require_native_context_budgets && input.native_context_budgets.empty() &&
                std::any_of(resource_devices.begin(),resource_devices.end(),[](DeviceId d){return d.is_gpu();}))
                throw std::invalid_argument("Automatic admission omitted native GPU birth budget");
            if (!input.native_context_budgets.empty()) {
                if (rank_plan.runtime.native_context_preparation)
                    throw std::logic_error("Native birth budget cannot duplicate its live source declaration");
                const auto host = resourceFor(DeviceId::cpu());
                std::vector<PhysicalMemoryResource> devices;
                for(const auto device:resource_devices)if(device.is_gpu() && quoted_native_contexts.emplace(rank_plan.rank,device).second){
                    devices.push_back(resourceFor(device));
                }
                const auto native_bom = planningNativeContextBOM(input.native_context_budgets, host, devices);
                for (const auto& row : native_bom.resources()) physical_plan_builder.add(row);
            }

            const auto &overlay_plan=*input.overlay_plan;
            // One named movement pool per actual physical participant on this
            // original rank; layer/source/cache count never multiplies streams.
            if(MoEOverlayCapacityAdmission::selectMigrationStorage(overlay_plan,rank_plan.runtime.moe_rebalance.mode)==
                MoEOverlayMigrationStorageKind::PhysicalResidencyFabric) {
                const auto counts=MoEOverlayCapacityAdmission::executionStreamCounts(overlay_plan,rank_plan.rank,
                    std::max<std::size_t>(1,rank_plan.runtime.moe_rebalance.resolvedMigrationExecutionStreams()));
                const auto host = resourceFor(DeviceId::cpu());
                for(const auto& [device,count]:counts){
                    const auto quote=TransferEngine::persistentTransferExecutionLanesBOM(count,host,resourceFor(device));
                    for(const auto& resource:quote.resources())physical_plan_builder.add(resource);
                }
                if(!counts.empty()) {
                    std::set<int> expected;
                    for(int layer=0;layer<family.main_layer_count;++layer)expected.insert(family.first_model_layer+layer);
                    expected.insert(family.mtp_source_layers.begin(),family.mtp_source_layers.end());
                    std::vector<MoEOverlayLayerWeightManifest> manifest;
                    for(const auto& layer:input.original_expert_manifest)if(expected.contains(layer.layer_idx))manifest.push_back(layer);
                    if(manifest.size()!=expected.size())
                        throw std::invalid_argument("Physical GPU lane admission omitted/duplicated its original retained source manifests");
                    const int world=input.cluster_inventory?input.cluster_inventory->world_size:1;
                    const auto scope=world>1?MoEOverlayPhysicalLaneScope::communicator(world):MoEOverlayPhysicalLaneScope::rankLocal(rank_plan.rank);
                    auto demand=std::make_shared<MoEOverlayPhysicalLaneDemandPlan>(configuredMoEOverlayLaneDemand(
                        overlay_plan,manifest,profile.expert_count,scope,
                        std::max<std::size_t>(1,rank_plan.runtime.moe_rebalance.migration_transfer_slots),
                        std::max<std::size_t>(1,rank_plan.runtime.moe_rebalance.dynamic_max_swaps_per_layer)));
                    demand->original_execution_streams=counts;
                    bindOriginalMoEOverlayGpuChoices(*demand,rank_plan.rank,[&](DeviceId accessor,DeviceId allocation){
                        return originalMoEOverlayDirectedPeerAccess(inventory,accessor,allocation);});
                    result.physical_gpu_lane_demand=demand;
                    for(const auto& [device,count]:originalMoEOverlayPeerEventCounts(*demand)) {
                        // Both canonical production fabric creators enable economy timing.
                        // Quote actual operation owners; shared stream count is independent.
                        const auto one=ExpertTierGpuPeerTransferLane::nativeEventsBOM(host,resourceFor(device),true);
                        for(const auto& resource:one.resources()) {
                            PhysicalMemoryBOMBuilder scaled(resource.resource());
                            for(size_t index=0;index<PhysicalMemoryBOM::ownerCount();++index){
                                const auto owner=static_cast<PhysicalMemoryOwner>(index);const auto bytes=resource.bytes(owner);
                                if(bytes && count>std::numeric_limits<size_t>::max()/bytes)
                                    throw std::overflow_error("Physical peer event population quote overflows");
                                if(bytes)scaled.add(owner,count*bytes);
                            }
                            physical_plan_builder.add(scaled.build());
                        }
                    }
                }
            }

            // Batch storage belongs to each actual retained model source and
            // routed layer. Channel family count prices mappings, not those
            // independently constructed immutable descriptor roots.
            std::map<DeviceId, std::vector<MoEOverlayNodeLocalActivationChannelPlan>> batch_channels;
            std::set<DeviceId> local_grant_gpus;
            std::set<DeviceId> cold_publication_priced;
            for (const auto& channel : result.activation_channel_plan.channels)
                if (channel.source_world_rank == rank_plan.rank && channel.source_device.is_gpu())
                    batch_channels[channel.source_device].push_back(channel);
            for (const auto& channel : result.activation_channel_plan.channels)
            {
                const auto collect = [&](std::span<const MoEOverlayActivationLocalLaneBinding> lanes) {
                    for (const auto& lane : lanes) if (lane.device.is_gpu()) local_grant_gpus.insert(lane.device);
                };
                if (channel.source_world_rank == rank_plan.rank) collect(channel.source_lanes);
                if (channel.target_world_rank == rank_plan.rank) collect(channel.target_lanes);
            }
            if (!batch_channels.empty() && !input.activation_batch_inventory)
                throw std::invalid_argument("Mapped Batch continuation requires its original retained source inventory");
            for (const auto& [device, channels] : batch_channels)
            {
                const auto host = resourceFor(DeviceId::cpu());
                const auto gpu = resourceFor(device);
                const auto add = [&](const PhysicalMemoryPlan& contribution) {
                    for (const auto& resource : contribution.resources()) physical_plan_builder.add(resource);
                };
                bool has_async_batch = false;
                for (const auto& source : input.activation_batch_inventory->sources())
                    for (std::size_t ordinal = 0; ordinal < source.model_layers.size(); ++ordinal)
                    {
                        // Named replaceable cache slots own one active shape.
                        // Row one and wide layouts have different immutable
                        // roots, so the shared resource factory supplies their
                        // per-owner peak, rather than assuming max rows is max bytes.
                        const auto quoted = source.physical_rows == 0
                            ? MoEOverlayActivationBatchResources::variableSourceBOM(channels, source.maximum_rows,
                                static_cast<std::uint32_t>(ordinal), host, gpu)
                            : MoEOverlayActivationBatchResources::bom(channels, source.physical_rows,
                                static_cast<std::uint32_t>(ordinal), host, gpu);
                        if (!quoted.resources().empty() && source.maximum_rows > 1) has_async_batch = true;
                        add(quoted);
                    }
                if (has_async_batch)
                {
                    add(MoEOverlayActivationBatchResources::sharedLaneStreamsBOM(channels, host, gpu));
                    cold_publication_priced.insert(device);
                }
            }
            // Every GPU grant has one original cold publication event. Source
            // asynchronous Batch rosters already include that same event;
            // target-only and scalar-only contexts still own it exactly once.
            for (const auto device : local_grant_gpus)
            {
                if (cold_publication_priced.contains(device)) continue;
                const auto host = resourceFor(DeviceId::cpu());
                const auto gpu = resourceFor(device);
                const auto cold_publication = MoEOverlayActivationBatchResources::coldPublicationBOM(host, gpu);
                for (const auto& resource : cold_publication.resources())
                    physical_plan_builder.add(resource);
            }

            if (input.overlay_plan->observed_route_transport &&
                input.overlay_plan->observed_route_transport->requiresMappedExchange())
            {
                const auto& plan = *input.overlay_plan;
                const auto continuation = std::find_if(plan.domains.begin(), plan.domains.end(),
                    [&](const auto& domain) { return domain.name == plan.continuation_domain; });
                if (continuation == plan.domains.end() || continuation->owner_rank < 0)
                    throw std::invalid_argument("Mapped route admission lost its original continuation owner");
                if (continuation->owner_rank == rank_plan.rank) {
                    std::vector<DeviceId> devices;
                    for (const auto& member:continuation->participants) devices.push_back(member.toLocalDeviceId());
                    const auto root_index = plan.continuation_domain_spec.logical_root_participant;
                    if (root_index < 0 || std::size_t(root_index) >= devices.size())
                        throw std::invalid_argument("Mapped route admission has no original logical root");
                    const auto root = devices[root_index];
                    const auto rows = OrdinaryTerminalProjectionCapacity::checkedFlattenedRows(rank_plan.runtime.batch_size,
                        input.resident_graph_rows > 0 ? input.resident_graph_rows :
                        resolveActivationBufferSeqLen(rank_plan.runtime.max_seq_len, root));
                    const auto declaration = MoEOverlayNodeLocalRouteExchange::declareStorage(
                        {.devices=devices,.root_device=root,.identity="continuation:"+continuation->name},
                        rows, profile.expert_used_count, profile.d_model);
                    const auto bom = declaration.bom(resourceFor(DeviceId::cpu()), resourceFor(root));
                    for (const auto& resource:bom.resources()) physical_plan_builder.add(resource);
                }
            }

            if (input.original_native_slots)
            {
                const auto expected = MoEOverlayActivationChannelPlanner::originalNativeSlotGeometry(
                    *input.overlay_plan, *input.cluster_inventory, family);
                if (expected != input.original_native_slots)
                    throw std::invalid_argument("Follower terminal BOM changed its original retained slot geometry");
                const auto cache_count = MoEOverlayActivationChannelPlanner::followerCaptureCacheCount(
                    input.activation_channel_row_capacity, family, input.activation_prefill_graph_rows);
                const auto host = resourceFor(DeviceId::cpu());
                bool terminal_holder_priced=false;
                for (const auto& channel : result.activation_channel_plan.channels)
                {
                    if (channel.target_world_rank != rank_plan.rank) continue;
                    for (const auto& endpoint : channel.target_lanes)
                    {
                        if (!endpoint.device.is_gpu())
                            throw std::invalid_argument("Native follower terminals require original GPU endpoints");
                        const auto gpu = resourceFor(endpoint.device);
                        for (std::size_t cache = 0; cache < cache_count; ++cache)
                        {
                            if(!terminal_holder_priced){
                                physical_plan_builder.add(host,PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent,
                                    PreparedFollowerCaptureTerminalOwner::physicalBytes());
                                terminal_holder_priced=true;
                            }
                            physical_plan_builder.add(host,PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent,
                                PreparedFollowerCaptureTerminalPopulation::physicalBytes(*input.original_native_slots));
                            // Preserve the original certificate origin for both programs.
                            // Slot zero is the existing cache event; only K-1 are additional.
                            for (const auto program : {
                                NativeOrderingEventProgram::captureSubmissionRetirement(),
                                NativeOrderingEventProgram::retainedCaptureTerminals(*input.original_native_slots)})
                            {
                                const auto events = input.native_ordering_events.bom(program, host, gpu);
                                for (const auto& contribution : events.resources())
                                    physical_plan_builder.add(contribution);
                            }
                        }
                    }
                }
            }

            // An ordinary colocated DeepSeek continuation owns one exclusive
            // directory shared between serial publisher stages, not per graph
            // bucket. The host part is a temporary cold roster upload only.
            if (const auto ordinary = profile.deepseek_v4 && family.max_mtp_draft_depth == 0 && family.mtp_source_layers.empty()
                    ? deepseek4::OrdinaryResidentRequest::from(family.max_request_count, rank_plan.runtime.mtp) : std::nullopt)
            {
                const auto transfer = debugEnv().moe_expert_overlay.dense_transfer
                    ? MoEExpertTransferMode::DenseFullSequence : MoEExpertTransferMode::SparseTokenRows;
                if (!input.cluster_inventory)
                    throw std::invalid_argument("DeepSeek-V4 hosted dispatch planning requires the original execution communicator");
                if (const auto hosted = ordinary->hostedTopology(overlay_plan, rank_plan.rank,
                        input.cluster_inventory->world_size, transfer))
                {
                    const MoEOverlayHostedDispatchArenaGeometry outbound{
                        family.first_model_layer, family.main_layer_count,
                        input.activation_channel_row_capacity, static_cast<std::uint32_t>(hosted->cpu_members.size())};
                    physical_plan_builder.add(resourceFor(hosted->source), PhysicalMemoryOwner::ExecutionWorkspace,
                        outbound.bytes());
                    physical_plan_builder.add(resourceFor(DeviceId::cpu()), PhysicalMemoryOwner::ExecutionWorkspace,
                        outbound.directoryOffset());
                }
            }

            // Such grids write the tickets of this rank's CPU and the lanes to the CPUs of other ranks themselves. Every graph has its own
            // admission image of the lanes.
            if (modelCapabilitiesOf(profile.architecture).root_grid_serves_cpu_experts)
            {
                if (const auto hosted = MoEOverlayHostedDispatchTopology::forRank(overlay_plan, rank_plan.rank, MoEOverlayHostedDispatchTopology::ForeignCPUs::MappedLanes))
                {
                    const MoEOverlayHostedDispatchArenaGeometry tickets{family.first_model_layer, family.main_layer_count, input.activation_channel_row_capacity,
                                                                        static_cast<std::uint32_t>(hosted->cpu_members.size())};
                    physical_plan_builder.add(resourceFor(hosted->source), PhysicalMemoryOwner::ExecutionWorkspace, tickets.bytes());
                    physical_plan_builder.add(resourceFor(DeviceId::cpu()), PhysicalMemoryOwner::ExecutionWorkspace, tickets.directoryOffset());
                    physical_plan_builder.add(resourceFor(DeviceId::cpu()), PhysicalMemoryOwner::ActivationTransportStaging,
                        MoEOverlaySerialTicketRows::physicalBytes(family.main_layer_count, input.activation_channel_row_capacity, profile.expert_used_count, profile.d_model));
                }
                const auto members = MoEExpertOwnerMap::declaredParticipants(overlay_plan, {.reject_tensor_sharded_domains = false});
                const int root = std::max(0, overlay_plan.continuation_domain_spec.logical_root_participant);
                const auto card = std::ranges::find_if(members, [&](const auto &member) {
                    return member.participant_id == root && member.device.is_cuda() && member.world_rank_known && member.world_rank == rank_plan.rank;
                });
                const auto lanes = static_cast<std::size_t>(std::ranges::count_if(members, [&](const auto &member) {
                    return member.device.is_cpu() && member.world_rank_known && member.world_rank != rank_plan.rank;
                }));
                if (card != members.end() && lanes)
                    physical_plan_builder.add(resourceFor(card->device), PhysicalMemoryOwner::ExecutionWorkspace,
                        input.captured_graph_plan.resident_executables.model_graph_identity_count * MoEOverlayActivationGridLanes::imageBytes(lanes));
            }

            // Setup probes execute serially through one original reusable
            // calibration graph owner per GPU. Scratch and native handles retire
            // before the next class/phase; the one ProcessRuntime slot remains.
            size_t gpu_service_host_bytes = 0;
            std::map<DeviceId, size_t> gpu_service_device_bytes;
            const bool dynamic_gpu_service =
                rank_plan.runtime.moe_rebalance.mode == MoERebalanceRuntimeMode::Dynamic &&
                !MoEOverlayNoPeerResidency::hasNoPeerTopology(*input.overlay_plan) &&
                !hasStationaryTensorShardTopology(*input.overlay_plan) &&
                std::any_of(endpoint_devices.begin(), endpoint_devices.end(),
                    [](DeviceId device) { return device.is_gpu(); });
            if (dynamic_gpu_service)
            {
                if (!resource_devices.contains(DeviceId::cpu()))
                    throw std::invalid_argument("Dynamic GPU service requires its original CPU authority");
                std::set<DeviceId> joint_devices;
                const auto declared=MoEOverlayCapacityAdmission::boundParticipants(*input.overlay_plan);
                for(const auto& domain:input.overlay_plan->domains) {
                    if(domain.routed_compute_policy!=RoutedExpertComputePolicy::TensorSharded ||
                       domain.participants.empty() || !domain.participants.front().isGPU() ||
                       domain.owner_rank!=rank_plan.rank)continue;
                    std::vector<MoEExpertShardCohort::Participant> members;
                    for(const auto& member:declared)
                        if(input.overlay_plan->routed_tiers.at(size_t(member.tier_index)).domain==domain.name)
                        members.push_back({member.participant_id,member.world_rank,
                            domain.participants.at(size_t(member.domain_participant_index))});
                    if(members.size()!=domain.participants.size())
                        throw std::invalid_argument("GPU service BOM lost an original domain member");
                    bool found_source=false;
                    for(const auto& source:input.original_expert_manifest) {
                        const bool main=source.layer_idx>=family.first_model_layer &&
                            source.layer_idx<family.first_model_layer+family.main_layer_count;
                        if(!main && std::find(family.mtp_source_layers.begin(),family.mtp_source_layers.end(),
                            source.layer_idx)==family.mtp_source_layers.end())continue;
                        found_source=true;
                        // This is the same passive source factory used by
                        // admission, never a second placement/owner map.
                        const auto cohort=MoEExpertShardCohort::checkedRankLocalGPU(source,profile.expert_count,members,
                            MoEExpertShardCohort::gpuIntervals(source,int(members.size()),source.layer_idx,
                                preferredIntermediateGrain(input.overlay_plan->gpu_expert_intermediate_tiling)));
                        size_t concurrent_host=0;
                        for(size_t member=0;member<members.size();++member) {
                            const auto device=members[member].address.toLocalDeviceId();
                            if(!endpoint_devices.contains(device))
                                throw std::invalid_argument("GPU service BOM omitted an original local resource");
                            const auto invocation=WorkspaceMemoryEstimator::estimatePreparedExpertService(profile,
                                {.device=device,.device_compute_units=inventoryComputeUnits(inventory,device),
                                 .resident_graph_rows=MoEOverlayCPUServiceMeasurement::kMaximumRows,
                                 .first_layer=source.layer_idx,.last_layer=source.layer_idx},cohort.ownership(member));
                            const auto allocation=MoEOverlayCPUServiceMeasurement::gpuJointAllocationBytes(
                                {.d_model=profile.d_model,.intermediate=profile.expert_feed_forward_length},
                                profile.expert_count,device,invocation);
                            if(allocation.host_bytes>SIZE_MAX-concurrent_host)
                                throw std::overflow_error("Concurrent GPU cohort probe roots overflow");
                            concurrent_host+=allocation.host_bytes;
                            auto& bytes=gpu_service_device_bytes[device];bytes=std::max(bytes,allocation.device_bytes);
                            joint_devices.insert(device);
                        }
                        // Members execute together; targets/phases execute
                        // serially. CPU0 therefore owns the largest COMPLETE
                        // cohort's concurrent roots, not one member's maximum.
                        gpu_service_host_bytes=std::max(gpu_service_host_bytes,concurrent_host);
                    }
                    if(!found_source)throw std::invalid_argument("GPU service BOM omitted original source manifests");
                }
                for (const auto device : endpoint_devices)
                {
                    if (!device.is_gpu() || joint_devices.contains(device)) continue;
                    const auto invocation = PlanningMemoryQuoteReuse::preparedExpertService(profile,
                        {.source_tensor_index = PlanningMemoryQuoteReuse::sourceIndex(profile), .device = device, .device_compute_units = inventoryComputeUnits(inventory, device),
                         .resident_graph_rows = MoEOverlayCPUServiceMeasurement::kMaximumRows,
                         .first_layer = family.first_model_layer,
                         .last_layer = family.first_model_layer + family.routedLayerCapacity() - 1,
                         .apportioned_routed_experts = true});
                    const auto allocation = MoEOverlayCPUServiceMeasurement::gpuAllocationBytes(
                        {.d_model = profile.d_model, .intermediate = profile.expert_feed_forward_length}, invocation);
                    gpu_service_host_bytes = std::max(gpu_service_host_bytes, allocation.host_bytes);
                    gpu_service_device_bytes.emplace(device, allocation.device_bytes);
                }
            }

            const auto policy_workspace = rank_plan.runtime.moe_rebalance.mode == MoERebalanceRuntimeMode::Dynamic
                ? declareMoEOverlayDynamicPolicyWorkspace(
                      *input.overlay_plan,
                      static_cast<std::uint32_t>(profile.expert_count),
                      static_cast<std::uint32_t>(family.routedLayerCapacity()))
                : std::optional<MoEOverlayDynamicPolicyWorkspaceDeclaration>{};
            for (const DeviceId device : resource_devices)
            {
                const auto resource = resourceFor(device);
                const std::size_t activation_staging_bytes =
                    result.activation_channel_plan.stagingBytesFor(
                        rank_plan.rank, device);
                auto captured_inventory = input.captured_graph_plan.resident_executables;
                const auto continuation = std::find_if(result.device_inputs.begin(), result.device_inputs.end(),
                    [&](const auto &config) { return config.device == device &&
                        config.execution_role == DeviceExecutionMemoryRole::ContinuationGraph; });
                if (!device.is_cuda() || continuation == result.device_inputs.end())
                    captured_inventory.cuda_arrival_owners = {};
                if (device.is_gpu() && continuation == result.device_inputs.end() &&
                    endpoint_devices.contains(device) &&
                    input.activation_batch_inventory &&
                    profile.flash_next &&
                    input.overlay_plan &&
                    input.overlay_plan->authority_execution == MoEOverlayAuthorityExecutionKind::DeviceResident)
                {
                    // Pure RoutedExpertParticipant GPU followers never instantiate
                    // trunk main-forward, verifier, MTP sidecar, or controller graphs;
                    // they retain exactly one mapped follower graph per distinct
                    // (graph_family_ordinal, physical_rows) shape plus optional dynamic
                    // finite-epoch helpers (added below).
                    std::set<std::pair<std::size_t, int>> follower_shapes;
                    for (const auto &source : input.activation_batch_inventory->sources())
                    {
                        if (source.physical_rows > 0)
                            follower_shapes.emplace(source.family_ordinal, source.physical_rows);
                        if (source.maximum_rows > 0)
                            follower_shapes.emplace(source.family_ordinal, source.maximum_rows);
                    }
                    for (const int rows : input.activation_prefill_graph_rows)
                    {
                        if (rows > 0)
                            follower_shapes.emplace(0u, rows);
                    }
                    captured_inventory = CapturedGraphExecutableInventory{};
                    captured_inventory.auxiliary_executable_count =
                        std::max<std::size_t>(follower_shapes.size(), input.activation_graph_family_count);
                }
                if (device.is_gpu() && continuation != result.device_inputs.end())
                {
                    const auto query_programs = profile.sparseQueryProgramCount();
                    // Routed-only resources own no response controller or dense
                    // resident-input forward. Sampling children belong only to
                    // an actual tail; shared MTP parent capacity is counted once.
                    const auto ordinary = OrdinaryGenerationGraphPlan::additionalExecutableCount(
                        device,
                        input.graph_family.max_mtp_draft_depth > 0,
                        declaredDeviceGenerationExecutionPolicy(device.type, input.generation_domain),
                        input.generation_parent_role,
                        query_programs) +
                        OrdinaryGenerationGraphPlan::pipelineForwardOnlyExecutableCount(query_programs,
                            continuation->pipeline_forward_only_graph_owner);
                    if (ordinary > std::numeric_limits<std::size_t>::max() - captured_inventory.auxiliary_executable_count)
                        throw std::overflow_error("ExpertOverlay ordinary native owner inventory overflows");
                    captured_inventory.auxiliary_executable_count += ordinary;
                    if (captured_inventory.bounded_megakernel_executable_count > 0u)
                    {
                        if (ordinary > std::numeric_limits<std::size_t>::max() - captured_inventory.bounded_megakernel_executable_count)
                            throw std::overflow_error("ExpertOverlay bounded megakernel ordinary owner inventory overflows");
                        captured_inventory.bounded_megakernel_executable_count += ordinary;
                    }
                    // The copy source is itself executable, and the standalone
                    // cadence imports it without retiring either owner. Native
                    // generation/follower parents already pay their base slots.
                    const auto maintenance = captured_inventory.cuda_arrival_owners.standaloneMaintenanceExecutableCount();
                    if (maintenance > std::numeric_limits<std::size_t>::max() - captured_inventory.auxiliary_executable_count)
                        throw std::overflow_error("ExpertOverlay CUDA maintenance owner inventory overflows");
                    captured_inventory.auxiliary_executable_count += maintenance;
                }
                if(device.is_gpu() && endpoint_devices.contains(device) &&
                   rank_plan.runtime.moe_rebalance.mode==MoERebalanceRuntimeMode::Dynamic &&
                   input.overlay_plan->authority_execution==MoEOverlayAuthorityExecutionKind::DeviceResident &&
                   !MoEOverlayNoPeerResidency::hasNoPeerTopology(*input.overlay_plan) &&
                !hasStationaryTensorShardTopology(*input.overlay_plan) &&
                   input.cluster_inventory && input.cluster_inventory->world_size==1) {
                    // One original epoch arena per physical participant, shared
                    // by its serial main/MTP families. Arm/End are retained
                    // helper recipes, not new per-request captures.
                    if(captured_inventory.auxiliary_executable_count > std::numeric_limits<std::size_t>::max()-2u)
                        throw std::overflow_error("Finite epoch parent graph inventory overflows");
                    captured_inventory.auxiliary_executable_count += 2u;
                }
                // An original source contributes birth rows for EVERY local
                // pipeline stage. Those rows retain their source-owned bytes,
                // but do not turn another stage's GPU into a consumer of this
                // stage's captured model family. Only actual routed endpoints
                // or continuation participants materialize these executables.
                const bool owns_stage_graphs = device.is_gpu() &&
                    (endpoint_devices.contains(device) || continuation != result.device_inputs.end());
                if (device.is_cuda() && profile.deepseek_v4 &&
                    continuation != result.device_inputs.end() && continuation->gpu_serving_request &&
                    captured_inventory.bounded_megakernel_executable_count == 0u)
                {
                    // DeepSeek-V4 paged CUDA serving bodies have <= 155 kernels (well below kBoundedMegakernelMaxNodes = 448).
                    // Price them at the 4 MiB BoundedMegakernel unit rather than the 28 MiB General ring-graph unit.
                    captured_inventory.bounded_megakernel_executable_count =
                        captured_inventory.model_graph_identity_count * captured_inventory.model_graph_topology_variant_count +
                        captured_inventory.auxiliary_executable_count;
                }
                std::size_t captured_graph_bytes = owns_stage_graphs
                    ? estimateCapturedGraphExecutableBytes(device, captured_inventory) : 0u;
                if (device.is_cuda() && profile.deepseek_v4 &&
                    continuation != result.device_inputs.end() && continuation->gpu_serving_request && owns_stage_graphs)
                {
                    // Measured on 2x H100 NVL: 48 MiB at parallel=1, 80-86 MiB at parallel=8 (default drafts=3),
                    // 104-106 MiB at parallel=8 (drafts=5). Keep headroom while staying well below the 334 MiB General over-estimate.
                    constexpr std::size_t kMeasuredServingWindowGraphFloor = std::size_t{128} << 20;
                    captured_graph_bytes = std::max(captured_graph_bytes, kMeasuredServingWindowGraphFloor);
                }
                // Keep source births distinct from the retained model family:
                // saved Apply must quote both through the same original BOM.
                std::size_t source_graph_bytes = 0;
                if (rank_plan.runtime.native_context_preparation)
                    if (const auto *source = rank_plan.runtime.native_context_preparation->mandatoryBOM().find(
                            {rank_plan.rank, device}))
                        source_graph_bytes = source->bytes(PhysicalMemoryOwner::NativeGraphExecutable);
                LOG_TRACE("[MoEOverlayCapacity] captured inventory rank=" << rank_plan.rank
                    << " device=" << device.toString()
                    << " identities=" << captured_inventory.model_graph_identity_count
                    << " variants=" << captured_inventory.model_graph_topology_variant_count
                    << " auxiliary=" << captured_inventory.auxiliary_executable_count
                    << " helpers=" << captured_inventory.bounded_helper_executable_count
                    << " owns_stage_graphs=" << owns_stage_graphs
                    << " overlay_graph_bytes=" << captured_graph_bytes
                    << " source_mandatory_graph_bytes=" << source_graph_bytes);
                if(device==DeviceId::cpu()) {
                    const auto* program=input.original_cpu_stage_program
                        ? &input.original_cpu_stage_program->nativeProgram()
                        : (prepared.cpu_joint?&prepared.cpu_joint->program:nullptr);
                    if(quote_original_process_pool && (program || !input.original_cpu_pipeline_programs.empty()))
                        NativeCPUCollectiveProgram::contributeProcessPoolBOM(physical_plan_builder,resource);
                    if(program) {
                        const auto members=program->participants();
                        const auto member=std::find_if(members.begin(),members.end(),
                            [&](const auto& value){return value.world_rank==rank_plan.rank;});
                        if(member!=members.end()) {
                            program->contributeDomainBOM(physical_plan_builder,resource,rank_plan.rank);
                            if(member==members.begin() && program->backend()==CollectiveBackendType::UPI)
                                physical_plan_builder.add(resource,PhysicalMemoryOwner::ActivationTransportStaging,
                                    ShmemSpinArena::allocationGeometry(static_cast<int>(members.size())).mapped_bytes);
                        }
                    }
                }
                PhysicalMemoryBOMBuilder additions(resource);
                // Startup probes reuse one serial scratch family on each CPU
                // resource. Price it before automatic expert capacity fills RAM;
                // serving and probe workspaces are independent physical owners.
                size_t prepared_service_bytes = 0;
                if (device.is_cpu() &&
                    endpoint_devices.contains(device) &&
                    rank_plan.runtime.moe_rebalance.mode == MoERebalanceRuntimeMode::Dynamic)
                {
                    // The setup producer observes one complete expert at a time.
                    // Keep original source-parent metadata, but price one route per
                    // input row through the same sparse-participant requirement factory.
                    auto singleton = profile;
                    singleton.expert_used_count = 1;
                    const WorkspaceMemoryGeometry probe_geometry{
                        .device = device, .device_compute_units = inventory.cpuWorkerThreads(),
                        .cpu_execution = inventory.cpu_execution,
                        .resident_graph_rows = MoEOverlayCPUServiceMeasurement::kMaximumRows,
                        .first_layer = family.first_model_layer,
                        .last_layer = family.first_model_layer + family.routedLayerCapacity() - 1};
                    if (prepared.cpu_joint && prepared.cpu_joint->member)
                    {
                        const auto &joint = *prepared.cpu_joint;
                        const auto member = *joint.member;
                        const auto invocation_bytes = WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(
                            singleton, probe_geometry, joint.cohort->ownership(member));
                        // One original domain runs these phases serially. Admit
                        // its actual fragment, packed rows, rooted fold and start
                        // release roots; no whole-expert or member-price alias.
                        for (const auto phase : {ExpertHistogramSource::DecodeToken,
                                                ExpertHistogramSource::PrefillChunk,
                                                ExpertHistogramSource::GroupedVerifier})
                            prepared_service_bytes = std::max(prepared_service_bytes,
                                MoEOverlayCPUServiceMeasurement::cpuJointAllocationBytes(
                                    joint.cohort, member, phase, invocation_bytes));
                    }
                    else
                    {
                        const auto invocation_bytes = WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(singleton, probe_geometry);
                        prepared_service_bytes = MoEOverlayCPUServiceMeasurement::allocationBytes(
                            {.d_model = profile.d_model, .intermediate = profile.expert_feed_forward_length}, invocation_bytes);
                    }
                }
                if (device == DeviceId::cpu())
                    prepared_service_bytes = std::max(prepared_service_bytes, gpu_service_host_bytes);
                if (const auto probe = gpu_service_device_bytes.find(device);
                    probe != gpu_service_device_bytes.end())
                {
                    prepared_service_bytes = probe->second;
                    // The planning root may lack this rank's backend: price its
                    // adapter from the owner's declaration. A live native source
                    // means this process owns the device and compiles its backend.
                    NativeGraphObjectGeometry graph_objects;
                    const auto declared = std::find_if(input.native_context_budgets.begin(),
                        input.native_context_budgets.end(), [&](const auto &key) { return key.device == device; });
                    if (declared != input.native_context_budgets.end())
                        graph_objects.publish({rank_plan.rank, device}, declared->graph_capture_object_bytes);
                    else if (rank_plan.runtime.native_context_preparation)
                        graph_objects = NativeGraphObjectGeometry::localOwner({rank_plan.rank, device});
                    else
                        graph_objects = input.native_graph_objects;
                    const auto service_graph_bom = RetainedParticipantGraphExecutable::calibrationBOM(
                        resourceFor(DeviceId::cpu()), resource, graph_objects);
                    for (const auto& contribution : service_graph_bom.resources())
                        physical_plan_builder.add(contribution);
                }
                additions
                    // Only the actual continuation-root mapped policy author
                    // owns this persistent scratch. Its serial decode/prefill/
                    // restoration graphs reuse one exact admitted allocation.
                    .add(PhysicalMemoryOwner::ExecutionWorkspace,
                        policy_workspace && policy_workspace->world_rank == rank_plan.rank && policy_workspace->device == device
                            ? MoEOverlayDynamicPolicyWorkspaceHeader::bytesFor(policy_workspace->shape) : 0u)
                    .add(PhysicalMemoryOwner::ExecutionWorkspace, prepared_service_bytes)
                    .add(PhysicalMemoryOwner::ExecutionWorkspace,
                        device.is_gpu() && endpoint_devices.contains(device)
                            ? DeviceMoEOverlayEpochArena::allocationBytesForSlots(1u) : 0u)
                    // One host histogram/mailbox family per rank, regardless of
                    // how many CPU or GPU expert endpoints share that process.
                    .add(PhysicalMemoryOwner::ExecutionWorkspace,
                         device == DeviceId::cpu() && input.host_demand_memory
                             ? input.host_demand_memory->allocationBytes() : 0u)
                    .add(
                        PhysicalMemoryOwner::NativeGraphExecutable,
                        captured_graph_bytes)
                    .add(
                        PhysicalMemoryOwner::ActivationTransportStaging,
                        activation_staging_bytes);
                // The request vision tower: device weights/workspace on the
                // continuation GPU, host request/load bytes on the rank's one
                // host resource (cpu:0, like the other per-rank host owners).
                if (input.vision_tower && (device == DeviceId::cpu() || device.is_gpu()))
                    for (const auto owner : {PhysicalMemoryOwner::VisionHostTower, PhysicalMemoryOwner::VisionDeviceTower})
                        additions.add(owner, input.vision_tower->bytesFor(device, owner));
                physical_plan_builder.add(additions.build());
            }

            result.physical_memory_admission = std::make_shared<
                const PhysicalMemoryPlanAdmissionCertificate>(
                physical_plan_builder.build());
            result.physical_budgets.reserve(
                result.physical_memory_admission->plan().resources().size());
            for (const auto &bom :
                 result.physical_memory_admission->plan().resources())
            {
                const PhysicalMemoryAllocatorIdentity identity{
                    .world_rank = bom.resource().world_rank,
                    .device = bom.resource().device,
                };
                result.physical_budgets.emplace_back(
                    MoEOverlayLocalCapacityPlanner::physicalResourceId(identity.world_rank, identity.device),
                    result.physical_memory_admission,
                    identity);
            }
            return result;
        }
        /**
         * @brief Retain shared backing identity across one or many fixed owner groups.
         * @param inputs Immutable full-model policy and owned scope for each group.
         * @param transfers Exact parent edges, or empty for an ordinary single group.
         * @param fixed_ple_pipeline Original explicit PP fixed source roles, if requested.
         * @return Matching per-group contributions; no live memory is materialized.
         */
        std::vector<MoEOverlayLocalCapacityPlannerResult> planFixedGroups(
            std::span<const MoEOverlayLocalCapacityPlannerInput> inputs,
            std::span<const PipelineStageTransferMemory> transfers,
            const std::shared_ptr<const ImmutableFixedHeadPipelineProjection>& fixed_ple_pipeline = {})
        {
            if (inputs.empty() || !inputs.front().model_profile ||
                (!transfers.empty() && transfers.size() != inputs.size()))
                throw std::invalid_argument("ExpertOverlay fixed planning requires complete ownership groups");
            std::vector<PreparedLocalCapacity> prepared;
            std::vector<std::vector<DevicePlanConfig>> configs;
            prepared.reserve(inputs.size());
            configs.reserve(inputs.size());
            for (size_t index = 0; index < inputs.size(); ++index)
            {
                if (inputs[index].model_profile != inputs.front().model_profile)
                    throw std::invalid_argument("ExpertOverlay stage groups must retain the same complete source metadata authority");
                prepared.push_back(prepareFixedOwners(inputs[index], transfers.empty()
                    ? std::nullopt : std::optional(transfers[index]), fixed_ple_pipeline));
                configs.push_back(std::move(prepared.back().device_inputs));
            }
            // Every pipeline stage binds services through one parent ModelContext.
            // Preserve an already shared session. Otherwise merge distinct authored
            // sessions before pricing; duplicate instance keys are an invalid
            // topology, never permission to coalesce independent worker storage.
            std::vector<std::shared_ptr<const RetainedHostServiceDeclarations>> sessions;
            for (const auto& group : configs) for (const auto& config : group) {
                if (!config.retained_host_services)
                    throw std::logic_error("Fixed-owner group omitted original CPU service declarations");
                if (std::find(sessions.begin(), sessions.end(), config.retained_host_services) == sessions.end())
                    sessions.push_back(config.retained_host_services);
            }
            if (sessions.size() > 1) {
                RetainedHostServiceDeclarations::Builder combined(inputs.front().rank_plan->rank);
                for (const auto& session : sessions)
                    for (const auto key : session->instances())
                        combined.add(key, session->program(key));
                const auto shared = std::move(combined).freeze();
                for (auto& group : configs) for (auto& config : group)
                    config.retained_host_services = shared;
            }
            auto fixed = MemoryPlanner::planGroups(*inputs.front().model_profile, configs);
            std::vector<MoEOverlayLocalCapacityPlannerResult> result;
            result.reserve(inputs.size());
            bool original_process_pool_quoted=false;
            std::set<std::pair<int,DeviceId>> quoted_native_contexts;
            for (size_t index = 0; index < inputs.size(); ++index)
            {
                const bool has_original_program=prepared[index].cpu_joint.has_value() ||
                    inputs[index].original_cpu_stage_program || !inputs[index].original_cpu_pipeline_programs.empty();
                const bool quote_pool=has_original_program && !original_process_pool_quoted;
                original_process_pool_quoted|=has_original_program;
                prepared[index].device_inputs = std::move(configs[index]);
                result.push_back(completeFixedOwners(inputs[index],std::move(prepared[index]),std::move(fixed[index]),quote_pool,quoted_native_contexts));
            }
            return result;
        }
    } // namespace

    MoEOverlayLocalCapacityPlannerResult MoEOverlayLocalCapacityPlanner::plan(
        const MoEOverlayLocalCapacityPlannerInput &input)
    {
        auto groups = planFixedGroups(std::span(&input, 1), {});
        return std::move(groups.front());
    }

    std::vector<MoEOverlayLocalCapacityPlannerResult> MoEOverlayLocalCapacityPlanner::planPipeline(
        const ResolvedRankOrchestration &topology, std::span<const MoEOverlayLocalCapacityPlannerInput> stages)
    {
        if (!topology.globalPipeline())
            return planPipeline(topology.rankPlan(), stages);
        const auto &parent = topology.rankPlan();
        const auto &claims = topology.pipelineStages();
        if (stages.empty() || claims.size() != stages.size())
            throw std::invalid_argument("Global MoE fixed memory requires every local stage claim");
        std::vector<PipelineStageTransferMemory> transfers;
        for (size_t index = 0; index < claims.size(); ++index)
        {
            const auto &claim = claims[index];
            const auto &input = stages[index];
            const auto *rank = input.rank_plan;
            if (!rank || rank->rank != parent.rank || rank->usesLocalPP() ||
                (rank->usesGlobalTP() && (!input.original_cpu_stage_program ||
                    input.original_cpu_stage_program->stageId()!=claim.stageId())) || rank->usesPipelineParallel() || rank->first_layer != claim.scope().first_layer ||
                rank->last_layer != claim.scope().last_layer - 1 ||
                rank->has_embedding != claim.scope().has_embedding || rank->has_lm_head != claim.scope().has_lm_head ||
                input.resident_graph_rows <= 0 || input.resident_graph_rows != stages.front().resident_graph_rows ||
                input.activation_channel_row_capacity <= 0 ||
                input.activation_channel_row_capacity != stages.front().activation_channel_row_capacity ||
                input.generation_domain != claim.scope().generation_domain ||
                input.generation_parent_role != (claim.scope().has_lm_head
                    ? MTPGenerationParentRole::Controller : MTPGenerationParentRole::PipelineFollower))
                throw std::invalid_argument("Global MoE fixed input differs from its original local stage claim");
            transfers.push_back(PipelineStageTransferMemory::forGlobalStage(
                *topology.globalPipeline(), parent.rank, claim.stageId()));
        }
        return planFixedGroups(stages, transfers);
    }

    std::vector<MoEOverlayLocalCapacityPlannerResult> MoEOverlayLocalCapacityPlanner::planPipeline(
        const RankExecutionPlan &parent, std::span<const MoEOverlayLocalCapacityPlannerInput> stages)
    {
        const auto count = parent.local_pp_devices.size();
        if (!parent.usesLocalPP() || parent.usesGlobalTP() || parent.usesPipelineParallel() || stages.size() != count ||
            parent.first_layer < 0 || parent.last_layer < parent.first_layer ||
            parent.last_layer == std::numeric_limits<int>::max() ||
            parent.local_pp_layer_boundaries.size() != count + 1 ||
            parent.local_pp_layer_boundaries.front() != parent.first_layer ||
            parent.local_pp_layer_boundaries.back() != parent.last_layer + 1)
            throw std::invalid_argument("ExpertOverlay joint fixed memory requires one complete local pipeline");
        std::vector<PipelineStageTransferMemory> transfers;
        transfers.reserve(count);
        for (size_t index = 0; index < count; ++index)
        {
            transfers.push_back(PipelineStageTransferMemory::forStage(parent, index));
            const auto &input = stages[index];
            const auto parent_domain = declaredRankDeviceGenerationDomain(parent);
            const auto expected_parent_role = index + 1u < count
                ? MTPGenerationParentRole::PipelineFollower : MTPGenerationParentRole::Controller;
            if ((parent_domain == DeviceGenerationExecutionDomain::HostedBoundary &&
                 input.generation_domain != DeviceGenerationExecutionDomain::HostedBoundary) ||
                input.generation_parent_role != expected_parent_role)
                throw std::invalid_argument("ExpertOverlay fixed pipeline loses its parent generation domain or transaction owner");
            const auto *rank = input.rank_plan;
            if (!rank || rank->rank != parent.rank || rank->usesLocalPP() || rank->usesGlobalTP() || rank->usesPipelineParallel() ||
                input.resident_graph_rows <= 0 || input.resident_graph_rows != stages.front().resident_graph_rows ||
                input.activation_channel_row_capacity <= 0 ||
                input.activation_channel_row_capacity != stages.front().activation_channel_row_capacity ||
                rank->first_layer != parent.local_pp_layer_boundaries[index] ||
                rank->last_layer != parent.local_pp_layer_boundaries[index + 1] - 1 ||
                rank->has_embedding != (parent.has_embedding && index == 0) ||
                rank->has_lm_head != (parent.has_lm_head && index + 1 == count) ||
                (index + 1 != count && !input.graph_family.mtp_source_layers.empty()))
                throw std::invalid_argument("ExpertOverlay fixed contribution differs from its authored pipeline stage or common row capacity");
            const auto owned = continuationShards(*rank, input.rank_execution_kind);
            const auto &nested = parent.local_pp_stage_tp_info;
            const auto expected = nested.empty() || nested[index].devices.empty()
                ? std::vector<GlobalDeviceAddress>{parent.local_pp_devices[index]} : nested[index].devices;
            if (owned.size() != expected.size() || rank->primary_device != expected.front())
                throw std::invalid_argument("ExpertOverlay pipeline continuation membership differs from its parent");
            for (size_t member = 0; member < owned.size(); ++member)
                if (owned[member].device != expected[member].toLocalDeviceId())
                    throw std::invalid_argument("ExpertOverlay pipeline continuation order differs from its parent");
        }
        std::shared_ptr<const ImmutableFixedHeadPipelineProjection> fixed_ple_pipeline;
        if (parent.runtime.ngram_table_policy.isGPUFixedHeadSharded()) {
            const auto* profile = stages.front().model_profile;
            const auto* inventory = stages.front().rank_inventory;
            if (!profile || !profile->flash_next || !inventory || inventory->rank != parent.rank)
                throw std::invalid_argument("Fixed PLE pipeline requires its original QFN source and rank inventory");
            const auto layer = static_cast<int>(profile->flash_next->ple_decoder_layer);
            int reader_stage = -1;
            std::set<std::string> uuids;
            std::vector<std::vector<PhysicalMemoryAllocatorIdentity>> roster;
            for (std::size_t stage = 0; stage < count; ++stage) {
                const auto& nested = parent.local_pp_stage_tp_info;
                const auto members = nested.empty() || nested[stage].devices.empty()
                    ? std::vector<GlobalDeviceAddress>{parent.local_pp_devices[stage]} : nested[stage].devices;
                auto& group = roster.emplace_back();
                if (layer >= parent.local_pp_layer_boundaries[stage] &&
                    layer < parent.local_pp_layer_boundaries[stage + 1])
                    reader_stage = static_cast<int>(stage);
                for (const auto& member : members) {
                    const auto device = member.toLocalDeviceId();
                    if (!device.is_gpu() || member.hostname != inventory->hostname ||
                        (member.numa_node >= 0 && member.numa_node != inventory->cpu.numa_node))
                        throw std::invalid_argument("Fixed PLE pipeline has a foreign original GPU address");
                    requireRankLocalGPUOwnership(*inventory, device, "Fixed PLE pipeline storage");
                    const auto physical = std::find_if(inventory->gpus.begin(), inventory->gpus.end(),
                        [&](const auto& gpu) { return gpu.type == device.type && gpu.local_device_id == device.ordinal; });
                    if (physical->uuid.empty() || !uuids.insert(physical->uuid).second)
                        throw std::invalid_argument("Fixed PLE pipeline aliases a physical GPU");
                    group.push_back({parent.rank, device});
                }
            }
            fixed_ple_pipeline = std::make_shared<const ImmutableFixedHeadPipelineProjection>(
                ImmutableFixedHeadPipelineProjection::checked(parent.rank, reader_stage,
                    profile->flash_next->ple_heads, stages.front().resident_graph_rows, roster));
        }
        return planFixedGroups(stages, transfers, fixed_ple_pipeline);
    }

} // namespace llaminar2

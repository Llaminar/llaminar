#include "collective/NativeCountedAllGatherFrame.h"
#include "execution/qwen4exp/PooledImmutableRetainedParticipantBudget.h"
/**
 * @file MemoryPlanner.cpp
 * @brief Exact memory admission arithmetic for production graph families.
 *
 * The implementation turns the typed lifetime declarations in
 * @ref DevicePlanConfig into checked byte counts.  In particular, sparse MoE
 * packet storage is not guessed from a model name: a serial ExpertOverlay
 * participant family has one reusable packet per participant, whereas an
 * independently retained graph family has one per participating layer.
 * CPU serial storage declarations survive admission and runtime projection.
 * Per-layer CPU packet roots retain their own exact backing allocation claims.
 * Prepared logical weight uses share a creator only through the same original
 * source/representation contract used by runtime adoption.
 */

#include "ImmutableRowTableHostAuthority.h"
#include "execution/local_execution/graph/RetainedHostServiceDeclarations.h"
#include "execution/moe/CpuRoutedExpertStorageCache.h"
#include "execution/moe/MoEOverlayHostServiceContract.h"
#include "backends/NativeOrderingEventGroup.h"
#include "loaders/AdaptiveImmutableLookupGeometry.h"
#include "planning/GPUServingDeclaration.h"
#include "planning/ImmutableRowTableDescription.h"
#include "planning/MemoryPlanner.h"
#include "planning/LMHeadShadowAdmission.h"
#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/GPUServingSeatStates.h"
#include "kernels/common/ServingStepRules.h"
#include "planning/PlanningNativeContextEvidence.h"
#include "execution/local_execution/orchestrators/PipelineMaintenanceAdmission.h"
#include "execution/global/HostedPipelineActivationStorage.h"
#include "kernels/qwen4exp/PooledImmutableLocalHotTerminal.h"
#include "backends/ReadAheadNativeResourceFamily.h"
#include "backends/NativeContextPreparation.h"
#include "planning/PreparedWeightPhysicalUses.h"
#include "memory/CPUSerialExpertStorageLayout.h"
#include "memory/CPUGroupedMoEStorageLayout.h"
#include "memory/CPURouterQ8StorageLayout.h"
#include "loaders/WeightIdentity.h"
#include "loaders/ImmutableRowTable.h"
#include "loaders/CpuAdaptiveImmutableRowCache.h"
#include <map>
#include "loaders/ImmutableRowTableUploadGeometry.h"
#include "QwenSparseSnapshotMemory.h"
#include "execution/qwen4exp/ImmutableLookupService.h"
#include "collective/DeviceCountedAllGather.h"
#include "execution/moe/MoEProjectionArenaGeometry.h"
#include "planning/WeightMemoryEstimator.h"
#include "planning/KVCacheMemoryEstimator.h"
#include "planning/PagedKVInstancePlan.h"
#include "execution/serving/CPUServingMTPState.h"
#include "execution/serving/GPUServingRecurrentStateBank.h"
#include "execution/serving/CPUServingStateBank.h"
#include "planning/PersistentStateMemoryEstimator.h"
#include "models/ModelCapabilities.h"
#include "planning/ActivationMemoryEstimator.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "planning/WorkspaceMemoryEstimator.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUColdExecutionRequirements.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAColdRequirements.h"
#if defined(HAVE_ROCM) || defined(HAVE_CUDA)
#include "models/qwen4exp/Qwen4ExpRetainedM1HCFFNPolicy.h"
#include "models/qwen4exp/Qwen4ExpRetainedGDNPreAttentionPolicy.h"
#include "models/qwen4exp/Qwen4ExpConfig.h"
#include "planning/PlanningModelMetadata.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedGDNPreAttentionStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedQSAAttentionStage.h"
#include "utils/DebugEnv.h"
#endif
#ifdef HAVE_ROCM
#include "execution/moe/MoEWorkspaceRequirements.h"
#include "kernels/common/FullNativeHCFFNBarrierLayout.h"
#endif
#include "planning/PlanningMemoryQuoteReuse.h"
#include "execution/compute_stages/stages/GDNLiveStateWorkspaceContract.h"
#include "kernels/HybridGDNStateGeometry.h"
#include "planning/CapturedGraphMemoryEstimator.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "execution/local_execution/graph/SchemaFactoryRegistry.h"
#include "execution/prefix_cache/PrefixArchiveIOGeometry.h"
#include "execution/serving/PooledRecurrentCheckpoints.h"
#include "memory/CPUStorageRoot.h"
#include "execution/prefix_cache/PrefixPayloadLayout.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"
#include "models/deepseek4/DeepSeekV4ImagePreprocess.h"
#include "models/deepseek4/DeepSeekV4ServingRows.h"
#include "execution/moe/MoEIntermediateShardArenaGeometry.h"
#include "models/deepseek4/DeepSeekV4CUDAArrivalWork.h"
#include "models/deepseek41/DeepSeekV41BufferLayout.h"
#include "DeepSeekV41DenseTPAdmission.h"
#include "loaders/DeepSeekV4SharedFP8WeightRole.h"
#include "memory/CPUStorageRoot.h"
#include "utils/Logger.h"

#include "fort.hpp"

#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <limits>
#include <numeric>
#include <set>

namespace llaminar2
{

namespace
{

/**
 * @brief Read immutable attention visibility from the declarative model schema.
 * @param architecture Registered model architecture being admitted.
 * @return Full causal visibility only when every declared attention reader has it.
 *
 * Admission must not infer visibility from a model name or assume the runtime
 * stage's default. Named recurrent templates may contain no attention reader;
 * every real attention reader contributes its explicit causal/window policy.
 * Additional input operands exclude the unmasked Q/K/V specialization.
 */
attention::AttentionVisibilityPolicy modelAttentionVisibility(const std::string &architecture)
{
    const auto schema = SchemaFactoryRegistry::getFactory(architecture)->createSchema();
    bool seen_attention = false;
    bool full_context = true;
    const auto inspect = [&](const LayerTemplate &layer)
    {
        for (const auto &stage : layer.attention_stages)
        {
            if (stage.type != StageType::AttentionCompute) continue;
            seen_attention = true;
            full_context = full_context &&
                stage.causal.has_value() && stage.window_size.has_value() &&
                attention::attentionVisibilityPolicy(*stage.causal, *stage.window_size,
                    stage.inputs.size() != 3) == attention::AttentionVisibilityPolicy::CausalFullContext;
        }
    };
    inspect(schema.layer_template);
    for (const auto &[name, layer] : schema.named_templates) inspect(layer);
    return seen_attention && full_context
        ? attention::AttentionVisibilityPolicy::CausalFullContext
        : attention::AttentionVisibilityPolicy::General;
}

std::string formatMB(size_t bytes)
{
    double mb = static_cast<double>(bytes) / (1024.0 * 1024.0);
    std::ostringstream ss;
    if (mb >= 1024.0)
    {
        ss << std::fixed << std::setprecision(1) << (mb / 1024.0) << " GB";
    }
    else
    {
        ss << std::fixed << std::setprecision(0) << mb << " MB";
    }
    return ss.str();
}

/**
 * @brief Multiply two memory contributions without allowing size_t wraparound.
 *
 * Memory planning is an admission decision.  A wrapped contribution would make
 * an impossible graph look affordable, so reject it before it reaches the
 * device allocator.
 */
size_t checkedMultiply(
    size_t left,
    size_t right,
    const char* contribution)
{
    if (left != 0 && right > std::numeric_limits<size_t>::max() / left)
    {
        throw std::runtime_error(
            std::string("Memory byte overflow while sizing ") + contribution);
    }
    return left * right;
}

/**
 * @brief Add two memory contributions without allowing size_t wraparound.
 *
 * The compact ExpertOverlay tensors are additive to the dense continuation
 * arena: they are separate graph-owned allocations with independent stable
 * addresses.  Keep the arithmetic checked for the same reason as
 * @ref checkedMultiply.
 */
size_t checkedAdd(
    size_t left,
    size_t right,
    const char* contribution)
{
    if (right > std::numeric_limits<size_t>::max() - left)
    {
        throw std::runtime_error(
            std::string("Memory byte overflow while sizing ") + contribution);
    }
    return left + right;
}

/**
 * @brief Merge one logical graph bill into its unique physical allocator row.
 *
 * Model topology may expose several serial logical roles on one CPU/GPU. The
 * memory plan is physical, so emitting duplicate rows would let downstream
 * callers compare each partial subtotal independently and over-admit the real
 * allocator. This helper combines typed owner lines while requiring the exact
 * same rank/device capacity observation.
 */
void appendPhysicalPlan(
    MemoryPlan &plan,
    DeviceMemoryPlan incoming)
{
    const auto &incoming_resource = incoming.bom().resource();
    const auto found = std::find_if(
        plan.devices.begin(),
        plan.devices.end(),
        [&](const DeviceMemoryPlan &candidate)
        {
            const auto &resource = candidate.bom().resource();
            return resource.world_rank == incoming_resource.world_rank &&
                   resource.device == incoming_resource.device;
        });
    if (found == plan.devices.end())
    {
        plan.devices.push_back(std::move(incoming));
        return;
    }
    if (!found->bom().resource().sameAllocator(incoming_resource))
    {
        throw std::invalid_argument(
            "Logical memory plans disagree on one physical allocator observation: " +
            found->bom().resource().observation() + " vs " + incoming_resource.observation());
    }

    PhysicalMemoryBOMBuilder combined(found->bom());
    for (std::size_t index = 0;
         index < PhysicalMemoryBOM::ownerCount();
         ++index)
    {
        const auto owner = PhysicalMemoryBOM::ownerAt(index);
        const auto &charge = incoming.bom().charge(owner);
        combined.add(
            owner,
            charge.planned_bytes,
            charge.already_resident_bytes);
    }
    *found = DeviceMemoryPlan(
        combined.build(),
        std::max(found->max_seq_len(), incoming.max_seq_len()),
        std::max(
            found->activation_seq_len(),
            incoming.activation_seq_len()));
}

/**
 * @brief Count selected routed layers that require a compact local-expert packet.
 *
 * The owner residency map is the source of truth for whether a layer can
 * execute a local expert stage on this device.  A layer with no selected
 * experts has no compact packet and must not affect the admission result.
 */
size_t participatingRoutedLayerCount(
    const ModelMemoryProfile& profile,
    const DevicePlanConfig& config,
    int first_layer,
    int last_layer)
{
    (void)profile;
    if (!config.weight_residency.selectsRoutedExperts())
    {
        throw std::invalid_argument(
            "Routed-expert participant memory role requires selected weight residency");
    }

    size_t participating_layers = 0;
    for (int layer = first_layer; layer <= last_layer; ++layer)
    {
        if (config.weight_residency.selectedRoutedExpertsForLayer(layer) > 0)
            ++participating_layers;
    }
    if (participating_layers == 0)
        return 0;

    return participating_layers;
}

/**
 * @brief Size one compact local-expert packet at the declared graph geometry.
 *
 * The packet contains compact hidden and output vectors plus one selected
 * expert index and weight per route. CPU hidden/output storage has one row
 * per input token while routing metadata retains its independent top-k axis.
 * The common declaration owns their separate allocator rounding. GPU packet
 * admission retains its existing route-expanded geometry.
 */
size_t compactLocalExpertPacketBytes(
    const ModelMemoryProfile& profile,
    const DevicePlanConfig& config,
    int activation_rows,
    bool rows_are_flattened = false)
{
    if (!config.weight_residency.selectsRoutedExperts())
    {
        throw std::invalid_argument(
            "Routed-expert packet sizing requires selected weight residency");
    }

    const size_t batches = static_cast<size_t>(std::max(1, config.batch_size));
    const size_t rows = static_cast<size_t>(std::max(1, activation_rows));
    const size_t top_k = static_cast<size_t>(std::max(1, profile.expert_used_count));
    const size_t d_model = static_cast<size_t>(std::max(1, profile.d_model));

    size_t route_rows = rows_are_flattened
                            ? rows
                            : checkedMultiply(
                                  batches,
                                  rows,
                                  "expert participant rows");
    if(config.device.is_cpu())
        return CPUCompactPacketStorageLayout::declare(route_rows,profile.d_model,
            profile.expert_used_count,config.device).physicalBytes();
    route_rows = checkedMultiply(route_rows, top_k, "expert participant routes");
    const size_t fp32_values_per_route = 2u * d_model + 2u;
    size_t bytes = checkedMultiply(
        route_rows,
        fp32_values_per_route,
        "expert participant compact tensors");
    return checkedMultiply(bytes, sizeof(float), "expert participant FP32 tensors");
}

/**
 * @brief Price every immutable power-of-two compact family through a row bound.
 *
 * A retained GPU graph has one fixed launch geometry and tensor-coherence
 * authority per route bucket. The sum is strictly less than twice the largest
 * power-of-two family, but pricing only that largest family understates the
 * real VRAM allocation and can admit a model that later fails during capture.
 */
size_t serialCompactRouteFamilyBytes(
    const ModelMemoryProfile& profile,
    int flattened_activation_rows)
{
    if (flattened_activation_rows <= 0)
    {
        throw std::invalid_argument(
            "Serial routed-expert compact rows must be positive");
    }

    const size_t top_k =
        static_cast<size_t>(std::max(1, profile.expert_used_count));
    const size_t rows =
        static_cast<size_t>(flattened_activation_rows);
    const size_t maximum_routes = checkedMultiply(
        rows,
        top_k,
        "expert participant serial-family route capacity");
    const size_t values_per_route =
        checkedAdd(
            checkedMultiply(
                2u,
                static_cast<size_t>(std::max(1, profile.d_model)),
                "expert participant hidden/output values"),
            2u,
            "expert participant route metadata values");
    const size_t bytes_per_route = checkedMultiply(
        values_per_route,
        sizeof(float),
        "expert participant bytes per compact route");

    size_t family_capacity = 1;
    size_t total_bytes = 0;
    while (family_capacity < maximum_routes)
    {
        total_bytes = checkedAdd(
            total_bytes,
            checkedMultiply(
                family_capacity,
                bytes_per_route,
                "expert participant compact route family"),
            "expert participant compact route-family ladder");
        if (family_capacity > std::numeric_limits<size_t>::max() / 2u)
        {
            throw std::overflow_error(
                "Expert participant compact route-family ladder overflowed");
        }
        family_capacity *= 2u;
    }
    return checkedAdd(
        total_bytes,
        checkedMultiply(
            maximum_routes,
            bytes_per_route,
            "expert participant terminal compact route family"),
        "expert participant complete compact route-family ladder");
}

/**
 * @brief Size graph-lifetime compact tensors owned by local expert stages.
 *
 * @ref RoutedExpertCompactBufferLifetime is an explicit graph-family ABI:
 * layer-owned packets cannot alias, while a serial participant family has
 * explicit producer/consumer ordering and can share one fixed packet across
 * all its layers and graph roles.  Reject a serial declaration without its
 * participant count rather than silently pricing it as an arbitrary fallback.
 */
size_t routedParticipantActivationBytes(
    const ModelMemoryProfile& profile,
    const DevicePlanConfig& config,
    int first_layer,
    int last_layer,
    int activation_rows)
{
    const size_t participating_layers = participatingRoutedLayerCount(
        profile, config, first_layer, last_layer);
    switch (config.routed_expert_compact_buffer_lifetime)
    {
    case RoutedExpertCompactBufferLifetime::NoCompactEndpoint:
        return 0;
    case RoutedExpertCompactBufferLifetime::PerLayerGraphOwned:
        if (participating_layers == 0)
            return 0;
        return checkedMultiply(
            compactLocalExpertPacketBytes(
                profile, config, activation_rows),
            participating_layers,
            "expert participant layer-owned compact tensors");
    case RoutedExpertCompactBufferLifetime::SerialFamilyPerParticipant:
    {
        if (config.serial_routed_expert_participant_count <= 0)
        {
            if (participating_layers == 0)
                return 0;
            throw std::invalid_argument(
                "Serial routed-expert compact storage requires a positive "
                "local participant count when selected experts are resident");
        }

        /*
         * A captured sparse-collective participant keeps one stable packet
         * even when its initial live-expert quota is zero. Residency epochs
         * may change data ownership, but they cannot add graph topology or
         * allocate a packet in the hot path.
         */
        if(config.device.is_cpu())
        {
            if(!config.cpu_serial_expert_storage ||
                config.cpu_serial_expert_storage->allocator!=PhysicalMemoryAllocatorIdentity{config.world_rank,config.device} ||
                config.cpu_serial_expert_storage->participant_ids.size()!=size_t(config.serial_routed_expert_participant_count))
                throw std::invalid_argument("CPU serial planning requires the exact frozen endpoint/worker layout");
            return config.cpu_serial_expert_storage->physicalBytes();
        }
        const size_t packet_bytes =
            config.serial_routed_expert_compact_rows > 0
                ? serialCompactRouteFamilyBytes(
                      profile,
                      config.serial_routed_expert_compact_rows)
                : compactLocalExpertPacketBytes(
                      profile,
                      config,
                      activation_rows);
        return checkedMultiply(
            packet_bytes,
            static_cast<size_t>(config.serial_routed_expert_participant_count),
            "expert participant serial-family compact tensors");
    }
    }
    throw std::logic_error("Unknown routed-expert compact-buffer lifetime");
}

/** @return Whether this actual continuation owns a decoder layer that reads the model's row table. */
bool ownsNgramLookup(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg)
{
    const auto last = cfg.last_layer < 0 ? profile.n_layers - 1 : cfg.last_layer;
    const auto table = immutableRowTableDescription(profile);
    return table && cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph && table->readersIn(cfg.first_layer, last) != 0;
}
/** @return Checked original source geometry without reading native table bytes. */
ImmutableRowTableExtent ngramExtent(const ModelMemoryProfile &profile)
{
    const auto table = immutableRowTableDescription(profile);
    if (!table) throw std::invalid_argument("Ngram planning requires original source metadata");
    return table->extent();
}
/** @return Rows that one token reads in one gather. */
std::size_t ngramRowsPerToken(const ModelMemoryProfile &profile)
{
    const auto table = immutableRowTableDescription(profile);
    if (!table) throw std::invalid_argument("Ngram planning requires original source metadata");
    return table->rows_per_token;
}
/** @return Original source geometry only; planning never opens a file or reads native payload. */
ImmutableRowTableSource ngramNativeSource(const ModelMemoryProfile &profile)
{
    const auto extent=ngramExtent(profile);
    ImmutableRowTableSource result{.rows=extent.rows(),.row_elements=immutableRowTableDescription(profile)->row_elements,.format=extent.format()};
    if(result.rowBytes()!=extent.rowBytes())
        throw std::invalid_argument("Adaptive original native row elements disagree with the source byte extent");
    return result;
}
/** @brief Reject unsupported topology before any mixed-domain reservation or native preparation. */
void requireGPUAdaptiveDomain(const ModelMemoryProfile &profile,const DevicePlanConfig &cfg)
{
    const bool grouped = cfg.total_shards > 1 && cfg.ngram_execution_policy &&
        cfg.ngram_execution_policy->isGPUAdaptive() &&
        (cfg.ngram_execution_policy->gpu_adaptive.placement.mode == AdaptiveGPUCachePlacementMode::ConsumerLocal ||
         cfg.ngram_execution_policy->gpu_adaptive.placement.mode == AdaptiveGPUCachePlacementMode::DeclaredRankLocal);
    const bool exactTP = grouped && cfg.ngram_tp_topology == ImmutableRowTableTPTopology::HomogeneousFullMainRankLocal &&
        cfg.local_tp_backend && *cfg.local_tp_backend == (cfg.device.is_cuda() ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL) &&
        cfg.shard_index >= 0 && cfg.shard_index < cfg.total_shards && cfg.tensor_parallel_assignment &&
        cfg.tensor_parallel_assignment->device == cfg.device && cfg.tensor_parallel_assignment->head_count > 0 &&
        cfg.tensor_parallel_assignment->kv_head_count > 0 &&
        cfg.tensor_parallel_assignment->head_start >= 0 && cfg.tensor_parallel_assignment->kv_head_start >= 0 &&
        cfg.tensor_parallel_assignment->head_start <= profile.n_heads - cfg.tensor_parallel_assignment->head_count &&
        cfg.tensor_parallel_assignment->kv_head_start <= profile.n_kv_heads - cfg.tensor_parallel_assignment->kv_head_count;
    if(!profile.flash_next || profile.mainLayerCount()!=48 || profile.flash_next->ple_heads!=16 ||
        !cfg.device.is_gpu() || (cfg.total_shards!=1 && !exactTP) || cfg.batch_size!=1 || cfg.first_layer!=0 ||
        (cfg.last_layer>=0?cfg.last_layer:profile.mainLayerCount()-1)!=profile.mainLayerCount()-1 ||
        cfg.execution_role!=DeviceExecutionMemoryRole::ContinuationGraph || cfg.local_pipeline_backend ||
        !cfg.captured_pipeline_boundaries.empty() || cfg.pipeline_native_activation_fanout || cfg.native_pipeline_byte_endpoints || (!exactTP && cfg.ngram_tp_topology!=ImmutableRowTableTPTopology::None) ||
        !cfg.associated_host_memory || !cfg.associated_host_memory->valid() ||
        !cfg.associated_host_memory->device.is_cpu() || cfg.associated_host_memory->world_rank!=cfg.world_rank)
        throw std::invalid_argument("AdaptiveVRAMRAMSSD requires full-main rank-local singleton or exact homogeneous adaptive compute provenance and one original CPU source");
}
/** @return Original selected storage observations, never synthetic compute configs or fresh probes. */
/**
 * @brief Resolve owner graph-adapter sizes for the GPUs a lookup table prices.
 * @param groups Device configs carrying owner evidence.
 * @param gpus Allocators whose retained graph participants may be priced.
 * @return Per GPU, the owner's published size: its birth declaration, else
 *         the candidate's projected owner evidence, else this process's live
 *         native source of that rank (which proves ownership, so the compiled
 *         adapter answers). A GPU with none is absent and pricing it is fatal,
 *         so a remote owner is never priced with this binary's adapter.
 */
NativeGraphObjectGeometry ownerGraphObjects(std::span<const std::vector<DevicePlanConfig>> groups,
    std::span<const PhysicalMemoryResource> gpus)
{
    NativeGraphObjectGeometry geometry;
    for (const auto &gpu : gpus)
    {
        if (!gpu.device.is_gpu()) continue;
        const PhysicalMemoryAllocatorIdentity owner{gpu.world_rank, gpu.device};
        const DevicePlanConfig *declared = nullptr, *live = nullptr, *projected = nullptr;
        for (const auto &group : groups)
            for (const auto &cfg : group)
            {
                if (cfg.world_rank == gpu.world_rank && cfg.device == gpu.device && cfg.planning_native_context_birth)
                    declared = &cfg;
                if (cfg.native_context_preparation &&
                    cfg.native_context_preparation->memory()->worldRank() == gpu.world_rank)
                    live = &cfg;
                if (cfg.native_graph_objects.contains(owner))
                    projected = &cfg;
            }
        if (declared)
            geometry.publish(owner, declared->planning_native_context_birth->graph_capture_object_bytes);
        else if (projected)
            geometry.publish(owner, projected->native_graph_objects.bytes(owner));
        else if (live)
            geometry.publishLocalOwner(owner);
    }
    return geometry;
}

/** @copydoc ownerGraphObjects */
NativeGraphObjectGeometry ownerGraphObjects(const DevicePlanConfig &cfg, std::span<const PhysicalMemoryResource> gpus)
{
    const std::array<std::vector<DevicePlanConfig>, 1> groups{std::vector<DevicePlanConfig>{cfg}};
    return ownerGraphObjects(groups, gpus);
}

std::vector<PhysicalMemoryResource> ngramGPUResources(const DevicePlanConfig &cfg)
{
    const auto &request=cfg.ngram_table_placement && cfg.ngram_table_placement->isGPUAdaptive()?
        cfg.ngram_table_placement->gpuAdaptiveRequest():cfg.ngram_execution_policy->gpu_adaptive;
    if(request.placement.mode==AdaptiveGPUCachePlacementMode::ConsumerLocal) {
        if (cfg.ngram_table_placement && cfg.ngram_table_placement->isGPUAdaptive() &&
            cfg.ngram_table_placement->gpuAdaptiveLayout().consumers().size() > 1) {
            if (!cfg.native_context_preparation)
                throw std::invalid_argument("Resolved ConsumerLocal cohort requires original source observations");
            std::vector<PhysicalMemoryResource> result;
            for (const auto consumer : cfg.ngram_table_placement->gpuAdaptiveLayout().consumers())
                result.push_back(cfg.native_context_preparation->originalResource(consumer.device));
            return result;
        }
        return {cfg.deviceResource()};
    }
    if(!cfg.native_context_preparation)throw std::invalid_argument("Declared GPU storage requires its original native source preparation");
    std::vector<PhysicalMemoryResource> result;
    for(const auto &participant:request.placement.declaredParticipants())
    {
        if(participant.world_rank!=cfg.world_rank)throw std::invalid_argument("Declared storage cannot cross original rank authority");
        result.push_back(cfg.native_context_preparation->originalResource(participant.device()));
    }
    const auto append=[&](DeviceId device){
        if(std::none_of(result.begin(),result.end(),[&](const auto& resource){return resource.device==device;}))
            result.push_back(cfg.native_context_preparation->originalResource(device));
    };
    append(cfg.device);
    if(cfg.ngram_table_placement && cfg.ngram_table_placement->isGPUAdaptive())
        for(const auto reader:cfg.ngram_table_placement->gpuAdaptiveLayout().consumers())append(reader.device);
    return result;
}
/**
 * @brief Authenticate disjoint source and LocalReady CPU credits before one category subtraction.
 * @param profile Original native source metadata, without payload reads.
 * @param cfg Authored coordinator's actual retained lease observations projected by Runner.
 * @param aggregate_staging Complete canonical CPU LookupStaging, including local ready pages.
 * @return Combined retained category credit only after each original role was validated separately.
 * @throws std::exception For a partial, foreign or mismatched original retained footprint.
 */
std::size_t retainedNgramHostStagingCredit(const ModelMemoryProfile& profile,
    const DevicePlanConfig& cfg, std::size_t aggregate_staging)
{
    std::size_t expected_ready = 0;
    if (cfg.ngram_table_placement && cfg.ngram_table_placement->isGPUAdaptive() &&
        cfg.ngram_table_placement->gpuAdaptiveRequest().local_hot_cache)
    {
        const auto& placement = *cfg.ngram_table_placement;
        const auto geometry = AdaptiveImmutableLookupGeometry::fromLayoutWithLocalHot(
            placement.gpuAdaptiveLayout(),ngramNativeSource(profile),placement.gpuAdaptiveRequest(),
            placement.gpuAdaptiveLocalHotCaches());
        const auto local = geometry.localHotMandatoryBOM(ngramGPUResources(cfg),*cfg.associated_host_memory,
            cfg.native_ordering_events);
        const auto* host = local.find({cfg.world_rank,DeviceId::cpu()});
        expected_ready = host ? host->bytes(PhysicalMemoryOwner::ImmutableLookupStaging) : 0u;
    }
    if (expected_ready > aggregate_staging)
        throw std::logic_error("Local ready pages exceed their complete original CPU staging BOM");
    const auto source_credit = cfg.retained_immutable_source_lookup_staging_bytes;
    const auto ready_credit = cfg.retained_immutable_local_ready_staging_bytes;
    if ((ready_credit && ready_credit != expected_ready) ||
        (source_credit && source_credit != aggregate_staging - expected_ready) ||
        (expected_ready && ((source_credit != 0u) != (ready_credit != 0u))))
        throw std::invalid_argument("Retained shared source and LocalReady pages must attest disjoint complete original CPU leases");
    return checkedAdd(source_credit,ready_credit,"retained shared source and local ready CPU leases");
}

/** @return Exact original loader geometry equality without reading struct padding. */
bool sameUploadGeometry(const GPUWeightLoadMemoryGeometry &a,const GPUWeightLoadMemoryGeometry &b)
{
    return a.maximum_source_bytes==b.maximum_source_bytes && a.staging_slot_bytes==b.staging_slot_bytes &&
        a.staging_slot_stride_bytes==b.staging_slot_stride_bytes && a.staging_bytes==b.staging_bytes &&
        a.host_staging_bytes==b.host_staging_bytes && a.staging_stream_count==b.staging_stream_count;
}
/** @return Concrete setup placement for an actual consumer, or the unresolved base marker. */
std::optional<ImmutableRowLookupExecution> ngramLookup(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg)
{
    if (!ownsNgramLookup(profile, cfg) || !cfg.ngram_table_placement) return std::nullopt;
    if (cfg.ngram_table_placement->extent() != ngramExtent(profile))
        throw std::invalid_argument("Resolved ngram placement belongs to another native source extent");
    if(cfg.ngram_execution_policy)cfg.ngram_table_placement->requireRequestedPolicy(*cfg.ngram_execution_policy);
    if((cfg.ngram_table_placement->isHostAdaptive() || cfg.ngram_table_placement->isGPUAdaptive()) && cfg.ngram_host_placement!=cfg.ngram_table_placement->hostPlacement())
        throw std::invalid_argument("Resolved adaptive consumer locality differs from its shared provider");
    return cfg.ngram_table_placement->lookupForConsumer({cfg.world_rank, cfg.device});
}
/** @return Original pipeline projection for this device, before or after final storage admission. */
const ImmutableFixedHeadPipelineProjection* fixedPLEPipeline(const DevicePlanConfig& cfg)
{
    const auto* resolved = cfg.ngram_table_placement ? cfg.ngram_table_placement->fixedHeadPipeline() : nullptr;
    if (resolved && cfg.ngram_fixed_head_pipeline && *resolved != *cfg.ngram_fixed_head_pipeline)
        throw std::invalid_argument("Fixed PLE execution changed its original pipeline roles after admission");
    return resolved ? resolved : cfg.ngram_fixed_head_pipeline.get();
}

/** @return Exact assembled head count for an actual pipeline PLE reader. */
int fixedPLEPipelineHeads(const DevicePlanConfig& cfg)
{
    const auto* pipeline = fixedPLEPipeline(cfg);
    if (!pipeline)
        return 0;
    const auto& member = pipeline->owner({cfg.world_rank, cfg.device});
    if (member.stage_index != pipeline->consumerStage())
        return 0;
    return pipeline->assembledHeadCount(member.consumer_index);
}

/** @return Exact native gathered head width for the real reader, including singleton absence. */
int fixedPLEPipelineGatheredHeads(const DevicePlanConfig& cfg)
{
    const auto* pipeline = fixedPLEPipeline(cfg);
    if (!pipeline)
        return 0;
    const auto& member = pipeline->owner({cfg.world_rank, cfg.device});
    return member.stage_index == pipeline->consumerStage()
        ? pipeline->gatheredHeadCount(member.consumer_index) : 0;
}

/** @return Exact INT32 arena words for one original participant's fixed native wire scratch. */
std::size_t fixedPLEPipelineScratch(const ModelMemoryProfile& profile, const DevicePlanConfig& cfg)
{
    const auto* pipeline = fixedPLEPipeline(cfg);
    if (!pipeline)
        return 0;
    if (!profile.flash_next)
        throw std::invalid_argument("Fixed PLE scratch requires its original QFN source");
    return pipeline->scratchBytes({cfg.world_rank, cfg.device}, pipeline->maximumRows(),
        profile.flash_next->ple_table_row_bytes) / sizeof(std::int32_t);
}

/**
 * @brief Authenticate pre-quota fixed head execution against actual rank TP provenance.
 * @param profile Original full model source geometry.
 * @param cfg One canonical continuation participant.
 * @return Actual TP degree; zero when this execution is not fixed head.
 * @throws std::invalid_argument For unsupported source, topology, coordinate or backend.
 */
int fixedHeadParticipants(const ModelMemoryProfile &profile,const DevicePlanConfig &cfg)
{
    if(!cfg.ngram_execution_policy || !cfg.ngram_execution_policy->isFixedHeadSharded())return 0;
    cfg.ngram_execution_policy->validate();
    const int p=cfg.total_shards;
    if (cfg.ngram_execution_policy->isCPUFixedHeadSharded())
    {
        if (!profile.flash_next || profile.flash_next->ple_heads != 16 ||
            profile.flash_next->ple_head_offsets.size() != 16 ||
            profile.flash_next->ple_head_vocab_sizes.size() != 16 ||
            cfg.ngram_tp_topology != ImmutableRowTableTPTopology::HomogeneousFullMainGlobalCPU ||
            !cfg.device.is_cpu() || p < 2 || p > 16 || (16 % p) != 0 ||
            cfg.shard_index < 0 || cfg.shard_index >= p ||
            cfg.first_layer != 0 || cfg.last_layer != profile.mainLayerCount() - 1 ||
            cfg.batch_size < 1 ||
            cfg.execution_role != DeviceExecutionMemoryRole::ContinuationGraph)
            throw std::invalid_argument(
                "CPU fixed-head lookup requires full-main global CPU TP with degree dividing 16 (2/4/8/16)");
        return p;
    }
    if(!profile.flash_next || profile.mainLayerCount()!=48 || profile.flash_next->ple_heads!=16 ||
       profile.flash_next->ple_head_offsets.size()!=16 || profile.flash_next->ple_head_vocab_sizes.size()!=16 ||
       cfg.ngram_tp_topology!=ImmutableRowTableTPTopology::HomogeneousFullMainRankLocal ||
       !cfg.device.is_gpu() || (p!=2 && p!=4 && p!=8) || cfg.shard_index<0 || cfg.shard_index>=p ||
       cfg.first_layer!=0 || cfg.last_layer!=profile.mainLayerCount()-1 || cfg.batch_size!=1 ||
       cfg.execution_role!=DeviceExecutionMemoryRole::ContinuationGraph || cfg.local_pipeline_backend ||
       !cfg.captured_pipeline_boundaries.empty() || cfg.pipeline_native_activation_fanout || cfg.native_pipeline_byte_endpoints || !cfg.local_tp_backend ||
       *cfg.local_tp_backend!=(cfg.device.is_cuda()?CollectiveBackendType::NCCL:CollectiveBackendType::RCCL))
        throw std::invalid_argument("Fixed head lookup requires actual homogeneous full-main native rank-local GPU TP degree2/4/8");
    return p;
}
/**
 * @return BodyLimits::counted_pieces for this model.
 *
 * DeepSeek-V4 prompt kernels read their live row count directly (minimum tileRows = 16).
 * Single- and multi-GPU CUDA QFN persistent prefill megakernels (RetainedCUDAPrefillGDN/QSA/HCFFN)
 * and paged KV/QSA/PLE stages also consume piece->rows dynamically, so a 32-row floor lets any
 * 1..512-token prompt chunk run in one single prefill launch without power-of-2 tail fragmentation
 * and eliminates unused 2/4/8/16 piece graph captures.
 */
std::uint32_t servingCountedPieces(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg)
{
    if (profile.deepseek_v4) return deepseek4::SharedFP8Geometry::tileRows;
    if (profile.flash_next && cfg.device.is_cuda() && cfg.cuda_qfn_persistent_megakernels) return 32u;
    return 0u;
}
/** @return Whether a GPU serving session uses mixed-width DSpark block verification bodies. */
bool servingMixedBlockVerify(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg)
{
    return profile.deepseek_v4 && cfg.gpu_serving_request && cfg.gpu_serving_request->drafts > 0 &&
        cfg.dspark_cuda && cfg.dspark_cuda->weights().manifest().method() != DrafterMethod::LearnedNextN;
}
/** @return Dynamically computed decode body row cap for this serving session (Issue #163). */
std::uint32_t servingMostBodyRows(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg)
{
    const auto &request = *cfg.gpu_serving_request;
    return computeServingBodyRows(profile, static_cast<std::uint32_t>(std::max(1, request.seats)),
        static_cast<std::uint32_t>(std::max(0, request.drafts)), servingMixedBlockVerify(profile, cfg));
}
/** @return Rows of the largest body of a GPU serving session for several requests. */
std::uint32_t servingBodyRows(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg)
{
    const auto &request = *cfg.gpu_serving_request;
    GPUServingGeometry geometry;
    geometry.most_body_rows = servingMostBodyRows(profile, cfg);
    geometry.seats = static_cast<std::uint32_t>(request.seats);
    geometry.most_drafts = static_cast<std::uint32_t>(request.drafts);
    geometry.mixed_block_verify = servingMixedBlockVerify(profile, cfg) ? 1u : 0u;
    return geometry.mostRows();
}
/** @brief Hidden rows of a pooled MTP server that wait for the token after them. */
CPUServingMTPGeometry servingMTPState(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg)
{
    return {.seats = cfg.batch_size, .verifier_rows = cfg.packed_cpu_serving_request->mtp_verifier_rows,
        .residual_width = profile.flash_next ? static_cast<int>(profile.flash_next->residual_width) : profile.d_model,
        .origin = profile.flash_next ? MTPShiftedCacheOrigin::VisibleZeroHiddenTokenZero : MTPShiftedCacheOrigin::SuccessorPairsOnly};
}

/** @return Same resident graph row capacity used by the complete device plan. */
int ngramActivationRows(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg)
{
    const int context = cfg.max_seq_len > 0 ? cfg.max_seq_len : profile.max_seq_len;
    int rows = cfg.activation_seq_len > 0 ? cfg.activation_seq_len : context;
    if (context > 0) rows = std::min(rows, context);
    return std::max(1, rows);
}
/** @brief Exact tier-specific bytes for one retained PLE continuation lane. */
struct NgramModeMemory
{
    std::size_t arena = 0, mapped = 0, terminal = 0;
};
/**
 * @brief Read the same combined request used by actual terminal registration.
 * @param cfg Source-authored input; a resolved placement is authoritative.
 * @return Whether this original consumer retains the combined local-cache arm.
 */
bool hasLocalHotTerminalObservation(const DevicePlanConfig& cfg)
{
    if(cfg.ngram_table_placement)
        return cfg.ngram_table_placement->isGPUAdaptive() &&
            cfg.ngram_table_placement->gpuAdaptiveRequest().local_hot_cache.has_value();
    return cfg.ngram_execution_policy && cfg.ngram_execution_policy->isGPUAdaptive() &&
        cfg.ngram_execution_policy->gpu_adaptive.local_hot_cache.has_value();
}
/** @return Source-owned tier delta, independent of table payload/placement decisions. */
NgramModeMemory ngramModeMemory(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg,
    ImmutableRowLookupExecution storage)
{
    if (!ownsNgramLookup(profile, cfg)) return {};
    if (!profile.flash_next)
    {
        // The model's own arena layout already declares the ids, native rows and decoded rows of a host lookup.
        if (storage != ImmutableRowLookupExecution::HostProvider)
            throw std::invalid_argument("This model reads its ngram table on the host only");
        if (cfg.device.is_cpu()) return {};
        // A card receives the rows of one prompt chunk at a time, for all reading layers together, over one mapped lookup lane.
        const auto table = immutableRowTableDescription(profile);
        const auto ids = checkedMultiply(checkedMultiply(table->rows_per_token, table->reader_layers.size(), "n-gram ids of one token"),
                                         static_cast<std::size_t>(ngramActivationRows(profile, cfg)), "n-gram ids of one chunk");
        const auto layout = qwen4exp::ImmutableLookupLayout::create((ids + 15u) / 16u * 16u, table->row_bytes);
        return {0u, qwen4exp::ImmutableLookupService::hostBytes(layout), GPUGraphMemoryContract::reservationBytesPerExecutable(cfg.device)};
    }
    const int rows = ngramActivationRows(profile, cfg);
    const int heads = cfg.tensor_parallel_assignment ? cfg.tensor_parallel_assignment->head_count :
        std::max(1, profile.n_heads / std::max(1, cfg.total_shards));
    const auto arena = ActivationMemoryEstimator::immutableLookupArenaBytes(profile,
        ActivationGraphMemoryGeometry{
            .ngram_lookup = storage, .batch_size = cfg.batch_size, .resident_graph_rows = rows,
            .context_tokens = cfg.max_seq_len > 0 ? cfg.max_seq_len : profile.max_seq_len,
            .local_n_heads = heads, .first_layer = cfg.first_layer, .last_layer = cfg.last_layer,
            .total_shards = cfg.total_shards, .mtp_target_query_rows = cfg.mtp_target_query_rows,
            .retained_mtp_candidate_rows = cfg.mtp_enabled ? cfg.mtp_target_query_rows : 0,
            .generation_request_capacity = cfg.generation_request_capacity,
            .ngram_fixed_head_participants =
                storage == ImmutableRowLookupExecution::FixedHeadShardGPU
                    ? (fixedPLEPipeline(cfg)
                           ? static_cast<int>(fixedPLEPipeline(cfg)->consumers().size())
                           : cfg.ngram_table_placement
                               ? static_cast<int>(cfg.ngram_table_placement->consumers().size())
                               : fixedHeadParticipants(profile, cfg))
                    : 0,
            .ngram_fixed_pipeline_local_heads = fixedPLEPipelineHeads(cfg),
            .ngram_fixed_pipeline_gathered_heads = fixedPLEPipelineGatheredHeads(cfg),
            .attention_arithmetic = cfg.attention_arithmetic,
            .attention_phase_schedule = cfg.attention_phase_schedule,
            .local_hot_terminal_observation = hasLocalHotTerminalObservation(cfg)},
        cfg.device);
    if(storage==ImmutableRowLookupExecution::AdaptiveGPUCache){
        // The legacy native adaptive mode had no named terminal host owner.
        // Combined mode gives its WHOLE pinned controller+report destination
        // one explicit declaration, not an incremental or shadow reservation.
        const auto terminalHost=hasLocalHotTerminalObservation(cfg)
            ?qwen4exp::local_hot::terminalObservationBytes(std::max(cfg.batch_size,cfg.generation_request_capacity),
                sampling_math::kDeviceGenerationControlCount):0u;
        return {arena,terminalHost,GPUGraphMemoryContract::reservationBytesPerExecutable(cfg.device)};
    }
    if (immutableRowLookupUsesNativeDeviceStorage(storage) || !cfg.device.is_gpu()) return {arena, 0u, 0u};
    const auto &g = *profile.flash_next;
    const auto flattened = checkedMultiply(static_cast<std::size_t>(cfg.batch_size),
        static_cast<std::size_t>(rows), "native lookup flattened graph rows");
    const auto ids = checkedMultiply(flattened, g.ple_heads, "native lookup ID capacity");
    const auto layout = qwen4exp::ImmutableLookupLayout::create(ids, g.ple_table_row_bytes);
    return {arena, qwen4exp::ImmutableLookupService::hostBytes(layout),
        GPUGraphMemoryContract::reservationBytesPerExecutable(cfg.device)};
}

/**
 * @brief Project the actual common activation descriptor shared by base admission and wire proof.
 * @param profile Canonical source geometry.
 * @param cfg One exact continuation graph instance.
 * @param storage Concrete mode when resolved; absent for the common pre-table arena.
 * @return The same typed geometry consumed by ActivationMemoryEstimator.
 */
ActivationGraphMemoryGeometry continuationActivationGeometry(const ModelMemoryProfile &profile,
    const DevicePlanConfig &cfg,std::optional<ImmutableRowLookupExecution> storage)
{
    const bool replicated=std::find(cfg.additional_weight_sets.begin(),cfg.additional_weight_sets.end(),
        AdditionalPersistentWeightSet::ReplicatedDenseDecode)!=cfg.additional_weight_sets.end();
    int heads=cfg.tensor_parallel_assignment?cfg.tensor_parallel_assignment->head_count:profile.n_heads;
    int dff=cfg.tensor_parallel_assignment?cfg.tensor_parallel_assignment->d_ff_count:profile.d_ff;
    int kv=cfg.tensor_parallel_assignment?cfg.tensor_parallel_assignment->kv_head_count:
        (cfg.local_kv_heads>0?cfg.local_kv_heads:profile.n_kv_heads);
    if(cfg.total_shards>1 && !cfg.tensor_parallel_assignment)
    {heads=std::max(1,profile.n_heads/cfg.total_shards);dff=std::max(1,profile.d_ff/cfg.total_shards);}
    if(replicated){heads=profile.n_heads;dff=profile.d_ff;kv=profile.n_kv_heads;}
    if(cfg.total_shards>1 && cfg.local_kv_heads<=0 && !cfg.tensor_parallel_assignment)
        kv=std::max(1,profile.n_kv_heads/cfg.total_shards);
    return {.ngram_lookup = storage,
            .batch_size = cfg.batch_size,
            .resident_graph_rows = ngramActivationRows(profile, cfg),
            .context_tokens = cfg.max_seq_len > 0 ? cfg.max_seq_len : profile.max_seq_len,
            .prefix_slots = cfg.prefix_cache.enabled ? cfg.prefix_cache.slots.value_or(0) : 0,
            .paged_serving_state = cfg.packed_cpu_serving_request.has_value() || (cfg.gpu_serving_request && (profile.deepseek_v4 || profile.flash_next)),
            .local_d_ff = dff,
            .local_n_heads = heads,
            .local_n_kv_heads = kv,
            .local_vocab = replicated ? profile.vocab_size
                                      : (cfg.tensor_parallel_assignment
                                             ? cfg.tensor_parallel_assignment->vocab_count
                                             : 0),
            .replicated_dense_decode = replicated,
            .first_layer = cfg.first_layer,
            .last_layer = cfg.last_layer >= 0 ? cfg.last_layer : profile.n_layers - 1,
            .total_shards = cfg.total_shards,
            .shard_index = cfg.shard_index,
            .shared_tp_assignment = cfg.tensor_parallel_assignment,
            .routed_compute_policy = cfg.routed_compute_policy,
            .gpu_expert_intermediate_tiling = cfg.gpu_expert_intermediate_tiling,
            .routed_projection_workspace = cfg.routed_projection_workspace,
            .mtp_target_query_rows = cfg.mtp_target_query_rows,
            .serving_pair_rows = cfg.gpu_serving_request && cfg.gpu_serving_request->drafts ? static_cast<int>(cfg.gpu_serving_request->geometry.chunk_tokens) : 0,
            .retained_mtp_candidate_rows = cfg.mtp_enabled ? cfg.mtp_target_query_rows : 0,
            .mtp_terminal_logits_layout =
                replicated ? MTPTerminalLogitsLayout::FullVocabularyPerParticipant
                           : cfg.mtp_terminal_logits_layout,
            .generation_request_capacity = cfg.generation_request_capacity,
            .ngram_fixed_head_participants =
                storage == ImmutableRowLookupExecution::FixedHeadShardGPU
                    ? (fixedPLEPipeline(cfg)
                           ? static_cast<int>(fixedPLEPipeline(cfg)->consumers().size())
                           : cfg.ngram_table_placement
                               ? static_cast<int>(cfg.ngram_table_placement->consumers().size())
                               : fixedHeadParticipants(profile, cfg))
                    : 0,
            .ngram_fixed_pipeline_local_heads = storage ? fixedPLEPipelineHeads(cfg) : 0,
            .ngram_fixed_pipeline_gathered_heads = storage ? fixedPLEPipelineGatheredHeads(cfg) : 0,
            .ngram_fixed_pipeline_scratch_words = fixedPLEPipelineScratch(profile, cfg),
            .attention_arithmetic = cfg.attention_arithmetic,
            .attention_phase_schedule = cfg.attention_phase_schedule,
            .mtp_shifted_kv_head_layout = cfg.mtp_shifted_kv_head_layout,
            .local_hot_terminal_observation = hasLocalHotTerminalObservation(cfg),
            .indexer_storage = deepseek4::indexerStorage(cfg.deepseek_v4_resolved_routed_prefill_arithmetic)};
}
/** @return Source-owned worker label from the original policy and concurrent topology. */
DeviceId ngramIOConsumer(const DevicePlanConfig& cfg)
{
    const auto* policy = cfg.ngram_execution_policy ? &*cfg.ngram_execution_policy : nullptr;
    if (!policy) return cfg.device;
    const auto count = cfg.ngram_table_placement && cfg.ngram_table_placement->isGPUAdaptive()
        ? cfg.ngram_table_placement->gpuAdaptiveLayout().consumers().size()
        : static_cast<std::size_t>(std::max(1, cfg.total_shards));
    return policy->lookupIOConsumer(cfg.device, count);
}
/**
 * @brief Price the existing ordinary hosted boundary's one ordering event.
 * @param cfg Exact consumer, associated table NUMA allocator and original native CPU0 source observation.
 * @param execution Actual lookup arm, never pooled adaptive geometry.
 * @return Its closed one-event program, or no contribution for native/CPU lookup.
 */
PhysicalMemoryPlan hostedLookupRuntimeBOM(const DevicePlanConfig& cfg,ImmutableRowLookupExecution execution)
{
    if(!cfg.device.is_gpu())return {};
    switch(execution) {
    case ImmutableRowLookupExecution::HostProvider:
    case ImmutableRowLookupExecution::AdaptiveGPUCache:break;
    case ImmutableRowLookupExecution::ResidentGPU:
    case ImmutableRowLookupExecution::FixedHeadShardGPU:
    case ImmutableRowLookupExecution::FixedHeadShardCPU:return {};
    default:throw std::invalid_argument("Unknown lookup ordering execution arm");
    }
    if(!cfg.associated_host_memory || !cfg.associated_host_memory->valid() ||
       !cfg.associated_host_memory->device.is_cpu() || cfg.associated_host_memory->world_rank!=cfg.world_rank)
        throw std::invalid_argument("Hosted lookup ordering requires its original CPU observation");
    requireCanonicalImmutableHostObservation(*cfg.associated_host_memory);
    // Native and table storage share canonical CPU0. NUMA affinity is an
    // execution policy, never another physical bank or a relabeled capacity.
    const auto& nativeHost=cfg.native_context_preparation
        ? cfg.native_context_preparation->originalResource(DeviceId::cpu()) : *cfg.associated_host_memory;
    if(!nativeHost.valid() || nativeHost.device!=DeviceId::cpu() || nativeHost.world_rank!=cfg.world_rank)
        throw std::invalid_argument("Hosted lookup requires its original CPU0 native-host observation, independent of table NUMA storage");
    if(!cfg.retained_host_services)throw std::logic_error("Hosted lookup has no original pre-quota CPU service declaration");
    PhysicalMemoryPlanBuilder runtime(cfg.retained_host_services->bom({cfg.world_rank,ngramIOConsumer(cfg),RetainedHostServiceRole::ImmutableLookupIO},nativeHost));
    if(execution==ImmutableRowLookupExecution::HostProvider){
        const auto ordering=cfg.native_ordering_events.bom(NativeOrderingEventProgram::lookupSubmissionRetirement(),
            nativeHost,cfg.deviceResource());
        for(const auto& bom:ordering.resources())runtime.add(bom);
    }
    return runtime.build();
}
/**
 * @brief Project one source-owned mandatory execution alternative.
 * @param profile Existing original source metadata.
 * @param cfg Exact retained PLE consumer geometry and observed allocators.
 * @param storage Concrete mutually exclusive execution mode.
 * @return Execution BOM only, without the original bulk table payload.
 * @throws std::invalid_argument For a hosted GPU consumer without its exact host.
 */
PhysicalMemoryPlan ngramExecutionArm(const ModelMemoryProfile &profile,const DevicePlanConfig &cfg,
    ImmutableRowStorage storage)
{
    auto execution=immutableRowLookupExecution(storage);
    if(cfg.ngram_execution_policy && cfg.ngram_execution_policy->isCPUFixedHeadSharded())
    {
        if(storage!=ImmutableRowStorage::RAM)
            throw std::invalid_argument("CPU fixed-head execution requires RAM storage");
        (void)fixedHeadParticipants(profile,cfg);
        execution=ImmutableRowLookupExecution::FixedHeadShardCPU;
    }
    else if(cfg.ngram_execution_policy && cfg.ngram_execution_policy->isGPUFixedHeadSharded())
    {
        if(storage!=ImmutableRowStorage::VRAM)
            throw std::invalid_argument("Fixed head execution cannot enter a hosted tier arm");
        if (!fixedPLEPipeline(cfg))
            (void)fixedHeadParticipants(profile,cfg);
        execution=ImmutableRowLookupExecution::FixedHeadShardGPU;
    }
    if(cfg.ngram_execution_policy && cfg.ngram_execution_policy->isGPUAdaptive())
    {
        if(storage!=ImmutableRowStorage::VRAM)throw std::invalid_argument("GPU adaptive execution cannot become whole mmap/RAM");
        requireGPUAdaptiveDomain(profile,cfg);execution=ImmutableRowLookupExecution::AdaptiveGPUCache;
    }
    const auto costs=ngramModeMemory(profile,cfg,execution);
    const PhysicalMemoryResource resource=cfg.deviceResource();
    PhysicalMemoryPlanBuilder builder;
    builder.add(resource,PhysicalMemoryOwner::ActivationArena,costs.arena)
        .add(resource,PhysicalMemoryOwner::NativeGraphExecutable,costs.terminal);
    if(costs.mapped)
    {
        if(!cfg.associated_host_memory || !cfg.associated_host_memory->valid() ||
            !cfg.associated_host_memory->device.is_cpu() || cfg.associated_host_memory->world_rank!=cfg.world_rank)
            throw std::invalid_argument("Mandatory hosted lookup execution requires its exact associated host allocator");
        builder.add(*cfg.associated_host_memory,PhysicalMemoryOwner::ImmutableLookupStaging,costs.mapped);
    }
    const auto ordering=hostedLookupRuntimeBOM(cfg,execution);
    for(const auto& bom:ordering.resources())builder.add(bom);
    return builder.build();
}
/**
 * @brief Price mandatory execution before rows or expert quotas consume capacity.
 * @param profile Existing original source metadata.
 * @param cfg Exact consumer geometry carrying the lossless requested policy.
 * @return Canonical per-owner bound of the requested exclusive execution arms.
 * @throws std::invalid_argument For malformed policy or ineligible explicit mode.
 */
PhysicalMemoryPlan ngramExecutionEnvelope(const ModelMemoryProfile &profile,const DevicePlanConfig &cfg)
{
    if(!ownsNgramLookup(profile,cfg) || !cfg.ngram_execution_policy) return {};
    cfg.ngram_execution_policy->validate();
    std::vector<PhysicalMemoryPlan> alternatives;
    switch(cfg.ngram_execution_policy->storage)
    {
    case ImmutableRowStoragePreference::Automatic:
        if(cfg.device.is_gpu())alternatives.push_back(ngramExecutionArm(profile,cfg,ImmutableRowStorage::VRAM));
        alternatives.push_back(ngramExecutionArm(profile,cfg,ImmutableRowStorage::RAM));
        alternatives.push_back(ngramExecutionArm(profile,cfg,ImmutableRowStorage::MemoryMapped));
        break;
    case ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD:
        requireGPUAdaptiveDomain(profile,cfg);
        alternatives.push_back(ngramExecutionArm(profile,cfg,ImmutableRowStorage::VRAM));break;
    case ImmutableRowStoragePreference::VRAM:
        if(!cfg.device.is_gpu())throw std::invalid_argument("Explicit VRAM lookup requires a GPU consumer");
        alternatives.push_back(ngramExecutionArm(profile,cfg,ImmutableRowStorage::VRAM));break;
    case ImmutableRowStoragePreference::RAM:
        alternatives.push_back(ngramExecutionArm(profile,cfg,ImmutableRowStorage::RAM));break;
    case ImmutableRowStoragePreference::HostAdaptiveRAMSSD:
    case ImmutableRowStoragePreference::MemoryMapped:
        alternatives.push_back(ngramExecutionArm(profile,cfg,ImmutableRowStorage::MemoryMapped));break;
    }
    // These alternatives describe one immutable table mode and cannot execute
    // concurrently. Existing PMA envelope arithmetic is the sole byte authority.
    return PhysicalMemoryPlanBuilder{}.addMutuallyExclusive(alternatives).build();
}
/** @brief Append one consumer's execution while retaining each original source worker once. */
void appendNgramExecution(PhysicalMemoryPlanBuilder& target, const PhysicalMemoryPlan& contribution,
    const DevicePlanConfig& cfg, std::set<std::tuple<int, std::string>>& workers)
{
    const bool first = workers.emplace(cfg.world_rank, ngramIOConsumer(cfg).toString()).second;
    for (const auto& row : contribution.resources())
        for (std::size_t index = 0; index < PhysicalMemoryBOM::ownerCount(); ++index) {
            const auto owner = static_cast<PhysicalMemoryOwner>(index);
            if (!first && (owner == PhysicalMemoryOwner::RetainedHostServiceStorage ||
                owner == PhysicalMemoryOwner::RetainedHostServiceRuntime)) continue;
            target.add(row.resource(), owner, row.bytes(owner));
        }
}
} // anonymous namespace

namespace {
/** @brief Shared role selection; adapters supply immutable topology/evidence, never another policy. */
std::shared_ptr<const RetainedHostServiceDeclarations> declareHostServiceRoles(
    const ModelMemoryProfile& profile,std::vector<DevicePlanConfig>& configs,int rank,
    const std::optional<MoEOverlayHostServiceContract>& topology,const RetainedHostServiceBudgetProjection* projection){
    RetainedHostServiceDeclarations::Builder builder(rank);
    const auto add=[&](RetainedHostServiceInstance key){if(projection)builder.addProjected(key,*projection);else builder.addOriginal(key);};
    std::vector<RetainedHostServiceInstance> groupedSources;
    for(const auto& cfg:configs){
        if(cfg.world_rank!=rank)throw std::logic_error("CPU service declaration mixed physical ranks");
        if(cfg.device.is_gpu()&&ownsNgramLookup(profile,cfg)&&cfg.ngram_execution_policy){
            const auto storage=cfg.ngram_execution_policy->storage;
            if(storage!=ImmutableRowStoragePreference::VRAM){
                const RetainedHostServiceInstance instance{rank, ngramIOConsumer(cfg), RetainedHostServiceRole::ImmutableLookupIO};
                const bool sharedSource=cfg.ngram_execution_policy->isGPUAdaptive() && cfg.total_shards>1;
                if (!sharedSource || std::find(groupedSources.begin(),groupedSources.end(),instance)==groupedSources.end()) {
                    add(instance);
                    if(sharedSource)groupedSources.push_back(instance);
                }
            }
        }
        if(topology&&cfg.execution_role==DeviceExecutionMemoryRole::ContinuationGraph&&
           topology->requiresExecutorService(rank,cfg.device,cfg.local_tp_backend?cfg.total_shards:1,cfg.shard_index)){
            add({rank,cfg.device,RetainedHostServiceRole::ExecutorParentTicket});
        }
    }
    const auto declarations=std::move(builder).freeze();
    for(auto& cfg:configs)cfg.retained_host_services=declarations;
    return declarations;
}
/** @return Whether the authored candidate contains captured continuation roles needing transport classification. */
bool needsHostServiceTopology(const std::vector<DevicePlanConfig>& configs,const MoERoutedExpertPlacementPlan* routed){
    return routed&&routed->usesExpertOverlayAuthority()&&std::any_of(configs.begin(),configs.end(),[](const auto& cfg){return cfg.device.is_gpu()&&cfg.execution_role==DeviceExecutionMemoryRole::ContinuationGraph;});
}
}
std::shared_ptr<const RetainedHostServiceDeclarations> MemoryPlanner::declareRetainedHostServices(
    const ModelMemoryProfile& profile,std::vector<DevicePlanConfig>& configs,int rank,
    const MoERoutedExpertPlacementPlan* routed,const IMPIContext* world){
    std::optional<MoEOverlayHostServiceContract> topology;
    if(needsHostServiceTopology(configs,routed)){
        if(!world)throw std::logic_error("CPU service declaration requires original routed physical topology");
        const auto participants=MoEExpertOwnerMap::declaredParticipants(*routed,{.reject_tensor_sharded_domains=false});
        topology=MoEOverlayHostServiceContract::resolve(*routed,participants,*world);
    }
    return declareHostServiceRoles(profile,configs,rank,topology,nullptr);
}
std::shared_ptr<const RetainedHostServiceDeclarations> MemoryPlanner::declareRetainedHostServices(
    const ModelMemoryProfile& profile,std::vector<DevicePlanConfig>& configs,int rank,
    const MoERoutedExpertPlacementPlan* routed,const ClusterInventory& inventory,const RetainedHostServiceBudgetProjection& projection){
    std::optional<MoEOverlayHostServiceContract> topology;
    if(needsHostServiceTopology(configs,routed)){
        const auto participants=MoEExpertOwnerMap::declaredParticipants(*routed,{.reject_tensor_sharded_domains=false});
        topology=MoEOverlayHostServiceContract::resolve(*routed,participants,inventory);
    }
    return declareHostServiceRoles(profile,configs,rank,topology,&projection);
}

/** @brief Setup-only object identities; this is never a byte or allocation ledger. */
struct MemoryPlanner::SharedOwnerIdentities
{
    std::set<std::tuple<int,std::string,RetainedHostServiceRole>> host_service_instances; ///< Typed physical instance identities, never capacity counters.
    std::set<std::tuple<int,DeviceType,int>> planning_native_contexts; ///< Immutable original endpoint identity only.
    std::set<std::tuple<int,DeviceType,int>> native_collective_devices; ///< Cards whose collective library is already in the plan.
    std::set<const PhysicalMemoryAuthority*> native_context_sources; ///< Immutable source identity deduplication, never another capacity ledger.
    std::map<std::pair<int,DeviceId>,size_t> native_weight_source_windows; ///< One immutable serialized source-window maximum per original CPU allocator.
    std::set<std::pair<int, std::string>> prefix_archives;
    std::set<std::pair<int, std::string>> read_ahead_contexts; ///< Actual single-parent concurrency groups; variants share one entry, never another ledger.
    std::set<std::pair<int, std::string>> native_table_allocators; ///< One host table or one resident copy per GPU PLE consumer.
    std::map<std::pair<int,std::string>,PhysicalMemoryPlan> gpu_adaptive_grouped; ///< Complete immutable concurrent source/channel BOM, never a live ledger.
    std::map<std::pair<int,std::string>,AdaptiveImmutableLookupGeometry> gpu_adaptive; ///< Source-owned shared domain BOM, never live capacity state.
    std::map<std::pair<int,std::string>,CpuAdaptiveImmutableRowCacheGeometry> host_adaptive; ///< Immutable shared source/request geometry, never a byte ledger.
};

/**
 * @brief Price one group's distinct owners inside a complete planning transaction.
 * @param profile Immutable complete source metadata.
 * @param device_configs This group's actual retained graph owners.
 * @param shared Archive identities already owned by earlier groups.
 * @return Fixed contribution; shared archive scratch is emitted only once.
 *
 * The set records object identity, never byte capacity or live allocation state.
 * Only MemoryPlanner owns its lifetime and no caller can reset it between groups.
 */
PagedKVInstancePlan MemoryPlanner::planGPUServingLowerTier(const ModelMemoryProfile &profile, const DevicePlanConfig &cfg, const GPUServingGeometry &session,
    KVStorageFormat format, int context, MemoryPlan &result)
{
    if (!cfg.associated_host_memory) throw std::logic_error("RAM below a GPU serving session needs the memory of its host");
    const auto &resource = *cfg.associated_host_memory;
    const auto &request = *cfg.gpu_serving_request;
    auto host = std::ranges::find_if(result.devices, [&](const DeviceMemoryPlan &row) { return row.bom().resource().sameAllocator(resource); });
    PhysicalMemoryBOMBuilder mandatory = host == result.devices.end() ? PhysicalMemoryBOMBuilder(resource) : PhysicalMemoryBOMBuilder(host->bom());
    // Pinned memory of each card for one copy in each direction: pages, recurrent state and logits.
    const std::size_t logits = profile.vocab_size * sizeof(float), state_bytes = session.cards * session.state_bytes;
    const std::size_t copy = session.staging_pages * session.pages.frame_bytes + (session.state_bytes + 255u) / 256u * 256u + logits;
    // A group puts the parts of its cards together, so that the tier sees one page.
    const std::size_t joined = session.cards > 1u ? session.cards * (session.staging_pages * session.pages.frame_bytes + session.state_bytes) + logits : 0u;
    mandatory.add(PhysicalMemoryOwner::PrefixArchiveStaging, 2 * session.cards * copy + joined);
    const auto before = mandatory.build();

    auto limits = *request.lower_tier;
    const auto host_ngram_reserve = [&]() -> std::size_t {
        std::size_t reserve = cfg.post_plan_host_admission_reserve_bytes;
        if (ownsNgramLookup(profile, cfg) && !cfg.ngram_table_placement)
        {
            const ImmutableRowTablePolicy ngram_pol =
                cfg.ngram_execution_policy.value_or(ImmutableRowTablePolicy{});
            std::optional<ImmutableRowStorage> host_storage;
            switch (ngram_pol.storage)
            {
            case ImmutableRowStoragePreference::Automatic:
            case ImmutableRowStoragePreference::MemoryMapped:
                host_storage = ImmutableRowStorage::MemoryMapped;
                break;
            case ImmutableRowStoragePreference::RAM:
                host_storage = ImmutableRowStorage::RAM;
                break;
            case ImmutableRowStoragePreference::VRAM:
            case ImmutableRowStoragePreference::HostAdaptiveRAMSSD:
            case ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD:
                break;
            }
            if (host_storage)
            {
                const auto concrete = ImmutableRowTableStoragePolicy::forStorage(
                    *host_storage);
                reserve = checkedAdd(reserve,
                    ImmutableRowTable::physicalBytesForNativeExtent(ngramExtent(profile).nativeBytes(), concrete),
                    "GPU serving lower-tier host ngram reserve");
            }
        }
        return reserve;
    }();
    const std::size_t raw_remaining = before.remainingBytes();
    const std::size_t remaining = raw_remaining > host_ngram_reserve ? (raw_remaining - host_ngram_reserve) : 0u;
    const std::size_t budget = limits.pool_cap_bytes ? std::min(limits.pool_cap_bytes, remaining) : remaining;
    const std::size_t seats = session.seats, records = seats + limits.idle_prefixes;
    const bool terminal = cfg.prefix_cache.terminal_state == PrefixCacheTerminalStateMode::On;
    const std::size_t terminal_rows = terminal ? std::min(records, seats + budget / 64 / logits) : 0u;
    const auto root = [&](std::size_t floats) { return floats ? CPUStorageRoot<float>(floats, PhysicalMemoryOwner::PrefixHostTier, resource.device).physicalBytes() : 0u; };
    // Hybrid recurrent states (e.g. GDN) can be tens of MiB each while KV pages stay compact.
    // Allow recurrent checkpoint images up to half the lower-tier RAM budget (while still preserving
    // room for terminal logits and at least one full-context request of KV pages) so concurrent
    // multi-turn seats and sparse prefix frontiers do not thrash a 2*seats+1 minimum image pool.
    std::size_t images = 0;
    if (state_bytes)
    {
        const PooledCheckpointPolicy policy{request.geometry.page_tokens, terminal, false};
        const std::size_t terminal_bytes = root(terminal_rows * profile.vocab_size);
        const std::size_t one_request_kv = static_cast<std::size_t>(session.pagesPerRequest()) * session.joinedPages().frame_bytes;
        const std::size_t kv_floor = one_request_kv + one_request_kv / 8 + (std::size_t(1) << 20);
        const std::size_t state_budget = budget > terminal_bytes + kv_floor
            ? std::min(budget / 2, budget - terminal_bytes - kv_floor)
            : budget / 4;
        images = std::max(2 * seats + 1, std::min(records * policy.imagesPerRecord(context), state_budget / state_bytes));
    }
    const std::size_t kept = root(terminal_rows * profile.vocab_size) + root(images * (state_bytes / sizeof(float)));
    if (kept >= budget)
        throw PhysicalMemoryCapacityExhausted("The RAM of the prefix cache (" + std::to_string(budget >> 20) + " MiB) cannot hold the recurrent states and logits of " +
            std::to_string(seats) + " requests (" + std::to_string(kept >> 20) + " MiB); raise --prefix-cache-ram-budget-mb, lower --parallel, or use --prefix-cache-storage device");
    if (limits.pool_cap_bytes || host_ngram_reserve) limits.pool_cap_bytes = budget - kept;
    PhysicalMemoryBOMBuilder with_states(before);
    if (kept) with_states.add(PhysicalMemoryOwner::PrefixHostTier, kept);

    // The sections of a page are those of the GPU, so that a page is the same wherever it lies.
    ServingPageContent content;
    content.format = format;
    for (const auto &section : session.joinedPages().sections)
        content.main.push_back({.row_bytes = section.row_bytes, .lead_bytes = section.lead_bytes, .row_tokens = static_cast<int>(section.row_tokens)});
    auto roles = planPackedCPUServing(with_states.build(), limits, request.geometry, static_cast<int>(seats), context, content);
    if (!roles)
        throw PhysicalMemoryCapacityExhausted("RAM cannot hold the KV pages of one request with a full context beside the prefix cache; raise --prefix-cache-ram-budget-mb "
            "or use --prefix-cache-storage device");
    auto &pool = roles->main;
    pool.terminal_rows = terminal_rows;
    pool.recurrent_checkpoint_images = images;
    pool.recurrent_image_bytes = state_bytes;
    pool.retained_state_bytes = kept;
    with_states.add(PhysicalMemoryOwner::KVCache, pool.total_bytes);
    DeviceMemoryPlan complete(with_states.build(), context, 1);
    if (host == result.devices.end()) result.devices.push_back(std::move(complete)); else *host = std::move(complete);
    return std::move(pool);
}

MemoryPlan MemoryPlanner::planOwnerGroup(
    const ModelMemoryProfile& profile,
    const std::vector<DevicePlanConfig>& device_configs,
    SharedOwnerIdentities &shared)
{
    MemoryPlan result;
    result.devices.reserve(device_configs.size());
    std::vector<std::pair<int, int>> packed_heads_per_device(device_configs.size(), {0, 0}); ///< (main_kv_heads, mtp_kv_heads) per packed CPU participant.
    std::optional<GPUServingAttention> gpu_serving_attention; ///< What the pages of a serving session on a GPU hold.
    std::optional<ModelServingState> gpu_serving_own_state;   ///< Instead of it, for a model that keeps its attention state itself.
    GPUServingSparseSeatState gpu_sparse_seat_state{};        ///< Sparse QSA/PLE per-seat state (Qwen4Exp) alongside GDN.
    int gpu_serving_cards = 0;                                ///< Participants of the session; each has the same share of every layer.
    std::size_t gpu_seat_state_bytes = 0;                     ///< Recurrent state of one of its seats, in one image.
    int gpu_seat_state_layers = 0;
    auto &accounted_prefix_archives = shared.prefix_archives;

    struct PendingCpuSsdCache
    {
        int world_rank = 0;
        DeviceId device = DeviceId::cpu();
        int first_layer = 0;
        int last_layer = -1;
        PhysicalMemoryResource resource;
        MoERoutedExpertStoragePolicy policy;
        CPUStoragePlacement placement = CPUStoragePlacement::local();
        int max_seq = 0;
        int activation_seq = 0;
        std::vector<MoERoutedExpertStorageLayerSpec> layer_specs;
    };
    std::vector<PendingCpuSsdCache> pending_cpu_ssd_caches;
    std::map<std::pair<int, std::string>, std::size_t> post_plan_ngram_host_reserve;
    std::map<std::pair<int, std::string>, std::size_t> post_plan_extra_host_reserve;

    /*
     * openShared() retains one archive object, lock domain, and scratch buffer
     * for a model archive on each MPI rank.  Several local GPU participants
     * may reference that same physical host allocation, so price its archive
     * key once rather than inventing one scratch per logical device plan.
     */
    for (const auto& cfg : device_configs)
    {
        PhysicalMemoryPlan native_context_bom;
        if(cfg.planning_native_context_birth){
            if(cfg.native_context_preparation || !cfg.associated_host_memory)
                throw std::invalid_argument("Planning native birth requires original host and no duplicate live source");
            if(shared.planning_native_contexts.emplace(cfg.world_rank,cfg.device.type,cfg.device.ordinal).second){
                const std::array keys{*cfg.planning_native_context_birth};
                const std::array resources{cfg.deviceResource()};
                native_context_bom=planningNativeContextBOM(keys,*cfg.associated_host_memory,resources);
            }
        }
        if(cfg.native_context_preparation){
            const auto& source=cfg.native_context_preparation;
            if(source->memory()->worldRank()!=cfg.world_rank)
                throw std::logic_error("Native source mandatory plan crossed physical MPI ranks");
            if(cfg.device.is_gpu())source->requireSelectedDevice(cfg.device);
            if(!shared.native_context_sources.contains(source->memory().get())){
                // The original source retains the complete global registry so
                // native claim indices survive final admission. This output is
                // a rank-local bill: foreign zero rows must not become local
                // graph devices or sender-owned capacity-wire records.
                PhysicalMemoryPlanBuilder local;
                for(const auto& row:source->mandatoryBOM().resources()){
                    if(row.resource().world_rank!=cfg.world_rank){
                        // totalBytes includes already-resident charges. Never
                        // hide a foreign live obligation as a zero increment.
                        if(row.totalBytes()!=0)
                            throw std::logic_error("Native preparation rank-local BOM contains foreign physical charges");
                        continue;
                    }
                    local.add(row);
                }
                native_context_bom=local.build();
                // Failed validation must not mark this source as contributed.
                shared.native_context_sources.insert(source->memory().get());
            }
        }
        if(!cfg.device.is_cpu() && cfg.native_weight_load_staging)
            throw std::invalid_argument("Common CPU source staging cannot be attached to a GPU ring");
        size_t native_weight_source_staging_bytes=0;
        if(cfg.device.is_cpu() && (cfg.weight_load_staging.host_bytes || cfg.native_weight_load_staging)) {
            const auto& declared=cfg.native_weight_load_staging;
            if(!declared || !declared->maximum_units_per_window || !declared->native_bytes ||
               declared->scratch_offset<declared->native_bytes ||
               declared->scratch_bytes>declared->physical_bytes ||
               declared->scratch_offset>declared->physical_bytes-declared->scratch_bytes ||
               declared->physical_bytes!=cfg.weight_load_staging.host_bytes)
                throw std::invalid_argument("CPU source staging requires its exact original native input and scratch declaration");
            // The original common CPU source mutex holds reader and consumer
            // through final commit/raw retirement. Those declarations share a
            // maximum; independently live GPU upload rings remain additive.
            auto& maximum=shared.native_weight_source_windows[{cfg.world_rank,cfg.device}];
            if(declared->physical_bytes>maximum) {
                native_weight_source_staging_bytes=declared->physical_bytes-maximum;
                maximum=declared->physical_bytes;
            }
        }
        PhysicalMemoryPlan executor_service_bom;
        if(cfg.retained_host_services&&cfg.retained_host_services->contains({cfg.world_rank,cfg.device,RetainedHostServiceRole::ExecutorParentTicket})&&
           shared.host_service_instances.emplace(cfg.world_rank,cfg.device.toString(),RetainedHostServiceRole::ExecutorParentTicket).second){
            if(!cfg.associated_host_memory)throw std::logic_error("Executor service declaration lost original CPU0 observation");
            const auto host=cfg.native_context_preparation?cfg.native_context_preparation->originalResource(DeviceId::cpu()):*cfg.associated_host_memory;
            executor_service_bom=cfg.retained_host_services->bom({cfg.world_rank,cfg.device,RetainedHostServiceRole::ExecutorParentTicket},host);
        }
        PhysicalMemoryPlan read_ahead_bom;
        switch(cfg.ngram_lookup_schedule)
        {
        case ImmutableLookupSchedule::ConsumerScheduled:
        case ImmutableLookupSchedule::EarlyCurrentHostedCandidate:break;
        case ImmutableLookupSchedule::EarlyCurrentResidentDecodeGPUCandidate:
        {
            // This one complete native parent owns the lane across all its
            // serialized row variants. No graph/shape/expert multiplier is a
            // resource population, and concurrent unproven groups fail closed.
            // Runtime policy also passes through expert-only domains. Only
            // the actual continuation PLE consumer owns a lookup/family here.
            if(!ownsNgramLookup(profile,cfg))break;
            if(!cfg.device.is_gpu() || cfg.total_shards!=1 || cfg.mtp_enabled ||
               cfg.concurrent_workspace_owners!=1 || !cfg.ngram_execution_policy ||
               cfg.ngram_execution_policy->storage!=ImmutableRowStoragePreference::VRAM ||
               !cfg.associated_host_memory || cfg.associated_host_memory->device!=DeviceId::cpu() ||
               cfg.associated_host_memory->world_rank!=cfg.world_rank)
                throw std::invalid_argument("Resident decode read-ahead planning requires its one ordinary native parent, explicit VRAM and original CPU0 allocator");
            if(!shared.read_ahead_contexts.emplace(cfg.world_rank,cfg.device.toString()).second)
                throw std::invalid_argument("Read-ahead planning has multiple unproven concurrent parent groups on one device");
            read_ahead_bom=ReadAheadNativeResourceFamily::bom(cfg.device,*cfg.associated_host_memory,
                cfg.deviceResource());
            break;
        }
        default:throw std::invalid_argument("Unknown immutable lookup scheduling policy before physical admission");
        }
        // Validate the topology-authored owner even when capture is disabled;
        // CPU placement and unknown enum arms cannot acquire a GPU parent.
        (void)OrdinaryGenerationGraphPlan::pipelineForwardOnlyExecutableCount(
            1u, cfg.pipeline_forward_only_graph_owner);
        if (cfg.pipeline_forward_only_graph_owner == PipelineForwardOnlyGraphOwner::Participant && !cfg.device.is_gpu())
            throw std::invalid_argument("Pipeline ForwardOnly parent requires its declared GPU participant");
        const auto ngram_lookup = ngramLookup(profile, cfg);
        const bool gpu_adaptive=(cfg.ngram_table_placement && cfg.ngram_table_placement->isGPUAdaptive()) ||
            (cfg.ngram_execution_policy && cfg.ngram_execution_policy->isGPUAdaptive());
        if(gpu_adaptive && ownsNgramLookup(profile,cfg))requireGPUAdaptiveDomain(profile,cfg);
        const bool native_ngram_lookup = ngram_lookup &&
            (*ngram_lookup==ImmutableRowLookupExecution::AdaptiveGPUCache || immutableRowLookupUsesNativeDeviceStorage(*ngram_lookup));
        std::size_t native_table_bytes = 0;
        bool first_ngram_physical_owner=false;
        PhysicalMemoryPlan storage_only_bom;
        PhysicalMemoryPlan adaptive_ordering_bom;
        PhysicalMemoryPlan remote_participant_bom;
        std::size_t adaptive_request_bytes=0,adaptive_request_credit=0;
        std::size_t mixed_source_table=0,mixed_source_staging=0;
        std::size_t mixed_source_table_credit=0,mixed_source_staging_credit=0;
        const bool adaptive=(cfg.ngram_table_placement && cfg.ngram_table_placement->isHostAdaptive()) ||
            (cfg.ngram_execution_policy && cfg.ngram_execution_policy->isHostAdaptive());
        if(adaptive && ownsNgramLookup(profile,cfg) && cfg.device.is_gpu() &&
            (!cfg.associated_host_memory || !cfg.associated_host_memory->valid() ||
             !cfg.associated_host_memory->device.is_cpu() || cfg.associated_host_memory->world_rank!=cfg.world_rank))
            throw std::invalid_argument("Adaptive GPU lookup requires its exact existing rank-local host allocator");
        if (cfg.retained_immutable_local_ready_staging_bytes)
        {
            if (!cfg.ngram_table_placement || !cfg.ngram_table_placement->isGPUAdaptive() ||
                !cfg.ngram_table_placement->gpuAdaptiveRequest().local_hot_cache ||
                cfg.ngram_table_placement->gpuAdaptiveRequest().placement.mode != AdaptiveGPUCachePlacementMode::DeclaredRankLocal ||
                cfg.device != cfg.ngram_table_placement->gpuAdaptiveRequest().placement.coordinator->device())
                throw std::invalid_argument("LocalReady CPU credit belongs only to the original shared coordinator");
        }
        const bool groupedGPUAdaptive = gpu_adaptive && cfg.total_shards > 1 && cfg.ngram_execution_policy;
        if (groupedGPUAdaptive && ownsNgramLookup(profile, cfg)) {
            const auto key = std::pair{cfg.world_rank, cfg.device.toString()};
            if (shared.native_table_allocators.insert(key).second) {
                first_ngram_physical_owner = true;
                const auto& complete = shared.gpu_adaptive_grouped.at(key);
                const auto* gpu = complete.find({cfg.world_rank, cfg.device});
                const auto* host = complete.find({cfg.world_rank, DeviceId::cpu()});
                if (!gpu || !host) throw std::logic_error("Grouped lookup lost its original GPU/CPU BOM");
                native_table_bytes = gpu->bytes(PhysicalMemoryOwner::ImmutableTableStorage);
                adaptive_request_bytes = gpu->bytes(PhysicalMemoryOwner::ImmutableLookupStaging);
                adaptive_request_credit = cfg.retained_immutable_lookup_staging_bytes;
                PhysicalMemoryPlanBuilder ordering,additional,storage;
                const auto& request=cfg.ngram_execution_policy->gpu_adaptive;
                const bool sharedReaders=request.placement.mode==AdaptiveGPUCachePlacementMode::DeclaredRankLocal;
                const bool sourceOwner=!sharedReaders || cfg.device==request.placement.coordinator->device();
                const auto appendExtra=[&](const PhysicalMemoryBOM& line){
                    for(size_t i=0;i<PhysicalMemoryBOM::ownerCount();++i){
                        const auto owner=static_cast<PhysicalMemoryOwner>(i);
                        if(owner==PhysicalMemoryOwner::ImmutableTableStorage || owner==PhysicalMemoryOwner::ImmutableLookupStaging ||
                           owner==PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent)continue;
                        if(line.bytes(owner))additional.add(line.resource(),owner,line.bytes(owner));
                    }
                };
                ordering.add(gpu->resource(),PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent,
                    gpu->bytes(PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent));
                appendExtra(*gpu);
                if(sourceOwner && shared.native_table_allocators.emplace(cfg.world_rank,DeviceId::cpu().toString()).second){
                    mixed_source_table=host->bytes(PhysicalMemoryOwner::ImmutableTableStorage);
                    mixed_source_staging=host->bytes(PhysicalMemoryOwner::ImmutableLookupStaging);
                    mixed_source_table_credit=cfg.retained_immutable_source_table_bytes;
                    mixed_source_staging_credit=retainedNgramHostStagingCredit(profile,cfg,mixed_source_staging);
                    ordering.add(host->resource(),PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent,
                        host->bytes(PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent));
                    appendExtra(*host);
                }
                if(sourceOwner)for(const auto& line:complete.resources()){
                    const auto resourceKey=std::pair{line.resource().world_rank,line.resource().device.toString()};
                    if(line.resource().device.is_gpu() && !shared.gpu_adaptive_grouped.contains(resourceKey) &&
                       shared.native_table_allocators.insert(resourceKey).second)storage.add(line);
                }
                adaptive_ordering_bom=ordering.build();
                remote_participant_bom=additional.build();
                storage_only_bom=storage.build();
                if ((adaptive_request_credit && adaptive_request_credit != adaptive_request_bytes) ||
                    (mixed_source_table_credit && mixed_source_table_credit != mixed_source_table) ||
                    (mixed_source_staging_credit && mixed_source_staging_credit != mixed_source_staging))
                    throw std::invalid_argument("Grouped lookup retained roots differ from original concurrent BOM");
            }
        }
        else if (ngram_lookup || (cfg.ngram_table_placement && cfg.ngram_table_placement->fixedHeadPipeline()))
        {
            const auto &placement = *cfg.ngram_table_placement;
            const auto allocator = (native_ngram_lookup || placement.fixedHeadPipeline())
                ? PhysicalMemoryAllocatorIdentity{cfg.world_rank, cfg.device} : placement.allocators().front();
            if (shared.native_table_allocators.emplace(allocator.world_rank, allocator.device.toString()).second)
            {
                first_ngram_physical_owner=true;
                if(placement.isGPUAdaptive())
                {
                    if(placement.gpuAdaptiveRowElements()!=profile.flash_next->ple_row_elements)
                        throw std::invalid_argument("Resolved adaptive row elements differ from the actual native source");
                    const auto geometry=AdaptiveImmutableLookupGeometry::fromLayoutWithLocalHot(placement.gpuAdaptiveLayout(),
                        ngramNativeSource(profile),placement.gpuAdaptiveRequest(),placement.gpuAdaptiveLocalHotCaches());
                    PhysicalMemoryPlanBuilder owned(geometry.mandatoryBOMWithOrderingProjection(ngramGPUResources(cfg),*cfg.associated_host_memory,cfg.native_ordering_events));
                    const auto optional=geometry.cacheBOM(ngramGPUResources(cfg),*cfg.associated_host_memory);
                    for(const auto &bom:optional.resources())owned.add(bom);
                    const auto local_optional = geometry.localHotSlotDependentBOM(
                        ngramGPUResources(cfg),*cfg.associated_host_memory,cfg.native_ordering_events);
                    for (const auto& bom : local_optional.resources()) owned.add(bom);
                    const auto complete=owned.build();
                    remote_participant_bom=qwen4exp::PooledImmutableRetainedParticipantBudget::completeBOM(
                        geometry,cfg.native_context_preparation?cfg.native_context_preparation->originalResource(DeviceId::cpu()):*cfg.associated_host_memory,
                        ngramGPUResources(cfg),ownerGraphObjects(cfg,ngramGPUResources(cfg)),cfg.native_ordering_events);
                    PhysicalMemoryPlanBuilder ordering;
                    for(const auto &bom:complete.resources())
                        if(bom.resource().device==cfg.device || bom.resource().device==cfg.associated_host_memory->device)
                            ordering.add(bom.resource(),PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent,
                                bom.bytes(PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent));
                    adaptive_ordering_bom=ordering.build();
                    PhysicalMemoryPlanBuilder storage_only;
                    for(const auto &bom:complete.resources())
                        if(bom.resource().device!=cfg.device && bom.resource().device!=cfg.associated_host_memory->device)storage_only.add(bom);
                    storage_only_bom=storage_only.build();
                    const auto *gpu=complete.find({cfg.world_rank,cfg.device});
                    const auto *host=complete.find({cfg.world_rank,cfg.associated_host_memory->device});
                    native_table_bytes=gpu->bytes(PhysicalMemoryOwner::ImmutableTableStorage);
                    adaptive_request_bytes=gpu->bytes(PhysicalMemoryOwner::ImmutableLookupStaging);
                    mixed_source_table=host->bytes(PhysicalMemoryOwner::ImmutableTableStorage);
                    mixed_source_staging=host->bytes(PhysicalMemoryOwner::ImmutableLookupStaging);
                    adaptive_request_credit=cfg.retained_immutable_lookup_staging_bytes;
                    mixed_source_table_credit=cfg.retained_immutable_source_table_bytes;
                    mixed_source_staging_credit=retainedNgramHostStagingCredit(profile,cfg,mixed_source_staging);
                    if((adaptive_request_credit && adaptive_request_credit!=adaptive_request_bytes) ||
                        (mixed_source_table_credit && mixed_source_table_credit!=mixed_source_table) ||
                        (mixed_source_staging_credit && mixed_source_staging_credit!=mixed_source_staging))
                        throw std::invalid_argument("Retained mixed ngram owners must attest their exact original GPU/source/channel claims");
                }
                else if(placement.isHostAdaptive())
                {
                    const auto &host=cfg.device.is_cpu()?cfg.deviceResource()
                        :cfg.associated_host_memory.value();
                    const auto geometry=CpuAdaptiveImmutableRowCacheGeometry::fromLayout(placement.hostAdaptiveLayout(),allocator,
                        placement.hostAdaptiveMaximumLiveRows(),placement.hostAdaptivePolicy());
                    const auto owned=geometry.bom(host);const auto *lines=owned.find(allocator);
                    native_table_bytes=lines->bytes(PhysicalMemoryOwner::ImmutableTableStorage);
                    adaptive_request_bytes=lines->bytes(PhysicalMemoryOwner::ImmutableLookupStaging);
                    adaptive_request_credit=cfg.retained_immutable_lookup_staging_bytes;
                    if(adaptive_request_credit && adaptive_request_credit!=adaptive_request_bytes)
                        throw std::invalid_argument("Retained adaptive request scratch must attest its exact live lease");
                }
                else if (placement.isFixedHeadShards())
                    native_table_bytes=placement.fixedHeadSourceRangeFor(allocator).nativeBytes();
                else if (placement.isCPUFixedHeadShard())
                    native_table_bytes=ImmutableRowTable::physicalBytesForNativeExtent(
                        placement.cpuFixedHeadSourceRange().nativeBytes(),
                        ImmutableRowTableStoragePolicy::forStorage(ImmutableRowStorage::RAM));
                else native_table_bytes = native_ngram_lookup ? placement.extent().nativeBytes() : placement.hostPlacement().homeBytes(
                    ImmutableRowTable::physicalBytesForNativeExtent(placement.extent().nativeBytes(), placement.storagePolicy()));
            }
        }
        else if(gpu_adaptive && ownsNgramLookup(profile,cfg))
        {
            const auto key=std::pair{cfg.world_rank,cfg.device.toString()};
            if(shared.native_table_allocators.insert(key).second)
            {
                const auto mandatory=shared.gpu_adaptive.at(key).mandatoryBOMWithOrderingProjection(ngramGPUResources(cfg),*cfg.associated_host_memory,cfg.native_ordering_events);
                remote_participant_bom=qwen4exp::PooledImmutableRetainedParticipantBudget::completeBOM(shared.gpu_adaptive.at(key),
                    cfg.native_context_preparation?cfg.native_context_preparation->originalResource(DeviceId::cpu()):*cfg.associated_host_memory,
                    ngramGPUResources(cfg),ownerGraphObjects(cfg,ngramGPUResources(cfg)),cfg.native_ordering_events);
                PhysicalMemoryPlanBuilder ordering;
                for(const auto &bom:mandatory.resources())
                    if(bom.resource().device==cfg.device || bom.resource().device==cfg.associated_host_memory->device)
                        ordering.add(bom.resource(),PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent,
                            bom.bytes(PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent));
                adaptive_ordering_bom=ordering.build();
                PhysicalMemoryPlanBuilder storage_only;
                for(const auto &bom:mandatory.resources())
                    if(bom.resource().device!=cfg.device && bom.resource().device!=cfg.associated_host_memory->device)storage_only.add(bom);
                storage_only_bom=storage_only.build();
                const auto *gpu=mandatory.find({cfg.world_rank,cfg.device});
                const auto *host=mandatory.find({cfg.world_rank,cfg.associated_host_memory->device});
                adaptive_request_bytes=gpu->bytes(PhysicalMemoryOwner::ImmutableLookupStaging);
                mixed_source_table=host->bytes(PhysicalMemoryOwner::ImmutableTableStorage);
                mixed_source_staging=host->bytes(PhysicalMemoryOwner::ImmutableLookupStaging);
            }
        }
        else if(ownsNgramLookup(profile,cfg) && cfg.ngram_execution_policy && cfg.ngram_execution_policy->isHostAdaptive())
        {
            const auto host=cfg.device.is_cpu()?cfg.deviceResource()
                :cfg.associated_host_memory.value();
            const auto key=std::pair{host.world_rank,host.device.toString()};
            if(shared.native_table_allocators.insert(key).second)
            {
                const auto owned=shared.host_adaptive.at(key).mandatoryBOM(host);
                const auto *lines=owned.find({host.world_rank,host.device});
                native_table_bytes=lines->bytes(PhysicalMemoryOwner::ImmutableTableStorage);
                adaptive_request_bytes=lines->bytes(PhysicalMemoryOwner::ImmutableLookupStaging);
            }
        }
        if(cfg.retained_immutable_lookup_staging_bytes &&
            (!cfg.ngram_table_placement || (!cfg.ngram_table_placement->isHostAdaptive() && !cfg.ngram_table_placement->isGPUAdaptive())))
            throw std::invalid_argument("Retained adaptive scratch credit requires its exact resolved host owner");
        if((cfg.retained_immutable_source_table_bytes || cfg.retained_immutable_source_lookup_staging_bytes) &&
            (!cfg.ngram_table_placement || !cfg.ngram_table_placement->isGPUAdaptive()))
            throw std::invalid_argument("Retained subordinate source claims require the exact mixed placement arm");
        if(cfg.retained_immutable_table_bytes && !ngram_lookup &&
            (!cfg.ngram_table_placement || !cfg.ngram_table_placement->fixedHeadPipeline()))
            throw std::invalid_argument("Retained native table credit requires its exact sealed concrete placement");
        if(gpu_adaptive && first_ngram_physical_owner && cfg.retained_immutable_table_bytes &&
            cfg.retained_immutable_table_bytes!=native_table_bytes)
            throw std::invalid_argument("Retained C0/nonzero GPU cache credit must match its exact actual optional owner");
        const auto native_table_credit=native_table_bytes ? cfg.retained_immutable_table_bytes : 0u;
        if(native_table_credit && native_table_credit!=native_table_bytes)
            throw std::invalid_argument("Retained immutable table credit must attest the complete original allocation");
        if (cfg.concurrent_workspace_owners == 0u)
            throw std::invalid_argument(
                "Memory planning requires a positive workspace-owner count");
        if (cfg.dspark_cpu)
        {
            if (device_configs.size() != 1)
                throw std::invalid_argument("DeepSeek-V4 DSpark CPU requires one original rank-local compute owner");
            cfg.dspark_cpu->requireOriginal(profile, cfg);
        }
        if (cfg.dspark_cuda)
        {
            // Every member of the domain owns a complete drafter, so all of them must be priced together.
            const auto owners = std::count_if(device_configs.begin(), device_configs.end(),
                [](const auto &other) { return static_cast<bool>(other.dspark_cuda); });
            const auto continuations = std::count_if(device_configs.begin(), device_configs.end(),
                [](const auto &other) { return other.execution_role == DeviceExecutionMemoryRole::ContinuationGraph; });
            if (owners != cfg.dspark_cuda->members() || owners != continuations)
                throw std::invalid_argument("DeepSeek-V4 DSpark CUDA requires exactly the owners of its original local domain");
            cfg.dspark_cuda->requireOriginal(profile, cfg);
        }
        // CPU source windows have only host backing and were authenticated
        // above against the original common source declaration. GPU upload rings
        // retain their paired device/pinned-host contract.
        if (cfg.device.is_cpu() && cfg.weight_load_staging.device_bytes != 0u)
            throw std::invalid_argument("CPU source staging cannot declare GPU backing");
        if (cfg.device.is_gpu() &&
            ((cfg.weight_load_staging.device_bytes == 0u) !=
             (cfg.weight_load_staging.host_bytes == 0u)))
        {
            throw std::invalid_argument(
                "GPU weight-load staging requires both device and pinned-host byte authorities");
        }
        std::size_t captured_graph_bytes = 0u;
        std::size_t immutable_lookup_executable_bytes = 0u;
        std::size_t graph_snapshot_bytes = 0u;
        std::size_t primary_weight_bytes = 0u;
        // Validate the descriptive authority even when no auxiliary set is used.
        const bool mtp_replica_owns_routed_parents =
            mtpParticipantReplicaOwnsRoutedParents(
                cfg.mtp_routed_expert_weight_authority);
        std::size_t additional_weight_bytes = 0u;
        std::size_t retained_primary_weight_bytes = 0u;
        std::size_t retained_additional_weight_bytes = 0u;
        std::size_t kv_cache_bytes = 0u;
        std::size_t live_recurrent_state_bytes = 0u;
        std::size_t checkpoint_state_bytes = 0u;
        std::size_t sequence_metadata_bytes = 0u;
        std::size_t prefix_cache_staging_bytes = 0u;
        std::size_t prefix_cache_host_staging_bytes = 0u;
        std::size_t prefix_cache_device_hot_bytes = 0u;
        std::size_t prefix_cache_host_tier_bytes = 0u;
        std::size_t collective_bytes = 0u;
        std::size_t activation_bytes = 0u;
        std::size_t workspace_bytes = 0u;
        std::size_t retained_workspace_bytes = 0u;

        int last_layer = cfg.last_layer >= 0 ? cfg.last_layer : profile.n_layers - 1;
        int max_seq = cfg.max_seq_len > 0 ? cfg.max_seq_len : profile.max_seq_len;
        int activation_seq = cfg.activation_seq_len > 0 ? cfg.activation_seq_len : max_seq;
        if (max_seq > 0)
            activation_seq = std::min(activation_seq, max_seq);
        activation_seq = std::max(1, activation_seq);
        std::size_t immutable_lookup_host_bytes = 0;
        std::size_t immutable_lookup_arena_bytes = 0;
        if (!ngram_lookup && cfg.ngram_execution_policy && ownsNgramLookup(profile,cfg))
        {
            const auto provision=ngramExecutionEnvelope(profile,cfg);
            if(const auto *device=provision.find({cfg.world_rank,cfg.device}))
            {
                immutable_lookup_arena_bytes=device->bytes(PhysicalMemoryOwner::ActivationArena);
                immutable_lookup_executable_bytes=device->bytes(PhysicalMemoryOwner::NativeGraphExecutable);
            }
            if(cfg.associated_host_memory)
                if(const auto *host=provision.find({cfg.world_rank,cfg.associated_host_memory->device}))
                    immutable_lookup_host_bytes=host->bytes(PhysicalMemoryOwner::ImmutableLookupStaging);
        }
        if (ngram_lookup)
        {
            const auto lookup = ngramModeMemory(profile, cfg, *ngram_lookup);
            immutable_lookup_host_bytes = lookup.mapped;
            immutable_lookup_executable_bytes = lookup.terminal;
        }
        PhysicalMemoryPlan hosted_ordering;
        if(ownsNgramLookup(profile,cfg)) {
            if(ngram_lookup)hosted_ordering=hostedLookupRuntimeBOM(cfg,*ngram_lookup);
            else if(cfg.ngram_execution_policy) {
                const auto envelope=ngramExecutionEnvelope(profile,cfg);
                PhysicalMemoryPlanBuilder ordering;
                for(const auto& bom:envelope.resources())
                    for(const auto owner:{PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent,PhysicalMemoryOwner::RetainedHostServiceStorage,PhysicalMemoryOwner::RetainedHostServiceRuntime})
                        ordering.add(bom.resource(),owner,bom.bytes(owner));
                hosted_ordering=ordering.build();
            }
        }
        if(ownsNgramLookup(profile,cfg)&&cfg.device.is_gpu()&&cfg.retained_host_services&&
           cfg.retained_host_services->contains({cfg.world_rank,ngramIOConsumer(cfg),RetainedHostServiceRole::ImmutableLookupIO})&&
           !shared.host_service_instances.emplace(cfg.world_rank,ngramIOConsumer(cfg).toString(),RetainedHostServiceRole::ImmutableLookupIO).second){
            PhysicalMemoryPlanBuilder eventsOnly;
            for(const auto& bom:hosted_ordering.resources())eventsOnly.add(bom.resource(),PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent,bom.bytes(PhysicalMemoryOwner::NativeImmutableLookupOrderingEvent));
            hosted_ordering=eventsOnly.build();
        }
        size_t pipeline_device_bytes = 0u;
        size_t pipeline_host_bytes = 0u;
        if (cfg.projection_exchange_topology)
        {
            if (!cfg.device.is_gpu() || cfg.routed_compute_policy != RoutedExpertComputePolicy::GateUpOwnedDownColumns ||
                cfg.execution_role != DeviceExecutionMemoryRole::ContinuationGraph || !cfg.local_tp_backend)
                throw std::invalid_argument("Counted projection staging requires a rank-local GPU continuation domain");
            const auto rows = std::max(activation_seq, cfg.mtp_enabled ? std::max(1, cfg.mtp_target_query_rows) : 1);
            const auto arena = PlanningMemoryQuoteReuse::projectionArena(profile, cfg.total_shards);
            const auto &topology = *cfg.projection_exchange_topology;
            if (topology.worldRank() != cfg.world_rank || topology.devices().size() != std::size_t(cfg.total_shards) ||
                cfg.shard_index < 0 || std::size_t(cfg.shard_index) >= topology.devices().size() ||
                topology.devices()[cfg.shard_index] != cfg.device)
                throw std::invalid_argument("Counted projection BOM differs from its original participant topology");
            const auto staging = topology.memoryFor(cfg.shard_index, arena.packetCapacityBytes(rows));
            // The same route authority quotes outgoing host/control and peer
            // payload plus both endpoint cursors. PMA alone admits these bytes.
            pipeline_device_bytes = staging.device_bytes;
            pipeline_host_bytes = staging.host_bytes;
        }
        if (cfg.native_pipeline_maintenance_budget) {
            if (!cfg.device.is_gpu() || !cfg.mtp_enabled || !cfg.local_pipeline_backend || !cfg.native_pipeline_byte_endpoints)
                throw std::invalid_argument("Pipeline cadence budget storage requires its original native MTP participant");
            pipeline_device_bytes = checkedAdd(pipeline_device_bytes, PipelineMaintenanceAdmission::bytes(),
                "original pipeline derived maintenance bound");
        }
        if(cfg.hosted_pipeline_activation_rows != 0) {
            if(cfg.hosted_pipeline_activation_rows<0 || cfg.execution_role!=DeviceExecutionMemoryRole::ContinuationGraph)
                throw std::invalid_argument("Hosted pipeline bank requires its actual original continuation graph owner");
            const auto bytes=HostedPipelineActivationStorage::forRows(cfg.hosted_pipeline_activation_rows,profile.residualWidth()).physicalBytes();
            if(cfg.device.is_cpu()) pipeline_device_bytes=checkedAdd(pipeline_device_bytes,bytes,"original hosted CPU pipeline activation bank");
            else pipeline_host_bytes=checkedAdd(pipeline_host_bytes,bytes,"original hosted GPU boundary CPU activation bank");
        }
        const auto* fixed_ple_pipeline = fixedPLEPipeline(cfg);
        const auto native_byte_endpoints = checkedAdd(cfg.native_pipeline_byte_endpoints,
            fixed_ple_pipeline ? fixed_ple_pipeline->endpointCount({cfg.world_rank, cfg.device}) : 0,
            "original fixed PLE and pipeline byte endpoint count");
        if (native_byte_endpoints) {
            if (!cfg.device.is_gpu() || !cfg.local_pipeline_backend ||
                *cfg.local_pipeline_backend != (cfg.device.is_cuda() ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL) ||
                cfg.execution_role != DeviceExecutionMemoryRole::ContinuationGraph ||
                !cfg.captured_pipeline_boundaries.empty() || cfg.pipeline_native_activation_fanout)
                throw std::invalid_argument("Native pipeline byte frames require their exact original GPU domain authority");
            const auto frame_bytes = NativeCountedAllGatherLayout(1).bytes();
            if (native_byte_endpoints > std::numeric_limits<std::size_t>::max() / frame_bytes)
                throw std::overflow_error("Native pipeline endpoint frame BOM overflow");
            pipeline_device_bytes = checkedAdd(pipeline_device_bytes,
                native_byte_endpoints * frame_bytes, "native pipeline original byte endpoint frames");
        }
        if (!cfg.captured_pipeline_boundaries.empty())
        {
            if (!cfg.device.is_gpu() || cfg.shard_index != 0 || cfg.local_pipeline_backend ||
                cfg.execution_role != DeviceExecutionMemoryRole::ContinuationGraph ||
                cfg.captured_pipeline_boundaries.size() > 2 || profile.d_model <= 0)
                throw std::invalid_argument("Captured pipeline channels require a GPU domain leader and no native PP boundary");
            const auto transport_width = profile.residualWidth();
            const auto geometry = PipelineTransferMemory::forRows(transport_width, activation_seq,
                cfg.mtp_enabled ? std::max(1, cfg.mtp_target_query_rows) : 1);
            for (size_t index = 0; index < cfg.captured_pipeline_boundaries.size(); ++index)
            {
                const auto &boundary = cfg.captured_pipeline_boundaries[index];
                const auto side = boundary.side;
                const bool peer_gpu = boundary.peer_type == DeviceType::CUDA || boundary.peer_type == DeviceType::ROCm;
                if ((side != PipelineBoundarySide::EarlierDomain && side != PipelineBoundarySide::LaterDomain) ||
                    !peer_gpu ||
                    std::any_of(cfg.captured_pipeline_boundaries.begin(),
                        cfg.captured_pipeline_boundaries.begin() + index,
                        [side](const CapturedPipelineBoundary &prior) { return prior.side == side; }))
                    throw std::invalid_argument("Captured pipeline BOM repeats or invents an adjacent boundary");
                pipeline_device_bytes = checkedAdd(pipeline_device_bytes,
                    geometry.device_bytes_per_boundary, "pipeline channel device cursors");
                const std::size_t boundary_host = geometry.hostBytesForBoundary(boundary, cfg.device.type);
                if (boundary_host > 0u)
                    pipeline_host_bytes = checkedAdd(pipeline_host_bytes,
                        boundary_host, "pipeline channel host mapping");
            }
        }
        if (cfg.pipeline_native_activation_fanout)
        {
            if (!cfg.device.is_gpu() || cfg.execution_role != DeviceExecutionMemoryRole::ContinuationGraph || !cfg.local_tp_backend ||
                *cfg.local_tp_backend != (cfg.device.is_cuda() ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL) ||
                cfg.local_pipeline_backend || !cfg.associated_host_memory || !cfg.associated_host_memory->valid() ||
                cfg.associated_host_memory->world_rank != cfg.world_rank || !cfg.associated_host_memory->device.is_cpu())
                throw std::invalid_argument("Pipeline live activation fanout requires its original receiving native TP member and host owner");
            pipeline_device_bytes = checkedAdd(pipeline_device_bytes, PipelineTransferMemory::fanoutDeviceBytes(),
                "pipeline native live fanout receipt bank");
            pipeline_host_bytes = checkedAdd(pipeline_host_bytes, PipelineTransferMemory::fanoutHostBytes(),
                "pipeline native live fanout immutable operand");
        }
        const bool replicated_dense_decode =
            std::find(
                cfg.additional_weight_sets.begin(),
                cfg.additional_weight_sets.end(),
                AdditionalPersistentWeightSet::ReplicatedDenseDecode) !=
            cfg.additional_weight_sets.end();
        if (cfg.tensor_parallel_assignment.has_value())
        {
            const auto &assignment = *cfg.tensor_parallel_assignment;
            if (cfg.total_shards <= 1 ||
                assignment.local_rank != cfg.shard_index ||
                assignment.device != cfg.device ||
                !assignment.isValid() ||
                assignment.kv_head_count <= 0 ||
                assignment.d_ff_count <= 0 ||
                assignment.vocab_count <= 0)
            {
                throw std::invalid_argument(
                    "Device memory plan contains a stale or mismatched tensor-parallel assignment");
            }
        }
        int local_kv_heads = cfg.tensor_parallel_assignment.has_value()
            ? cfg.tensor_parallel_assignment->kv_head_count
            : (cfg.local_kv_heads > 0
                   ? cfg.local_kv_heads
                   : profile.n_kv_heads);
        if (replicated_dense_decode)
        {
            // The phase-split graph stores complete attention K/V on every
            // participant. The TP assignment still determines GDN state and
            // prefill projection ownership; only the main KV bank is full.
            local_kv_heads = profile.n_kv_heads;
        }
        const int local_query_heads =
            cfg.tensor_parallel_assignment.has_value()
                ? cfg.tensor_parallel_assignment->head_count
                : std::max(
                      1,
                      profile.n_heads /
                          std::max(1, cfg.total_shards));
        const int local_query_head_start =
            cfg.tensor_parallel_assignment.has_value()
                ? cfg.tensor_parallel_assignment->head_start
                : (cfg.total_shards > 1
                       ? cfg.shard_index * local_query_heads
                       : 0);

        if (cfg.device.is_gpu() && cfg.captured_serving_graphs.enabled())
        {
            if (!cfg.captured_serving_graphs.generation_domain)
                throw std::invalid_argument("Captured serving inventory has no declared generation domain");
            const auto generation_execution = declaredDeviceGenerationExecutionPolicy(
                cfg.device.type, *cfg.captured_serving_graphs.generation_domain);
            const auto expected_family = resolveMTPVerifierGraphFamily(mtpVerifierExecutionRole(generation_execution));
            if (cfg.captured_serving_graphs.verifier_graph_family != expected_family)
                throw std::invalid_argument("Captured serving verifier family contradicts this GPU's declared generation domain");
            const std::size_t prefill_roster_count =
                prefillGraphBucketsAtOrBelowCapacity(
                    cfg.captured_serving_graphs.prefill_bucket_rows,
                    activation_seq)
                    .size();
            if (cfg.captured_serving_graphs.sparse_query_program_count == 0u ||
                cfg.captured_serving_graphs.sparse_query_program_count > kSparseQueryExecutionProgramCount ||
                prefill_roster_count > std::numeric_limits<std::size_t>::max() /
                    cfg.captured_serving_graphs.sparse_query_program_count)
                throw std::invalid_argument("Captured prefill program roster has invalid or overflowing native-owner quantity");
            const std::size_t prefill_executable_count = prefill_roster_count *
                cfg.captured_serving_graphs.sparse_query_program_count * (profile.deepseek_v41 ? kDeepSeekV41GraphsPerBucket : 1u);
            // A serving session captures one body for each number of requests and each size of a prompt piece. The
            // window holds all of them once more, which is as much as each body has.
            const auto serving_bodies = [&](auto count) -> std::size_t {
                const auto &request = *cfg.gpu_serving_request;
                const std::uint32_t block_drafts = (cfg.dspark_cuda && request.drafts)
                    ? static_cast<std::uint32_t>(cfg.dspark_cuda->weights().manifest().proposalLimit()) : 0u;
                const std::uint32_t is_dspark_block = (block_drafts && cfg.dspark_cuda->weights().manifest().method() != DrafterMethod::LearnedNextN) ? 1u : 0u;
                return 2u * count(serving_step::BodyLimits{static_cast<std::uint32_t>(request.seats), servingMostBodyRows(profile, cfg),
                    static_cast<std::uint32_t>(request.geometry.chunk_tokens), servingCountedPieces(profile, cfg), block_drafts, is_dspark_block, is_dspark_block},
                    static_cast<std::uint32_t>(request.drafts));
            };
            const std::size_t executable_count = cfg.gpu_serving_request
                ? serving_bodies(serving_step::modelBodyCount)
                : checkedAdd(
                prefill_executable_count,
                cfg.captured_serving_graphs.fixed_executable_count,
                "captured serving graph executable count");
            // Bodies of the predictor have one layer, at most a few dozen kernels.
            const std::size_t predictor_executables = cfg.gpu_serving_request ? serving_bodies(serving_step::bodyCount) - executable_count : 0u;
            // The window of a serving session drafts and verifies itself. It has none of the MTP graphs of the ring.
            auto graph_owners = cfg.gpu_serving_request
                ? MTPGraphOwnerPlan(MTPRuntimeConfig{}, expected_family, cfg.captured_serving_graphs.generation_parent_role)
                : cfg.captured_serving_graphs.mtp_graph_owners;
            if (cfg.native_pipeline_maintenance_budget && graph_owners.ownsControllerExecutables())
                graph_owners = graph_owners.withVerifierPreparationTopology(MTPGraphOwnerPlan::VerifierPreparationTopology::NativePipelineMaintenance);
            CapturedCUDAArrivalOwnerInventory arrival;
            if (const auto &dsv4 = cfg.captured_serving_graphs.resident_deepseek_cuda)
            {
                if (!cfg.device.is_cuda() || graph_owners.retainsGraphCapacity() || !cfg.captured_serving_graphs.ordinary_generation ||
                    generation_execution != DeviceGenerationExecutionPolicy::NativeConditionalGraph || cfg.total_shards != 1 ||
                    cfg.captured_serving_graphs.generation_parent_role != MTPGenerationParentRole::Controller)
                    throw std::invalid_argument("DeepSeek-V4 resident CUDA handles require the original native singleton graph family");
                using Phase = deepseek4::CUDAArrivalPhase;
                const auto prefill_sites = deepseek4::residentCUDAArrivalSites(Phase::CountedPrefill, dsv4->layers, dsv4->selected_layers);
                const auto decode_sites = deepseek4::residentCUDAArrivalSites(Phase::FixedDecodePosition, dsv4->layers, dsv4->selected_layers);
                const auto programs = cfg.captured_serving_graphs.sparse_query_program_count;
                arrival.add({CUDAArrivalOwnerRole::Prefill, prefill_executable_count, prefill_sites});
                arrival.add({CUDAArrivalOwnerRole::SerialDecode, programs, decode_sites});
                arrival.add({CUDAArrivalOwnerRole::ResidentOrdinaryForward, programs, decode_sites});
                // The WHILE body imports its own physical mutable slots from
                // the resident-input definition, not the source executable.
                arrival.add({CUDAArrivalOwnerRole::GenerationParent, programs, decode_sites});
            }
            if (profile.deepseek_v41 && cfg.device.is_cuda())
                arrival.add({CUDAArrivalOwnerRole::Prefill, prefill_executable_count, deepSeekV41ChunkLaunches(profile.deepseek_v41->layers)});
            CapturedGraphExecutableInventory exec_inventory{
                .model_graph_identity_count = executable_count,
                .model_graph_topology_variant_count = 1u,
                .auxiliary_executable_count =
                    cfg.gpu_serving_request
                        ? 2u
                        : ((cfg.captured_serving_graphs.ordinary_generation
                            ? OrdinaryGenerationGraphPlan::additionalExecutableCount(
                                cfg.device,
                                cfg.captured_serving_graphs.mtp_graph_owners.retainsGraphCapacity(),
                                generation_execution,
                                cfg.captured_serving_graphs.generation_parent_role,
                                cfg.captured_serving_graphs.sparse_query_program_count) +
                                OrdinaryGenerationGraphPlan::pipelineForwardOnlyExecutableCount(
                                    cfg.captured_serving_graphs.sparse_query_program_count,
                                    cfg.pipeline_forward_only_graph_owner)
                            : 0u) +
                           graph_owners.generalAuxiliaryExecutableSlotCount()),
                .bounded_helper_executable_count =
                    graph_owners.boundedHelperExecutableSlotCount(),
                .cuda_arrival_owners = std::move(arrival),
            };
            bool priced_qfn_serving_helpers = false;
            if (cfg.device.is_cuda() && cfg.cuda_qfn_persistent_megakernels &&
                profile.flash_next.has_value() && cfg.total_shards == 1)
            {
                if (cfg.gpu_serving_request)
                {
                    // Single-GPU CUDA QFN paged serving executes decode bodies (<= servingKernelRows,
                    // 157-170 captured nodes << 448) as one BoundedMegakernel source (4 MiB) plus one
                    // window child-graph import (BoundedFlatHelper, 2 MiB), and 1L MTP predictor bodies
                    // (11-27 captured nodes <= 64) within one BoundedFlatHelper unit (2 MiB) across
                    // source + child import. Large chunked-prefill piece bodies (> servingKernelRows,
                    // source + window copy) and the serving window parent/capture slots remain General
                    // (22 MiB/slot).
                    const std::size_t unique_model_bodies = executable_count / 2u;
                    const std::size_t unique_predictor_bodies = predictor_executables / 2u;
                    std::size_t large_prefill_pieces = 0u;
                    const std::uint32_t kernel_rows = gpuServingKernelRows(profile);
                    const std::uint32_t min_piece = std::max<std::uint32_t>(2u, servingCountedPieces(profile, cfg));
                    for (std::uint32_t rows = min_piece;
                         rows <= static_cast<std::uint32_t>(cfg.gpu_serving_request->geometry.chunk_tokens);
                         rows *= 2u)
                    {
                        if (rows > kernel_rows) ++large_prefill_pieces;
                    }
                    const std::size_t decode_model_bodies =
                        unique_model_bodies > large_prefill_pieces ? (unique_model_bodies - large_prefill_pieces) : 0u;
                    exec_inventory.model_graph_identity_count =
                        2u * large_prefill_pieces + decode_model_bodies;
                    exec_inventory.bounded_megakernel_executable_count = decode_model_bodies;
                    exec_inventory.bounded_helper_executable_count += decode_model_bodies + unique_predictor_bodies;
                    priced_qfn_serving_helpers = true;
                }
                else
                {
                    // Single-GPU CUDA QFN executes all main forwards in persistent
                    // megakernels (capture-enforced as BoundedMegakernel by
                    // Qwen4ExpGraph) and 1L MTP sidecars as BoundedFlatHelper
                    // (capture-enforced by Qwen4ExpPredictorGraph).
                    const std::size_t micro_helper_slots = exec_inventory.bounded_helper_executable_count;
                    const std::size_t sidecar_slots = graph_owners.sidecarGraphSlots();
                    if (exec_inventory.auxiliary_executable_count >= sidecar_slots)
                    {
                        exec_inventory.auxiliary_executable_count -= sidecar_slots;
                        exec_inventory.bounded_helper_executable_count += sidecar_slots;
                    }
                    exec_inventory.bounded_micro_helper_executable_count = micro_helper_slots;
                    exec_inventory.bounded_megakernel_executable_count =
                        exec_inventory.model_graph_identity_count * exec_inventory.model_graph_topology_variant_count +
                        exec_inventory.auxiliary_executable_count;
                }
            }
            if (!priced_qfn_serving_helpers)
                exec_inventory.bounded_helper_executable_count += predictor_executables;
            captured_graph_bytes =
                estimateCapturedGraphExecutableBytes(
                    cfg.device,
                    std::move(exec_inventory));
        }

        if (cfg.device.is_gpu())
        {
            const auto &snapshots = cfg.graph_snapshot_memory;
            if (snapshots.main_phase_payload)
            {
                if (!snapshots.serving_arenas)
                    throw std::invalid_argument("Phase snapshot payload requires the authored serving-arena inventory");
                for (const auto &payload : snapshots.main_phase_payload->layers)
                    if (payload.layer >= profile.mainLayerCount())
                        throw std::invalid_argument("Snapshot payload names a layer outside the main-model manifest");
                graph_snapshot_bytes = snapshots.main_phase_payload->bytesFor(
                    *snapshots.serving_arenas, cfg.first_layer, last_layer);
            }
            else graph_snapshot_bytes = snapshots.per_accelerator_bytes;
        }

        // If TP sharded, divide KV heads
        if (cfg.total_shards > 1 && cfg.local_kv_heads <= 0 &&
            !cfg.tensor_parallel_assignment.has_value())
        {
            local_kv_heads = std::max(1, profile.n_kv_heads / cfg.total_shards);
        }
        const int mtp_local_kv_heads =
            cfg.mtp_enabled
                ? resolveMTPShiftedKVLocalHeadCount(
                      cfg.mtp_shifted_kv_head_layout,
                      profile.n_kv_heads,
                      local_kv_heads)
                : local_kv_heads;

        /*
         * The execution plan's layer interval names main-model blocks. MTP
         * predictors are trailing model-file blocks owned by the participant
         * that owns the terminal main layer, so include them explicitly in
         * that participant's persistent weight inventory.
         */
        const int main_layer_count =
            profile.mainLayerCount();
        const bool owns_terminal_main_layer =
            main_layer_count > 0 &&
            cfg.first_layer <= main_layer_count - 1 &&
            last_layer >= main_layer_count - 1;
        const auto mtp_state_role = resolveMTPStateRole(
            cfg.mtp_enabled && !cfg.gpu_serving_request, owns_terminal_main_layer);
        const auto terminal_logits_collective =
            cfg.terminalLogitsCollective(owns_terminal_main_layer);
        if (owns_terminal_main_layer && cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph)
            (void)cfg.ordinary_terminal_projection.resolveForSequence(cfg.batch_size, activation_seq);
        if (cfg.device.is_gpu() && cfg.graph_snapshot_memory.effective_kv &&
            cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph)
        {
            const auto &diagnostic = *cfg.graph_snapshot_memory.effective_kv;
            if (!cfg.graph_snapshot_memory.valid() || diagnostic.retained_arena_count == 0 ||
                cfg.batch_size <= 0 || max_seq <= 0 || profile.head_dim <= 0 ||
                (diagnostic.layer && (*diagnostic.layer < 0 || *diagnostic.layer >= profile.n_layers)))
                throw std::invalid_argument("Effective-KV snapshot admission requires complete layer, request, context and retained-arena geometry");

            std::size_t per_arena_bytes = 0;
            for (int layer = 0; layer < profile.n_layers; ++layer)
            {
                const bool sidecar = layer >= main_layer_count;
                const bool resident = sidecar ? mtp_state_role == MTPStateRole::PredictorOwner :
                    (layer >= cfg.first_layer && layer <= last_layer);
                if (!resident || (diagnostic.layer && layer != *diagnostic.layer) ||
                    !PersistentStateMemoryEstimator::isFullAttentionLayer(profile, layer))
                    continue;
                const int heads = sidecar ? mtp_local_kv_heads : local_kv_heads;
                if (heads <= 0)
                    throw std::invalid_argument("Effective-KV snapshot admission requires positive local KV heads");

                // Each output slot holds raw native bytes. FP32 is the maximum
                // supported effective-read element size (native or converted),
                // so the explicit envelope covers every codec without guessing
                // the model's attention read policy. No conversion is performed.
                const auto elements = checkedMultiply(
                    checkedMultiply(static_cast<std::size_t>(cfg.batch_size), max_seq,
                                    "effective-KV request/context rows"),
                    checkedMultiply(static_cast<std::size_t>(heads), profile.head_dim,
                                    "effective-KV local head width"),
                    "effective-KV bank elements");
                const auto payload = checkedMultiply(elements, 2u * sizeof(float),
                                                     "effective-K/V bank bytes");
                const auto metadata = checkedMultiply(static_cast<std::size_t>(cfg.batch_size),
                    2u * sizeof(std::int32_t), "effective-KV device count/head snapshots");
                per_arena_bytes = checkedAdd(per_arena_bytes, checkedAdd(payload, metadata,
                    "effective-KV layer snapshot"), "effective-KV layer inventory");
            }
            graph_snapshot_bytes = checkedAdd(graph_snapshot_bytes,
                checkedMultiply(per_arena_bytes, diagnostic.retained_arena_count,
                                "retained effective-KV snapshot arenas"),
                "reference and effective-KV snapshots");
        }
        if (cfg.device.is_gpu() &&
            cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
            !cfg.graph_snapshot_memory.authored_source_outputs.empty())
        {
            if (!profile.flash_next)
                throw std::invalid_argument("Source-owned QSA snapshots require authenticated Flash Next metadata");
            auto contribution = qwenSparseSnapshotMemory(*profile.flash_next, profile.mainLayerCount(), cfg.first_layer, last_layer,
                max_seq, cfg.batch_size, activation_seq,
                cfg.graph_snapshot_memory.retained_main_forward_arena_count,
                cfg.graph_snapshot_memory.authored_source_outputs);
            if (cfg.mtp_enabled)
            {
                if (cfg.generation_request_capacity <= 0 || cfg.mtp_target_query_rows <= 0 ||
                    cfg.mtp_target_query_rows % cfg.generation_request_capacity != 0)
                    throw std::invalid_argument("QSA verifier snapshots require exact request-flattened retained row geometry");
                const auto verifier = qwenSparseSnapshotMemory(*profile.flash_next, profile.mainLayerCount(),
                    cfg.first_layer, last_layer, max_seq, cfg.generation_request_capacity,
                    cfg.mtp_target_query_rows / cfg.generation_request_capacity,
                    cfg.graph_snapshot_memory.retained_main_forward_arena_count,
                    cfg.graph_snapshot_memory.authored_source_outputs);
                contribution.native_state_payload_bytes = std::max(contribution.native_state_payload_bytes, verifier.native_state_payload_bytes);
                contribution.authored_metadata_bytes = std::max(contribution.authored_metadata_bytes, verifier.authored_metadata_bytes);
            }
            graph_snapshot_bytes = checkedAdd(graph_snapshot_bytes, contribution.totalBytes(),
                "selected native-state and authored snapshot storage");
        }
        const int weight_last_layer =
            cfg.mtp_enabled &&
                    owns_terminal_main_layer &&
                    profile.mtp_layer_count > 0
                ? profile.totalLayerCount() - 1
                : last_layer;

        // Pipeline intervals restrict transformer weights, not vocabulary
        // ownership. Resolve the exact global uses once and pass that same
        // scope to primary and mirrored contributions. A terminal predictor
        // embeds its draft rows locally even though it is not the main entry.
        const bool retains_embedding_weights =
            (cfg.owns_embedding && cfg.first_layer == 0) ||
            (cfg.mtp_enabled && owns_terminal_main_layer);
        const WeightComponentScope weight_components =
            retains_embedding_weights
                ? (owns_terminal_main_layer ? WeightComponentScope::EmbeddingAndTerminal
                                            : WeightComponentScope::Embedding)
                : (owns_terminal_main_layer ? WeightComponentScope::Terminal
                                            : WeightComponentScope::Intermediate);

        auto weight_source_policy = PlanningWeightSourcePolicy::current();
        weight_source_policy.deepseek_v4_family = cfg.deepseek_v4_resolved_routed_prefill_arithmetic;
        weight_source_policy.observed_cuda = cfg.observed_cuda;
        weight_source_policy.source_tensor_index = cfg.source_tensor_index
            ? cfg.source_tensor_index : PlanningMemoryQuoteReuse::sourceIndex(profile);
        const bool cpu_ssd_routed_experts =
            cfg.device.is_cpu() &&
            cfg.moe_expert_storage_policy.enabled() &&
            profile.expert_count > 0;
        DeviceWeightResidency effective_weight_residency = cfg.weight_residency;
        if (cpu_ssd_routed_experts)
        {
            std::vector<int> selected_routed(
                static_cast<std::size_t>(profile.totalLayerCount()), 0);
            if (cfg.mtp_enabled && owns_terminal_main_layer && profile.mtp_layer_count > 0)
            {
                for (int layer = main_layer_count; layer < profile.totalLayerCount(); ++layer)
                    selected_routed[static_cast<std::size_t>(layer)] = profile.expert_count;
            }
            effective_weight_residency =
                DeviceWeightResidency::continuationWithSelectedRoutedExperts(
                    profile.expert_count, std::move(selected_routed));
        }

        // Weight estimation
        // Only the declared replicated set needs a cross-use compilation.
        // Ordinary single-view planning keeps its existing canonical pricing.
        std::optional<PreparedWeightPhysicalUses> physical_weight_uses;
        if (replicated_dense_decode) physical_weight_uses.emplace(profile, cfg.device, weight_components,
            weight_source_policy.source_tensor_index);
        auto weight_est = physical_weight_uses
            ? WeightMemoryEstimator::estimatePhysical(*physical_weight_uses, PreparedWeightUseIntent::PublishCreator,
                profile, cfg.device, cfg.shard_index, cfg.total_shards, cfg.first_layer, weight_last_layer,
                effective_weight_residency, cfg.tensor_parallel_assignment, weight_components, cfg.native_source_placement, weight_source_policy)
            : WeightMemoryEstimator::estimate(profile, cfg.device, cfg.shard_index, cfg.total_shards,
                cfg.first_layer, weight_last_layer, effective_weight_residency, cfg.tensor_parallel_assignment, weight_components, cfg.native_source_placement, weight_source_policy);
        primary_weight_bytes = weight_est.device_bytes;

        // Both mirrored components use the identical pure quote. Their distinct
        // physical byte contributions below remain independently accounted.
        std::optional<WeightEstimate> mirrored_weight_estimate;
        for (std::size_t set_index = 0;
             set_index < cfg.additional_weight_sets.size();
             ++set_index)
        {
            const auto additional_set =
                cfg.additional_weight_sets[set_index];
            if (std::find(
                    cfg.additional_weight_sets.begin(),
                    cfg.additional_weight_sets.begin() +
                        static_cast<std::ptrdiff_t>(set_index),
                    additional_set) !=
                cfg.additional_weight_sets.begin() +
                    static_cast<std::ptrdiff_t>(set_index))
            {
                throw std::invalid_argument(
                    "Device memory plan contains a duplicate additional persistent weight set");
            }

            switch (additional_set)
            {
            case AdditionalPersistentWeightSet::ReplicatedDenseDecode:
            {
                if (cfg.total_shards <= 1)
                {
                    throw std::invalid_argument(
                        "Replicated dense decode sidecar requires a tensor-parallel primary weight view");
                }

                DeviceWeightResidency sidecar_residency;
                if (profile.expert_count > 0)
                {
                    std::vector<int> selected_routed_experts(
                        static_cast<std::size_t>(profile.totalLayerCount()), 0);
                    if (cfg.mtp_enabled && profile.mtp_layer_count > 0 &&
                        mtp_replica_owns_routed_parents)
                    {
                        // Plain MTP replicas retain their predictor parents.
                        // ExpertOverlay already prices those exact prepared
                        // residents through RoutedExpertWeights, never twice.
                        for (int layer = main_layer_count;
                             layer < profile.totalLayerCount();
                             ++layer)
                        {
                            selected_routed_experts[
                                static_cast<std::size_t>(layer)] =
                                profile.expert_count;
                        }
                    }
                    sidecar_residency =
                        DeviceWeightResidency::
                            continuationWithSelectedRoutedExperts(
                                profile.expert_count,
                                std::move(selected_routed_experts));
                }

                const auto sidecar_estimate =
                    WeightMemoryEstimator::estimatePhysical(
                        *physical_weight_uses, PreparedWeightUseIntent::ReuseExistingOrCreate,
                        profile,
                        cfg.device,
                        /*shard_index=*/0,
                        /*total_shards=*/1,
                        cfg.first_layer,
                        weight_last_layer,
                        sidecar_residency,
                        std::nullopt,
                        weight_components, cfg.native_source_placement, weight_source_policy);
                additional_weight_bytes = checkedAdd(
                    additional_weight_bytes,
                    sidecar_estimate.device_bytes,
                    "additional replicated dense decode weights");
                break;
            }
            case AdditionalPersistentWeightSet::MirroredDecodeEmbedding:
            case AdditionalPersistentWeightSet::MirroredMTPTerminalHead:
            {
                if (!mirrored_weight_estimate)
                {
                    DeviceWeightResidency mirrored_residency;
                    if (profile.expert_count > 0)
                    {
                        mirrored_residency =
                            DeviceWeightResidency::
                                continuationWithSelectedRoutedExperts(
                                    profile.expert_count,
                                    std::vector<int>(
                                        static_cast<std::size_t>(
                                            profile.totalLayerCount()),
                                        0));
                    }
                    mirrored_weight_estimate = WeightMemoryEstimator::estimate(
                        profile,
                        cfg.device,
                        /*shard_index=*/0,
                        /*total_shards=*/1,
                        // This quote contributes only global embedding/head components.
                        // An empty layer interval avoids pricing an unowned dense replica.
                        /*first_layer=*/1,
                        /*last_layer=*/0,
                        mirrored_residency,
                        std::nullopt,
                        weight_components, cfg.native_source_placement, weight_source_policy);
                }
                const std::size_t component_bytes =
                    additional_set ==
                            AdditionalPersistentWeightSet::
                                MirroredDecodeEmbedding
                        ? mirrored_weight_estimate->prepared_embedding_bytes
                        : mirrored_weight_estimate->lm_head_bytes;
                additional_weight_bytes = checkedAdd(
                    additional_weight_bytes,
                    component_bytes,
                    additional_set ==
                            AdditionalPersistentWeightSet::
                                MirroredDecodeEmbedding
                        ? "additional mirrored decode embedding"
                        : "additional mirrored MTP terminal head");
                break;
            }
            case AdditionalPersistentWeightSet::ReplicatedMTPSidecarDense:
            {
                // Earlier pipeline stages participate in grouped verification
                // of their main layers; they do not execute the tail's learned
                // predictor or materialize its replicated weight set.
                if (!owns_terminal_main_layer)
                    break;
                if (profile.mtp_layer_count <= 0 ||
                    main_layer_count >= profile.totalLayerCount())
                {
                    throw std::invalid_argument(
                        "Replicated MTP sidecar admission requires trailing predictor-layer metadata");
                }

                DeviceWeightResidency sidecar_residency;
                if (profile.expert_count > 0 &&
                    !mtp_replica_owns_routed_parents)
                {
                    sidecar_residency =
                        DeviceWeightResidency::continuationWithSelectedRoutedExperts(
                            profile.expert_count,
                            std::vector<int>(
                                static_cast<std::size_t>(profile.totalLayerCount()), 0));
                }

                // Describe precisely the extra layer uses. No globals-only
                // synthetic interval or subtractive correction is needed.
                const auto sidecar =
                    WeightMemoryEstimator::estimate(
                        profile,
                        cfg.device,
                        /*shard_index=*/0,
                        /*total_shards=*/1,
                        main_layer_count,
                        profile.totalLayerCount() - 1,
                        sidecar_residency,
                        std::nullopt,
                        WeightComponentScope::LayersOnly, cfg.native_source_placement, weight_source_policy);
                additional_weight_bytes = checkedAdd(
                    additional_weight_bytes,
                    sidecar.device_bytes,
                    "additional replicated MTP sidecar weights");
                break;
            }
            }
        }
        if (cfg.prepared_weight_admission ==
            PreparedWeightAdmission::ReuseCertifiedCompleteSet)
        {
            /*
             * Keep the complete logical weight footprint in the BOM. The live
             * free-memory reading was taken after this allocation survived a
             * previous runner, so only the incremental admission calculation
             * subtracts it.
             */
            retained_primary_weight_bytes = primary_weight_bytes;
            retained_additional_weight_bytes = additional_weight_bytes;
        }

        // The same compact expert graph can be hosted by a continuation or a
        // follower. Resolve its flattened capacity once; dense TP and request
        // batch geometry must not reinterpret the serial packet declaration.
        std::optional<int> compact_routed_expert_token_rows;
        if (cfg.weight_residency.selectsRoutedExperts() ||
            cfg.execution_role == DeviceExecutionMemoryRole::RoutedExpertParticipant)
        {
            if (cfg.serial_routed_expert_compact_rows < 0)
                throw std::invalid_argument("Compact expert token rows cannot be negative");
            const size_t token_rows = cfg.serial_routed_expert_compact_rows > 0
                ? static_cast<size_t>(cfg.serial_routed_expert_compact_rows)
                : checkedMultiply(static_cast<size_t>(std::max(1, cfg.batch_size)),
                      static_cast<size_t>(activation_seq), "compact expert token rows");
            if (token_rows > static_cast<size_t>(std::numeric_limits<int>::max()))
                throw std::overflow_error("Compact expert token rows exceed integer geometry");
            compact_routed_expert_token_rows = static_cast<int>(token_rows);
        }

        /*
         * Cache planning follows the actual hybrid layer inventory. Full
         * attention contributes sequence-length-scaled KV storage; GDN and
         * MTP rollback state are exposed separately instead of hidden in a
         * workspace reserve.
         */
        if (cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph)
        {
            const auto persistent_state =
                PersistentStateMemoryEstimator::estimate(
                    profile,
                    cfg.device,
                    cfg.batch_size,
                    max_seq,
                    local_kv_heads,
                    mtp_local_kv_heads,
                    local_query_head_start,
                    local_query_heads,
                    cfg.first_layer,
                    last_layer,
                    cfg.kv_precision,
                    mtp_state_role,
                    replicated_dense_decode);
            kv_cache_bytes =
                persistent_state.kv_cache_bytes;
            live_recurrent_state_bytes =
                persistent_state.live_recurrent_state_bytes;
            checkpoint_state_bytes =
                persistent_state.checkpoint_state_bytes;
            sequence_metadata_bytes =
                persistent_state.sequence_metadata_bytes;

            if (cfg.packed_cpu_serving_request)
            {
                const auto format = parseKVStorageFormat(cfg.kv_precision);
                const int mtp_verifier_rows = cfg.packed_cpu_serving_request->mtp_verifier_rows;
                // Pooled MTP: one learned predictor with one attention layer
                // (its shifted page class).
                const bool pooled_mtp = mtp_verifier_rows > 0;
                if (!cfg.device.is_cpu() ||
                    format == KVStorageFormat::BF16 ||
                    cfg.mtp_enabled != pooled_mtp ||
                    // A pipeline stage has pages for K and V of its layers. It has no other state yet.
                    ((cfg.first_layer != 0 || last_layer != profile.mainLayerCount() - 1) &&
                        (pooled_mtp || profile.servingState() || profile.sparseServingState())) ||
                    (pooled_mtp && (persistent_state.mtp_full_attention_layers != 1 ||
                                    (cfg.total_shards == 1 && mtp_local_kv_heads != profile.n_kv_heads))) ||
                    (persistent_state.main_full_attention_layers <= 0 && !profile.servingState()) ||
                    !modelCapabilitiesOf(profile.architecture).packed_cpu_kv ||
                    (cfg.total_shards == 1 && local_kv_heads != profile.n_kv_heads))
                    throw std::invalid_argument("Packed CPU serving plan differs from the geometry of its participant");
                const std::size_t cfg_index = static_cast<std::size_t>(&cfg - device_configs.data());
                packed_heads_per_device[cfg_index] = {local_kv_heads, mtp_local_kv_heads};
                // No ring placeholder: the packed owner is sized once all mandatory
                // host services and the response pool have reached the same physical BOM.
                // A hybrid model keeps its recurrent line, with one local GDN payload
                // per seat: the serving recurrent bank claims exactly those bytes,
                // outside the adaptively sized page pool.
                // Routed-expert weights and MoE workspaces keep their own lines
                // for these seats; only KV moves into the pool.
                kv_cache_bytes = 0;
                sequence_metadata_bytes = 0;
                const auto own_state = profile.servingState();
                live_recurrent_state_bytes = own_state && !own_state->regions.empty()
                    ? CPUServingStateBank::physicalBytes(own_state->regions, cfg.batch_size)
                    : checkedMultiply(live_recurrent_state_bytes, static_cast<std::size_t>(cfg.batch_size),
                                      "recurrent state of the serving seats");
                // Pooled MTP keeps no ring rollback sets: rejected verifier rows
                // are never published, and its only rollback state is the
                // request-owned bank of pending main hidden rows, claimed on
                // this same line.
                if (pooled_mtp) checkpoint_state_bytes = servingMTPState(profile, cfg).physicalBytes();
            }
            if (const auto &serving = cfg.gpu_serving_request)
            {
                auto own = [&]() -> std::optional<ModelServingState> {
                    if (!profile.deepseek_v4) return std::nullopt;
                    auto geom = profile.deepseek_v4->withIndexerStorage(
                        deepseek4::indexerStorage(cfg.deepseek_v4_resolved_routed_prefill_arithmetic));
                    if (cfg.dspark_cuda && serving->drafts)
                    {
                        const auto &m = cfg.dspark_cuda->weights().manifest();
                        const std::size_t ringBytes = m.method() == DrafterMethod::LearnedNextN
                            ? m.contextLayout().ringBytes() : m.contextLayout().stageBytes();
                        geom = geom.withDrafterRings(static_cast<std::uint32_t>(m.stages()), ringBytes);
                    }
                    return geom.servingState();
                }();
                const int cards = static_cast<int>(device_configs.size());
                if (!cfg.device.is_cuda() || cfg.packed_cpu_serving_request || cfg.batch_size != 1 || cfg.total_shards != cards || (cards > 1 && !own) ||
                    (own ? static_cast<bool>(cfg.dspark_cuda) != (serving->drafts > 0) : cfg.mtp_enabled < (serving->drafts > 0)) ||
                    serving->seats <= 0 || cfg.first_layer != 0 || last_layer != profile.mainLayerCount() - 1 ||
                    (own ? (cards == 1 ? !modelCapabilitiesOf(profile.architecture).paged_gpu_kv : !modelCapabilitiesOf(profile.architecture).paged_gpu_group)
                         : persistent_state.main_full_attention_layers <= 0 || !modelCapabilitiesOf(profile.architecture).paged_gpu_kv))
                    throw std::invalid_argument("The serving pool of a GPU differs from the geometry of its participant");
                ++gpu_serving_cards;
                if (own)
                {
                    // Every card keeps the whole attention state: the shards of a layer read the same rows.
                    live_recurrent_state_bytes = GPUServingRegionBank::physicalBytes(own->regions, serving->seats);
                    gpu_seat_state_bytes = std::accumulate(own->regions.begin(), own->regions.end(), std::size_t{0}) * sizeof(float);
                    gpu_serving_own_state = std::move(own);
                    kv_cache_bytes = 0;
                    sequence_metadata_bytes = 0;
                }
                else
                {
                // The pages take what is left after every mandatory line, see below. Recurrent state has a fixed size per seat.
                gpu_serving_attention = {
                    .family = persistent_state.live_recurrent_state_bytes ? KVCacheFamily::Hybrid : KVCacheFamily::AttentionOnly,
                    .format = parseKVStorageFormat(cfg.kv_precision), .layers = persistent_state.main_full_attention_layers,
                    .query_heads = local_query_heads, .kv_heads = local_kv_heads, .head_dim = profile.head_dim,
                    .predictor_layers = serving->drafts ? 1 : 0,
                    .sparse_index = profile.sparseServingState() ? std::optional{profile.sparseServingState()->index} : std::nullopt};
                kv_cache_bytes = 0;
                sequence_metadata_bytes = 0;
                gpu_seat_state_layers = persistent_state.main_gdn_layers;
                gpu_seat_state_bytes = gpu_seat_state_layers ? persistent_state.prefix_hybrid_device_state_bytes : 0u;
                live_recurrent_state_bytes = checkedMultiply(live_recurrent_state_bytes, static_cast<std::size_t>(serving->seats),
                    "recurrent state of the serving seats");
                gpu_sparse_seat_state = {};
                if (profile.flash_next)
                {
                    const auto &fn = *profile.flash_next;
                    gpu_sparse_seat_state.sparse_layers = static_cast<int>(std::ranges::count_if(
                        fn.sparse_decoder_layers,
                        [&](auto layer) { return static_cast<int>(layer) < profile.mainLayerCount(); }));
                    gpu_sparse_seat_state.pool_size = static_cast<int>(fn.compression_ratio);
                    gpu_sparse_seat_state.index_dim = 128;
                    gpu_sparse_seat_state.residual_width = static_cast<int>(fn.residual_width);
                    gpu_sparse_seat_state.ple_conv_history = static_cast<int>(fn.ple_convolution_history);
                    gpu_sparse_seat_state.ple_token_history = static_cast<int>(fn.ple_hash_history_tokens);
                    gpu_seat_state_bytes += gpu_sparse_seat_state.seatBytes();
                    live_recurrent_state_bytes += GPUServingRecurrentStateBank::sparseBytes(serving->seats, gpu_sparse_seat_state);
                }
                if (serving->drafts)
                {
                    if (!gpu_seat_state_layers) throw std::invalid_argument("The predictor of a model without recurrent state has no serving bodies on a GPU");
                    // The predictor has one attention layer. Its rows are one more section of each page, and the hidden row before the next token belongs to the state of a seat.
                    const int hidden_w = profile.flash_next ? static_cast<int>(profile.flash_next->residual_width) : profile.d_model;
                    gpu_serving_attention->layers += 1;
                    gpu_seat_state_bytes += static_cast<std::size_t>(hidden_w) * sizeof(float);
                    const auto geometry = HybridGDNStateGeometry::resolve(profile.n_heads, 0, local_query_heads, profile.gdn_group_count, profile.gdn_time_step_rank,
                        profile.gdn_state_size, profile.gdn_inner_size, profile.gdn_conv_kernel_size);
                    live_recurrent_state_bytes += GPUServingRecurrentStateBank::draftBytes(geometry, gpu_seat_state_layers, profile.gdn_conv_kernel_size, serving->seats,
                        {.hidden_width = hidden_w, .rows = static_cast<int>(servingBodyRows(profile, cfg))}, gpu_sparse_seat_state);
                }
                }
            }

            /*
             * Prefix restore owns a second, concurrent GPU memory surface:
             * one native K/V archive slot per cache family, the serialized
             * main-model GDN state, and (when eligible) a bounded device-hot
             * LRU. These allocations survive graph capture and must be priced
             * before routed experts consume the remaining capacity.
             * An all-GDN pipeline slice archives a complete recurrent image,
             * even though it has no attention block to stage. Do not confuse
             * zero K/V layers with absence of restorable main-model state.
             * Model-owned attention banks (DeepSeek-V4) are restorable state
             * too: the runtime archives them, so admission must price the
             * same tiers rather than admit zero bytes for them.
             */
            const bool has_prefix_main_state =
                persistent_state.main_full_attention_layers > 0 ||
                persistent_state.main_gdn_layers > 0 ||
                persistent_state.main_model_owned_layers > 0;
            // A serving session keeps its prefixes in its own pages, and prices them and the tiers below them further down.
            const bool prefix_enabled =
                cfg.device.is_gpu() &&
                !cfg.gpu_serving_request &&
                cfg.prefix_cache.enabled &&
                cfg.prefix_cache.storage_mode !=
                    PrefixCacheStorageMode::Device &&
                has_prefix_main_state;
            if (prefix_enabled)
            {
                const int prefix_block_tokens =
                    std::max(1, cfg.prefix_cache.block_size);
                const auto logical_block =
                    KVCacheMemoryEstimator::estimateGPULogicalBlock(
                        persistent_state.main_kv_family,
                        prefix_block_tokens,
                        local_kv_heads,
                        profile.head_dim,
                        cfg.kv_precision,
                        cfg.device);
                const size_t one_fa_layer_bytes = checkedAdd(
                    logical_block.k_bytes,
                    logical_block.v_bytes,
                    "prefix logical K/V layer");
                const auto shifted_logical_block =
                    KVCacheMemoryEstimator::estimateGPULogicalBlock(
                        persistent_state.main_kv_family,
                        prefix_block_tokens,
                        mtp_local_kv_heads,
                        profile.head_dim,
                        cfg.kv_precision,
                        cfg.device);
                const size_t one_shifted_fa_layer_bytes = checkedAdd(
                    shifted_logical_block.k_bytes,
                    shifted_logical_block.v_bytes,
                    "prefix shifted logical K/V layer");

                prefix_cache_staging_bytes = checkedAdd(
                    persistent_state.main_full_attention_layers > 0
                        ? one_fa_layer_bytes : 0u,
                    persistent_state.prefix_hybrid_device_state_bytes,
                    "prefix main archive staging");
                if (cfg.mtp_enabled &&
                    persistent_state.mtp_full_attention_layers > 0)
                {
                    prefix_cache_staging_bytes = checkedAdd(
                        prefix_cache_staging_bytes,
                        one_shifted_fa_layer_bytes,
                        "prefix shifted-MTP archive staging");
                }

                PrefixPayloadLayout prefix_capacity_layout;
                prefix_capacity_layout.device = cfg.device;
                prefix_capacity_layout.block_size = prefix_block_tokens;
                prefix_capacity_layout.fa_layers = persistent_state.main_full_attention_layers;
                prefix_capacity_layout.gdn_layers = persistent_state.main_gdn_layers;
                prefix_capacity_layout.bytes_per_fa_layer_k = logical_block.k_bytes;
                prefix_capacity_layout.bytes_per_fa_layer_v = logical_block.v_bytes;
                prefix_capacity_layout.hybrid_device_state_bytes = persistent_state.prefix_hybrid_device_state_bytes;
                prefix_capacity_layout.hybrid_state_bytes = persistent_state.prefix_hybrid_device_state_bytes;
                prefix_capacity_layout.includes_hybrid_state = persistent_state.prefix_hybrid_device_state_bytes > 0;
                if (cfg.mtp_enabled &&
                    persistent_state.mtp_full_attention_layers > 0)
                {
                    prefix_capacity_layout.mtp_origin=profile.flash_next ? MTPShiftedCacheOrigin::VisibleZeroHiddenTokenZero : MTPShiftedCacheOrigin::SuccessorPairsOnly;
                    prefix_capacity_layout.mtp_layers = persistent_state.mtp_full_attention_layers;
                    prefix_capacity_layout.mtp_kv_bytes = checkedMultiply(
                            static_cast<size_t>(
                                persistent_state.mtp_full_attention_layers),
                                one_shifted_fa_layer_bytes,
                                "prefix shifted-MTP payload");
                    prefix_capacity_layout.includes_mtp_state = true;
                }

                /*
                 * A pipeline participant archives terminal state only when
                 * it owns the terminal main-model layer.  Runtime makes the
                 * same decision from PPStageConfig::has_lm_head.  Charging
                 * logits on an earlier PP stage changes the fixed-slot size,
                 * which can paradoxically admit fewer total arena bytes than
                 * the smaller runtime slots would allocate.  Derive both
                 * weight and prefix ownership from this one layer-boundary
                 * fact so the PhysicalMemoryAuthority certificate and the
                 * materialized device-hot slab remain byte identical.
                 */
                if (owns_terminal_main_layer &&
                    cfg.prefix_cache.terminal_state !=
                        PrefixCacheTerminalStateMode::Off)
                {
                    if (cfg.mtp_enabled)
                    {
                        prefix_capacity_layout.terminal_hidden_bytes = checkedMultiply(
                                profile.flash_next ? profile.flash_next->residual_width : static_cast<size_t>(
                                    std::max(0, profile.d_model)),
                                sizeof(float),
                                "prefix terminal hidden state");
                        prefix_capacity_layout.includes_terminal_hidden = true;
                    }

                    size_t terminal_vocab = static_cast<size_t>(
                        std::max(0, profile.vocab_size));
                    // Prefix state consumes the graph's published row. A
                    // native gather assembles the full row even though each
                    // participant projects only its physical vocabulary shard.
                    if (!replicated_dense_decode &&
                        terminal_logits_collective !=
                            MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather &&
                        cfg.mtp_terminal_logits_layout ==
                        MTPTerminalLogitsLayout::VocabularyShardPerParticipant)
                    {
                        terminal_vocab =
                            cfg.tensor_parallel_assignment.has_value()
                                ? static_cast<size_t>(
                                      cfg.tensor_parallel_assignment
                                          ->vocab_count)
                                : (terminal_vocab +
                                   static_cast<size_t>(
                                       std::max(1, cfg.total_shards)) -
                                   1u) /
                                      static_cast<size_t>(
                                          std::max(1, cfg.total_shards));
                    }
                    prefix_capacity_layout.terminal_logits_bytes = checkedMultiply(
                            terminal_vocab,
                            sizeof(float),
                            "prefix terminal logits");
                    prefix_capacity_layout.includes_terminal_logits = true;
                }

                if (profile.flash_next)
                {
                    const bool owns_ple = cfg.first_layer <= static_cast<int>(profile.flash_next->ple_decoder_layer) &&
                        static_cast<int>(profile.flash_next->ple_decoder_layer) <= last_layer;
                    prefix_capacity_layout = qwen4ExpPrefixCapacityLayout(prefix_capacity_layout,
                        {.sparse_layers = static_cast<size_t>(persistent_state.main_sparse_attention_layers),
                         .ple_channels = owns_ple ? profile.flash_next->residual_width : 0u},
                        {.sparse_layers = static_cast<size_t>(persistent_state.mtp_sparse_attention_layers)}, max_seq);
                }
                if (profile.deepseek_v4)
                {
                    // Same authority as the live owner's prefixPayloadCapacityLayout().
                    prefix_capacity_layout.model_state_layers = persistent_state.main_model_owned_layers;
                    // Each block also stores the drafter's context; without it the plan counted more, smaller blocks than the tier allocates.
                    if (cfg.dspark_cuda)
                        prefix_capacity_layout.drafter_endpoint.emplace(cfg.dspark_cuda->weights().manifest().contextLayout(), max_seq);
                    prefix_capacity_layout = deepSeekV4PrefixCapacityLayout(prefix_capacity_layout,
                        deepSeekV4ArchiveGeometry(
                            profile.deepseek_v4->slice(cfg.first_layer, last_layer).withIndexerStorage(
                                deepseek4::indexerStorage(cfg.deepseek_v4_resolved_routed_prefill_arithmetic)),
                            max_seq));
                }
                const size_t prefix_block_bytes = prefix_capacity_layout.totalBytes();

                if (cfg.prefix_cache.storage_mode ==
                        PrefixCacheStorageMode::Tiered &&
                    cfg.prefix_cache.ram_budget_bytes >=
                        prefix_block_bytes &&
                    cfg.prefix_cache.device_budget_bytes >=
                        prefix_block_bytes)
                {
                    prefix_cache_device_hot_bytes =
                        prefixCacheWholeBlockReservationBytes(
                            cfg.prefix_cache.device_budget_bytes,
                        prefix_block_bytes);
                }
                prefix_cache_host_tier_bytes =
                    cfg.prefix_cache.ram_budget_bytes;

                if (cfg.prefix_cache.storage_mode ==
                        PrefixCacheStorageMode::Tiered &&
                    cfg.prefix_cache.disk_budget_bytes > 0u)
                {
                    const auto archive_key = std::make_pair(
                        cfg.world_rank,
                        std::filesystem::path(cfg.prefix_cache.disk_dir)
                            .lexically_normal()
                            .string());
                    if (accounted_prefix_archives.insert(archive_key).second)
                    {
                        prefix_cache_host_staging_bytes =
                            PrefixArchiveIOGeometry::scratchBytes();
                    }
                }
            }
            else if (cfg.packed_cpu_serving_request || cfg.gpu_serving_request)
            {
                // The packed owner prices its retained rows, images and pages
                // together below, after every mandatory line is known.
            }
            else if (
                cfg.device.is_cpu() && cfg.prefix_cache.enabled &&
                !cfg.prefix_cache.slots && // Slots are a root of the arena.
                has_prefix_main_state)
            {
                /*
                 * CPU inference archives directly into the same host
                 * allocator as its live cache. It has no device staging/hot
                 * tier, but the bounded RAM cache is still a concurrent
                 * physical owner and must not disappear from admission.
                 */
                prefix_cache_host_tier_bytes =
                    cfg.prefix_cache.ram_budget_bytes;
                if (cfg.prefix_cache.storage_mode ==
                        PrefixCacheStorageMode::Tiered &&
                    cfg.prefix_cache.disk_budget_bytes > 0u)
                {
                    const auto archive_key = std::make_pair(
                        cfg.world_rank,
                        std::filesystem::path(cfg.prefix_cache.disk_dir)
                            .lexically_normal()
                            .string());
                    if (accounted_prefix_archives.insert(archive_key).second)
                    {
                        prefix_cache_host_staging_bytes =
                            PrefixArchiveIOGeometry::scratchBytes();
                    }
                }
            }
            // Weight sharding spans the full domain, whereas these allocations
            // belong only to an installed rank-local collective. A one-device
            // NodeTP rank must not invent LocalTP just because a peer rank owns
            // another weight shard. Absence and unresolved AUTO are distinct.
            if (cfg.local_tp_backend.has_value())
            {
                if (cfg.local_tp_backend == CollectiveBackendType::AUTO)
                {
                    throw std::invalid_argument(
                        "LocalTP memory planning requires a resolved collective backend");
                }
                collective_bytes =
                    CollectiveMemoryEstimator::localTP(
                        activation_seq,
                        profile.d_model,
                        *cfg.local_tp_backend,
                        profile.deepseek_v4 && cfg.device.is_cuda()
                            ? LocalTPWireContract::NativeFP32Only
                            : LocalTPWireContract::IncludesFP16Conversion)
                        .perDeviceBytes();
            }
            if (cfg.rank_ordered_resources)
            {
                const bool rocm_match = (cfg.local_tp_backend == CollectiveBackendType::RCCL && cfg.device.is_rocm());
                const bool cuda_match = (cfg.local_tp_backend == CollectiveBackendType::NCCL && cfg.device.is_cuda());
                if ((!rocm_match && !cuda_match) || cfg.rank_ordered_resources->device != cfg.device)
                    throw std::invalid_argument("Native peer reduction BOM lost its original GPU collective participant");
                collective_bytes = checkedAdd(collective_bytes, cfg.rank_ordered_resources->device_bytes,
                    "native rank-ordered connector backing");
            }
            if (cfg.local_pipeline_backend.has_value())
                collective_bytes += CollectiveMemoryEstimator::nativePipelineBoundaryBytes(*cfg.local_pipeline_backend);
        }
        // Also without a communicator: the library keeps memory for the process after the last one is gone.
        if (cfg.native_collective_bytes &&
            shared.native_collective_devices.emplace(cfg.world_rank, cfg.device.type, cfg.device.ordinal).second)
            collective_bytes = checkedAdd(collective_bytes, cfg.native_collective_bytes, "native collective library memory");

        // Activation estimation
        int local_n_heads = cfg.tensor_parallel_assignment.has_value()
            ? cfg.tensor_parallel_assignment->head_count
            : profile.n_heads;
        if (cfg.total_shards > 1 &&
            !cfg.tensor_parallel_assignment.has_value())
        {
            local_n_heads = std::max(1, profile.n_heads / cfg.total_shards);
        }
        int local_d_ff = cfg.tensor_parallel_assignment.has_value()
            ? cfg.tensor_parallel_assignment->d_ff_count
            : profile.d_ff;
        if (cfg.total_shards > 1 &&
            !cfg.tensor_parallel_assignment.has_value())
        {
            local_d_ff = std::max(1, profile.d_ff / cfg.total_shards);
        }
        if (replicated_dense_decode)
        {
            // QwenGraphBase reserves one maximum-capacity arena for both
            // phase graphs, so its resident activation widths are full even
            // while the prefill weights remain TP-sharded.
            local_n_heads = profile.n_heads;
            local_d_ff = profile.d_ff;
        }

        if (fixed_ple_pipeline && ownsNgramLookup(profile, cfg)) {
            const auto readers = fixed_ple_pipeline->consumers().size();
            if (fixed_ple_pipeline->requiresVariableGather())
                pipeline_device_bytes = checkedAdd(pipeline_device_bytes, NativeCountedAllGatherLayout(readers).bytes(),
                    "original fixed PLE reader counted gather frame");
        }

        if (cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph)
        {
            activation_bytes = PlanningMemoryQuoteReuse::activation(
                profile,
                continuationActivationGeometry(profile,cfg,ngram_lookup),
                cfg.device);
            if (const auto &paired = cfg.dspark_cpu)
            {
                if (paired->workspace()->targetWidth() > activation_seq)
                    throw std::invalid_argument("DeepSeek-V4 DSpark CPU target width exceeds its original activation arena");
                activation_bytes = checkedAdd(activation_bytes, paired->arena().activationBytes(),
                    "DeepSeek-V4 DSpark CPU canonical activation roots");
            }
            if (cfg.gpu_serving_request && profile.deepseek_v4)
                activation_bytes = checkedAdd(activation_bytes, deepseek4::DeepSeekV4ServingRows::declare(*profile.deepseek_v4,
                    {.device = cfg.device, .rows = static_cast<int>(servingBodyRows(profile, cfg)), .context = max_seq,
                        .cards = cfg.total_shards, .vocabulary = static_cast<int>(profile.vocab_size), .arithmetic = cfg.deepseek_v4_resolved_routed_prefill_arithmetic})->bytes(),
                    "rows of several serving requests");
            if (const auto &paired = cfg.dspark_cuda)
                activation_bytes = checkedAdd(activation_bytes, paired->activationBytes(),
                    "DeepSeek-V4 DSpark CUDA canonical activation roots");

            /*
             * A continuation endpoint may also own routed experts. Its compact
             * packet tensors are outside both the dense BufferArena and the
             * grouped-MoE workspace, so they must be added independently.
             * `routedParticipantActivationBytes()` applies the typed lifetime
             * declaration: a conventional graph retains per-layer packets,
             * while the graph-native serial family retains one packet per
             * independently runnable participant.
             */
            if (cfg.weight_residency.selectsRoutedExperts())
            {
                activation_bytes = checkedAdd(
                    activation_bytes,
                    routedParticipantActivationBytes(
                        profile,
                        cfg,
                        cfg.first_layer,
                        last_layer,
                        activation_seq),
                    "continuation local-expert compact tensors");
            }

            // Only the actual phase-split native LocalTP prefill owns linked
            // state handoff stages. Preserve its original primary assignment;
            // the full maximum-width workspace descriptor is a different role.
            std::optional<gdn_live_state_workspace::Geometry> gdn_handoff;
            if (cfg.device.is_gpu() && replicated_dense_decode && cfg.batch_size > 0 &&
                gdn_live_state_workspace::requiresPublication(
                    checkedMultiply(static_cast<size_t>(cfg.batch_size),
                        static_cast<size_t>(activation_seq), "GDN handoff flattened rows"),
                    gdn_live_state_workspace::ProducerLayout::LinkedParticipant) &&
                cfg.total_shards > 1 && cfg.local_tp_backend &&
                (*cfg.local_tp_backend == CollectiveBackendType::NCCL ||
                 *cfg.local_tp_backend == CollectiveBackendType::RCCL) &&
                profile.gdn_state_size > 0 && profile.gdn_conv_kernel_size > 1)
            {
                const auto primary = HybridGDNStateGeometry::resolve(profile.n_heads,
                    local_query_head_start, local_query_heads, profile.gdn_group_count,
                    profile.gdn_time_step_rank, profile.gdn_state_size,
                    profile.gdn_inner_size, profile.gdn_conv_kernel_size);
                const gdn_live_state_workspace::Geometry candidate{
                    .degree = cfg.total_shards,
                    .state = {.global_key_heads = primary.full_key_heads,
                        .global_value_heads = primary.full_value_heads,
                        .key_width = primary.d_k, .value_width = primary.d_v,
                        .conv_history_length = profile.gdn_conv_kernel_size - 1}};
                const auto conv = candidate.state.resolve(GDNLinkedLiveStateKind::ConvHistory, candidate.degree);
                const auto recurrence = candidate.state.resolve(GDNLinkedLiveStateKind::Recurrence, candidate.degree);
                if (conv && recurrence &&
                    primary.local_conv_state_floats == conv->local_state_floats &&
                    primary.local_recurrence_state_floats == recurrence->local_state_floats &&
                    primary.local_recurrence_state_floats != primary.full_recurrence_state_floats)
                    gdn_handoff = candidate;
            }
            // One shared source-owned candidate policy is used by this BOM
            // and Qwen35's grouped graph lowering. Ordinary/prefill stays original.
            std::optional<gdn_workspace::GPURetainedRecurrenceWorkspace> gdn_retained;
            const bool owns_gdn = std::any_of(profile.tensors.begin(), profile.tensors.end(),
                [&](const auto &tensor) { return tensor.layer_index >= cfg.first_layer &&
                    tensor.layer_index <= last_layer && tensor.name.ends_with(".ssm_out.weight"); });
            if (cfg.device.is_gpu() && cfg.mtp_enabled && !cfg.gpu_serving_request && owns_gdn)
            {
                const int head_start = replicated_dense_decode ? 0 :
                    cfg.tensor_parallel_assignment ? cfg.tensor_parallel_assignment->head_start : cfg.shard_index * local_n_heads;
                const auto state = HybridGDNStateGeometry::resolve(profile.n_heads,
                    head_start, local_n_heads, profile.gdn_group_count, profile.gdn_time_step_rank,
                    profile.gdn_state_size, profile.gdn_inner_size, profile.gdn_conv_kernel_size);
                gdn_retained = gdn_workspace::selectGPUVerifierWorkspace(cfg.mtp_target_query_rows,
                    cfg.generation_request_capacity, state.local_value_heads, state.d_k, state.d_v);
            }
            // Workspace estimation
            workspace_bytes = PlanningMemoryQuoteReuse::workspace(
                profile,
                WorkspaceMemoryGeometry{
                    .source_tensor_index = cfg.source_tensor_index ? cfg.source_tensor_index : PlanningMemoryQuoteReuse::sourceIndex(profile),
                    .device = cfg.device,
                    .device_compute_units = cfg.device_compute_units,
                    .observed_cuda = cfg.observed_cuda,
                    .cpu_execution = cfg.cpu_execution,
                    .batch_size = cfg.batch_size,
                    .gate_up_publication = cfg.gate_up_publication,
                    .down_publication = cfg.down_publication,
                    .ordinary_terminal_projection = cfg.ordinary_terminal_projection,
                    .resident_graph_rows = activation_seq,
                    .max_context_rows = max_seq,
                    .owns_embedding = cfg.owns_embedding,
                    .shard_index = cfg.shard_index,
                    .has_exact_tensor_parallel_assignment =
                        cfg.tensor_parallel_assignment.has_value(),
                    .local_d_ff = local_d_ff,
                    .local_d_ff_start =
                        !replicated_dense_decode &&
                                cfg.tensor_parallel_assignment.has_value()
                            ? cfg.tensor_parallel_assignment->d_ff_start
                            : 0,
                    .native_shared_ffn_width =
                        !replicated_dense_decode && cfg.tensor_parallel_assignment
                            ? cfg.tensor_parallel_assignment->native_shared_ffn_width : std::nullopt,
                    .local_query_head_start =
                        replicated_dense_decode
                            ? 0
                            : (cfg.tensor_parallel_assignment.has_value()
                            ? cfg.tensor_parallel_assignment->head_start
                            : cfg.shard_index * local_n_heads),
                    .local_query_heads = local_n_heads,
                    .local_kv_head_start =
                        replicated_dense_decode
                            ? 0
                            : (cfg.tensor_parallel_assignment.has_value()
                            ? cfg.tensor_parallel_assignment->kv_head_start
                            : cfg.shard_index * local_kv_heads),
                    .local_kv_heads = local_kv_heads,
                    .local_vocab_start =
                        !replicated_dense_decode &&
                                cfg.tensor_parallel_assignment.has_value()
                            ? cfg.tensor_parallel_assignment->vocab_start
                            : 0,
                    .local_vocab = replicated_dense_decode
                        ? profile.vocab_size
                        : (cfg.tensor_parallel_assignment.has_value()
                            ? cfg.tensor_parallel_assignment->vocab_count
                            : 0),
                    .first_layer = cfg.first_layer,
                    .last_layer = last_layer,
                    .total_shards = cfg.total_shards,
                    .gdn_live_state_handoff = gdn_handoff,
                    .apportioned_routed_experts =
                        cfg.weight_residency.selectsRoutedExperts(),
                    .cuda_qfn_persistent_megakernels =
                        cfg.cuda_qfn_persistent_megakernels,
                    .rocm_qfn_persistent_megakernels =
                        cfg.rocm_qfn_persistent_megakernels,
                    .runtime_device_policy_available =
                        cfg.runtime_device_policy_available,
                    .mtp_target_query_rows =
                        cfg.mtp_enabled
                            ? cfg.mtp_target_query_rows
                            : 0,
                    .paged_serving_state = cfg.packed_cpu_serving_request.has_value() || (cfg.gpu_serving_request && (profile.deepseek_v4 || profile.flash_next)),
                    .seat_recurrent_state = cfg.gpu_serving_request.has_value(),
                    .generation_request_capacity = cfg.generation_request_capacity,
                    .gpu_gdn_retention = gdn_retained,
                    .mtp_dense_layout = cfg.mtp_enabled && profile.flash_next_predictor
                        ? std::optional{cfg.mtp_shifted_kv_head_layout} : std::nullopt,
                    .mtp_terminal_logits_layout =
                        replicated_dense_decode
                            ? MTPTerminalLogitsLayout::FullVocabularyPerParticipant
                            : cfg.mtp_terminal_logits_layout,
                    .mtp_terminal_logits_collective =
                        terminal_logits_collective,
                    .compact_routed_expert_token_rows = compact_routed_expert_token_rows,
                    .deepseek_v4_resolved_routed_prefill_arithmetic = cfg.deepseek_v4_resolved_routed_prefill_arithmetic,
                    .deepseek_v4_grouped_routed_intermediate = deepseek4::requiresGroupedRoutedPrefillWorkspace(
                        cfg.deepseek_v4_resolved_routed_prefill_arithmetic)
                        ? MoEIntermediateShardArenaGeometry::resolve(profile, cfg.total_shards, cfg.shard_index,
                            cfg.tensor_parallel_assignment, cfg.first_layer, std::min(last_layer, profile.mainLayerCount() - 1),
                            cfg.gpu_expert_intermediate_tiling, cfg.mtp_shifted_kv_head_layout).routedIntermediate()
                        : 0,
                    .routed_projection_workspace = cfg.routed_projection_workspace,
                    .attention_kv_format = KVCacheMemoryEstimator::attentionExecutionFormat(cfg.kv_precision),
                    .attention_visibility = cfg.device.is_gpu() &&
                            KVCacheMemoryEstimator::attentionExecutionFormat(cfg.kv_precision) == TensorType::FP16
                        ? modelAttentionVisibility(profile.architecture)
                        : attention::AttentionVisibilityPolicy::General,
                    .qfn_hc_up_activation = cfg.qfn_hc_up_activation,
                    .qfn_gdn_output_activation = cfg.qfn_gdn_output_activation,
                    .qfn_fa_output_activation = cfg.qfn_fa_output_activation,
                    .qfn_gdn_qkv_activation = cfg.qfn_gdn_qkv_activation,
                    .weight_components = weight_components,
                    .dspark_cpu_workspace = cfg.dspark_cpu ? cfg.dspark_cpu->workspace() : nullptr,
                });
        }
        else
        {
            activation_bytes = routedParticipantActivationBytes(
                profile,
                cfg,
                cfg.first_layer,
                last_layer,
                activation_seq);
            const WorkspaceMemoryGeometry invocation_geometry{
                    .device = cfg.device,
                    .device_compute_units = cfg.device_compute_units,
                    .observed_cuda = cfg.observed_cuda,
                    .cpu_execution = cfg.cpu_execution,
                    .batch_size = cfg.batch_size,
                    .gate_up_publication = cfg.gate_up_publication,
                    .down_publication = cfg.down_publication,
                        .resident_graph_rows = activation_seq,
                        .max_context_rows = max_seq,
                        .owns_embedding = false,
                        .shard_index = cfg.shard_index,
                        .has_exact_tensor_parallel_assignment =
                            cfg.tensor_parallel_assignment.has_value(),
                        .local_d_ff = local_d_ff,
                        .local_d_ff_start =
                            cfg.tensor_parallel_assignment.has_value()
                                ? cfg.tensor_parallel_assignment->d_ff_start
                                : 0,
                        .native_shared_ffn_width = cfg.tensor_parallel_assignment
                            ? cfg.tensor_parallel_assignment->native_shared_ffn_width : std::nullopt,
                        .local_query_head_start =
                            cfg.tensor_parallel_assignment.has_value()
                                ? cfg.tensor_parallel_assignment->head_start
                                : cfg.shard_index * local_n_heads,
                        .local_query_heads = local_n_heads,
                        .local_kv_head_start =
                            cfg.tensor_parallel_assignment.has_value()
                                ? cfg.tensor_parallel_assignment->kv_head_start
                                : cfg.shard_index * local_kv_heads,
                        .local_kv_heads = local_kv_heads,
                        .local_vocab_start =
                            cfg.tensor_parallel_assignment.has_value()
                                ? cfg.tensor_parallel_assignment->vocab_start
                                : 0,
                        .local_vocab =
                            cfg.tensor_parallel_assignment.has_value()
                                ? cfg.tensor_parallel_assignment->vocab_count
                                : 0,
                        .first_layer = cfg.first_layer,
                        .last_layer = last_layer,
                        .total_shards = cfg.total_shards,
                        .apportioned_routed_experts = true,
                        .generation_request_capacity = cfg.generation_request_capacity,
                        .compact_routed_expert_token_rows = compact_routed_expert_token_rows,
                    };
            const auto* joint = cfg.device.is_cpu() && cfg.cpu_serial_expert_storage
                ? &cfg.cpu_serial_expert_storage->envelope->admitted()->jointRoutes() : nullptr;
            // Source metadata stays whole. Only the existing kernel contract's
            // N/K invocation geometry follows the exact retained F ownership.
            workspace_bytes = joint && *joint
                ? WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(profile,invocation_geometry,
                    (*joint)->cohort()->ownership((*joint)->member()))
                : WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(profile,invocation_geometry);
        }

        // A paired serial plan already coalesces these typed roots with the
        // draft. Ordinary continuations and routed endpoints still price theirs here.
        bool ordinary_cpu_grouped_roots_charged = static_cast<bool>(cfg.dspark_cpu);
        if(cfg.device.is_cpu() && cfg.cpu_serial_expert_storage)
        {
            const auto &declaration=*cfg.cpu_serial_expert_storage;
            if(cfg.concurrent_workspace_owners!=declaration.controller_devices.size())
                throw std::invalid_argument("CPU serial workspace concurrency differs from its admitted controller identities");
            const auto &joint = declaration.envelope->admitted()->jointRoutes();
            const bool direct_cpu_tensor_sharded_continuation =
                cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
                cfg.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
                joint.has_value() &&
                declaration.participant_ids.size() == 1u &&
                std::all_of(declaration.controller_devices.begin(), declaration.controller_devices.end(),
                            [](DeviceId controller) { return controller.is_cpu(); });
            if (direct_cpu_tensor_sharded_continuation)
            {
                // Homogeneous stationary multi-socket CPU TensorSharded TP lowers directly
                // into participant-local MoEExpertComputeStage (sharing one grouped workspace
                // across all layers for the full activation row envelope with local F/P width).
                size_t grouped_rows = checkedMultiply(size_t(std::max(1, cfg.batch_size)),
                    size_t(activation_seq), "CPU F-shard grouped flattened rows");
                if (cfg.mtp_enabled)
                    grouped_rows = std::max(grouped_rows, size_t(std::max(1, cfg.mtp_target_query_rows)));
                grouped_rows = std::max(grouped_rows, declaration.envelope->admitted()->maximumRows());
                const auto grouped = CPUGroupedMoEStorageLayout::declare(grouped_rows,
                    profile.d_model, joint->intermediate(),
                    profile.expert_count, profile.expert_used_count, cfg.device);
                workspace_bytes = checkedAdd(workspace_bytes,
                    std::max(declaration.envelope->admitted()->workspaceBytes(), grouped.physicalBytes()),
                    "CPU F-shard direct grouped expert roots");
                ordinary_cpu_grouped_roots_charged = true;
            }
            else
            {
                const auto grouped=declaration.envelope->admitted()->workspaceBytes();
                workspace_bytes=checkedAdd(workspace_bytes,
                    checkedMultiply(grouped,declaration.participant_ids.size(),"CPU serial grouped endpoint roots"),
                    "CPU serial grouped endpoint roots");
            }
        }

        else if (!ordinary_cpu_grouped_roots_charged && cfg.device.is_cpu() &&
                 profile.architecture != "nemochonk" &&
                 cfg.routed_expert_compact_buffer_lifetime ==
                     RoutedExpertCompactBufferLifetime::PerLayerGraphOwned)
        {
            // Serial overlay topology is wholly authored by its endpoint
            // identities above. A dense-only continuation with no endpoint
            // declaration must not acquire an ordinary bundle merely because
            // the global source model includes routed weights.
            // NemoChonk lowers every FFN/MoE layer into persistent megakernels
            // backed by BufferArena::NEMOCHONK_MEGAKERNEL_SCRATCH, never
            // instantiating CPUGroupedMoEStorageLayout or CPURouterQ8StorageLayout.
            // An actual routed parent in this PP interval authors the local
            // stage. Source expert widths are whole-expert CPU widths even
            // when dense projections use TP; selected weight counts never
            // turn model top-k into the old flattened (rows * K, 1) geometry.
            const bool owns_grouped_stage = std::any_of(
                profile.tensors.begin(), profile.tensors.end(), [&](const auto &tensor)
                {
                    if (!tensor.name.ends_with(".ffn_gate_exps.weight"))
                        return false;
                    const bool ordinary_main = tensor.layer_index >= cfg.first_layer &&
                        tensor.layer_index <= last_layer && tensor.layer_index < profile.mainLayerCount() &&
                        (!cfg.weight_residency.selectsRoutedExperts() ||
                         cfg.weight_residency.selectedRoutedExpertsForLayer(tensor.layer_index) > 0);
                    const bool retained_predictor = cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
                        cfg.mtp_enabled && owns_terminal_main_layer && profile.mtp_layer_count > 0 &&
                        tensor.layer_index >= profile.mainLayerCount() && tensor.layer_index < profile.totalLayerCount();
                    return ordinary_main || retained_predictor;
                });
            if (owns_grouped_stage)
            {
                size_t grouped_rows = checkedMultiply(size_t(std::max(1, cfg.batch_size)),
                    size_t(activation_seq), "CPU grouped ordinary flattened rows");
                if (cfg.mtp_enabled)
                    grouped_rows = std::max(grouped_rows, size_t(std::max(1, cfg.mtp_target_query_rows)));
                if (compact_routed_expert_token_rows)
                    grouped_rows = std::max(grouped_rows, size_t(*compact_routed_expert_token_rows));
                const auto grouped = CPUGroupedMoEStorageLayout::declare(grouped_rows,
                    profile.d_model, profile.expert_feed_forward_length,
                    profile.expert_count, profile.expert_used_count, cfg.device);
                workspace_bytes = checkedAdd(workspace_bytes, grouped.physicalBytes(),
                    "CPU ordinary grouped expert roots");
                ordinary_cpu_grouped_roots_charged = true;
            }
        }

        if (cfg.device.is_cpu() && profile.architecture != "nemochonk" &&
            cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
            !ordinary_cpu_grouped_roots_charged)
        {
            // A continuation may route every row to transported experts and
            // own no local expert stage. Its graph-local router still publishes
            // Q8 hidden rows. Serial endpoint kernels have different producers
            // and their external bundle cannot supply this manager's backing.
            const bool owns_router = std::any_of(profile.tensors.begin(), profile.tensors.end(),
                [&](const auto &tensor)
                {
                    if (inferWeightRole(tensor.name) != WeightRole::MoERouter)
                        return false;
                    // Qwen's FFN builder requires a router and either a
                    // routed parent or the explicit overlay residency role.
                    if (!cfg.weight_residency.selectsRoutedExperts() &&
                        !std::any_of(profile.tensors.begin(), profile.tensors.end(), [&](const auto &parent)
                        { return parent.layer_index == tensor.layer_index &&
                                 parent.name.ends_with(".ffn_gate_exps.weight"); }))
                        return false;
                    const bool ordinary_main = tensor.layer_index >= cfg.first_layer &&
                        tensor.layer_index <= last_layer && tensor.layer_index < profile.mainLayerCount();
                    const bool retained_predictor = cfg.mtp_enabled && owns_terminal_main_layer &&
                        profile.mtp_layer_count > 0 && tensor.layer_index >= profile.mainLayerCount() &&
                        tensor.layer_index < profile.totalLayerCount();
                    return ordinary_main || retained_predictor;
                });
            if (owns_router)
            {
                size_t rows = checkedMultiply(size_t(std::max(1, cfg.batch_size)), size_t(activation_seq),
                    "CPU router ordinary flattened rows");
                if (cfg.mtp_enabled)
                    rows = std::max(rows, size_t(std::max(1, cfg.mtp_target_query_rows)));
                workspace_bytes = checkedAdd(workspace_bytes,
                    CPURouterQ8StorageLayout::declare(rows, profile.d_model, cfg.device).physicalBytes(),
                    "CPU continuation router-only Q8 publication root");
            }
        }

#if defined(HAVE_ROCM) || defined(HAVE_CUDA)
        const auto matches_source = [&](const std::string &name, GGUFTensorType format) {
            const std::string_view expected = tensorTypeName(ggufToTensorType(format));
            const auto matches_format = [&](std::string_view actual) {
                return actual == expected || (format == GGUFTensorType::F16 && actual == "F16") ||
                    (format == GGUFTensorType::F32 && actual == "F32");
            };
            if (const auto &index = weight_source_policy.source_tensor_index) {
                const auto *tensor = index->findTensor(name);
                return tensor && matches_format(tensor->quant_type);
            }
            return std::any_of(profile.tensors.begin(), profile.tensors.end(), [&](const auto &tensor) {
                return tensor.name == name && matches_format(tensor.quant_type);
            });
        };
        const int last_main = std::min(last_layer, profile.mainLayerCount() - 1);
#endif
#ifdef HAVE_ROCM
        if (cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
            cfg.device.is_rocm() && profile.flash_next && cfg.first_layer <= last_main &&
            cfg.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
            useQwen4ExpRetainedM1HCFFN(qfnRetainedM1HCFFNEnabled(cfg.usesGFX906MI50Kernels()), ForwardExecutionPhase::Decode,
                ForwardExecutionRole::MainInference, 1, cfg.batch_size))
        {
            // All serial layers share one slot. Only the owned layers with a
            // matching original source tuple participate in the automatic program.
            for (int layer = cfg.first_layer; layer <= last_main; ++layer)
            {
                if (!qfnRetainedM1HCFFNEnabled(cfg.usesGFX906MI50Kernels() &&
                        hasQwen4ExpRetainedM1HCFFNSources(layer, matches_source)))
                    continue;
                WorkspaceRequirements canonical_barrier;
                MoEWorkspaceBuffers::add(canonical_barrier, MoEWorkspaceBuffers::NATIVE_LAYOUT_BARRIER,
                    FullNativeHCFFNBarrierLayout::bytes * MoEWorkspaceBuffers::kGroupedDescriptorTableSlots,
                    WorkspaceContentLifetime::SerialGraphFamily);
                workspace_bytes = checkedAdd(workspace_bytes,
                    canonical_barrier.total_bytes_with_alignment(),
                    "QFN canonical full HC/FFN serial-family workspace");
                break;
            }
        }
        if (profile.flash_next && cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
            usesRetainedGDNPreAttention(qfnRetainedGDNPreAttentionEnabled(cfg.usesGFX906MI50Kernels()),
                cfg.device, cfg.routed_compute_policy, ForwardExecutionPhase::Decode,
                ForwardExecutionRole::MainInference, 1, cfg.batch_size))
        {
            // Serial layers share one slot. Charge it only if some owned layer selects
            // the native program. Use original source types and the same
            // setup arithmetic already frozen above for prepared weight pricing.
            for (int layer = cfg.first_layer; layer <= last_main; ++layer)
            {
                if (profile.flashNextSparseLayerCount(layer, layer) ||
                    !qfnRetainedGDNPreAttentionEnabled(cfg.usesGFX906MI50Kernels() &&
                        qwen4ExpRetainedGDNSources(layer, matches_source).supports(
                            weight_source_policy.gdn_projection_arithmetic)))
                    continue;
                workspace_bytes = checkedAdd(workspace_bytes,
                    retainedGDNPreAttentionWorkspace().total_bytes_with_alignment(),
                    "QFN retained GDN serial-family workspace");
                break;
            }
        }
        if (profile.flash_next && cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
            usesRetainedROCmQSAAttention(qfnRetainedROCmQSAAttentionEnabled(cfg.usesGFX906MI50Kernels()),
                cfg.device, ForwardExecutionPhase::Decode,
                ForwardExecutionRole::MainInference, 1, cfg.batch_size))
        {
            if (profile.flashNextSparseLayerCount(cfg.first_layer, last_main) > 0)
            {
                workspace_bytes = checkedAdd(workspace_bytes,
                    retainedROCmQSAAttentionWorkspace().total_bytes_with_alignment(),
                    "QFN retained ROCm QSA serial-family workspace");
            }
        }
#endif
#ifdef HAVE_CUDA
        if (profile.flash_next && cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
            usesRetainedCUDAGDN(qfnRetainedCUDAGDNEnabled(true), cfg.device,
                ForwardExecutionPhase::Decode, ForwardExecutionRole::MainInference, 1, cfg.batch_size))
        {
            for (int layer = cfg.first_layer; layer <= last_main; ++layer)
            {
                if (profile.flashNextSparseLayerCount(layer, layer) ||
                    !qfnRetainedCUDAGDNEnabled(
                        qwen4ExpRetainedGDNSources(layer, matches_source).supports(
                            weight_source_policy.gdn_projection_arithmetic)))
                    continue;
                workspace_bytes = checkedAdd(workspace_bytes,
                    retainedCUDAGDNWorkspace().total_bytes_with_alignment(),
                    "QFN retained CUDA GDN serial-family workspace");
                break;
            }
        }
        if (profile.flash_next && cfg.execution_role == DeviceExecutionMemoryRole::ContinuationGraph &&
            usesRetainedCUDAQSAAttention(qfnRetainedCUDAQSAAttentionEnabled(true), cfg.device,
                ForwardExecutionPhase::Decode, ForwardExecutionRole::MainInference, 1, cfg.batch_size))
        {
            if (profile.flashNextSparseLayerCount(cfg.first_layer, last_main) > 0)
            {
                workspace_bytes = checkedAdd(workspace_bytes,
                    retainedCUDAQSAAttentionWorkspace().total_bytes_with_alignment(),
                    "QFN retained CUDA QSA serial-family workspace");
            }
        }
#endif
        // Distinct graph owners can reuse one serial family across shapes,
        // but cannot alias one physical block while they run concurrently.
        workspace_bytes = checkedMultiply(
            workspace_bytes, cfg.concurrent_workspace_owners,
            "concurrent execution workspace owners");
        retained_workspace_bytes = std::min(
            workspace_bytes, cfg.retained_workspace_bytes);

        /*
         * The builder is the only place estimates become admission bytes.
         * Every named DeviceMemoryPlan accessor below is a view over these
         * typed lines, so no later planner can edit a parallel subtotal.
         */
        PhysicalMemoryBOMBuilder bom_builder(cfg.deviceResource());
        bom_builder
            .add(PhysicalMemoryOwner::ImmutableLookupStaging,(cfg.device.is_cpu() || gpu_adaptive)?adaptive_request_bytes:0u,
                 (cfg.device.is_cpu() || gpu_adaptive)?adaptive_request_credit:0u)
            .add(PhysicalMemoryOwner::ImmutableTableStorage,
                 (cfg.device.is_cpu() || native_ngram_lookup) ? native_table_bytes : 0u,
                 (cfg.device.is_cpu() || native_ngram_lookup) ? native_table_credit : 0u)
            .add(
                PhysicalMemoryOwner::PrimaryModelWeights,
                primary_weight_bytes,
                retained_primary_weight_bytes)
            .add(
                PhysicalMemoryOwner::AdditionalModelWeights,
                additional_weight_bytes,
                retained_additional_weight_bytes)
            .add(PhysicalMemoryOwner::KVCache, kv_cache_bytes)
            .add(
                PhysicalMemoryOwner::RecurrentLiveState,
                live_recurrent_state_bytes)
            .add(
                PhysicalMemoryOwner::RecurrentCheckpointState,
                checkpoint_state_bytes)
            .add(
                PhysicalMemoryOwner::SequenceMetadata,
                sequence_metadata_bytes)
            .add(
                PhysicalMemoryOwner::PrefixArchiveStaging,
                cfg.device.is_cpu()
                    ? prefix_cache_host_staging_bytes
                    : prefix_cache_staging_bytes)
            .add(
                PhysicalMemoryOwner::PrefixDeviceTier,
                prefix_cache_device_hot_bytes)
            .add(
                PhysicalMemoryOwner::PrefixHostTier,
                cfg.device.is_cpu()
                    ? prefix_cache_host_tier_bytes
                    : 0u)
            .add(
                PhysicalMemoryOwner::NativeGraphExecutable,
                checkedAdd(captured_graph_bytes, immutable_lookup_executable_bytes, "native lookup terminal close executable"))
            .add(
                PhysicalMemoryOwner::GraphSnapshotArena,
                graph_snapshot_bytes)
            .add(PhysicalMemoryOwner::LocalCollective, collective_bytes)
            .add(PhysicalMemoryOwner::ActivationTransportStaging, pipeline_device_bytes)
            .add(PhysicalMemoryOwner::ActivationArena, checkedAdd(checkedAdd(activation_bytes,
                immutable_lookup_arena_bytes,"mandatory lookup execution arena"),
                // The logits of a body for several requests.
                cfg.gpu_serving_request ? checkedMultiply(checkedMultiply(static_cast<std::size_t>(servingBodyRows(profile, cfg)),
                    static_cast<std::size_t>(profile.vocab_size), "logits of the serving seats"), sizeof(float), "logits of the serving seats") : 0u,
                "logits of the serving seats"))
            .add(
                PhysicalMemoryOwner::ExecutionWorkspace,
                workspace_bytes,
                retained_workspace_bytes)
            .add(
                PhysicalMemoryOwner::WeightLoadStaging,
                cfg.device.is_gpu()
                    ? cfg.weight_load_staging.device_bytes
                    : native_weight_source_staging_bytes);
        // SERVING POOL: the CPU device BOM is the rank-local host BOM; admit the
        // owner line exactly once (the designated config carries the demand).
        if (cfg.device.is_cpu() && cfg.serving_pool_demand_bytes)
            bom_builder.add(PhysicalMemoryOwner::ServingResponsePool,
                            *cfg.serving_pool_demand_bytes);
        auto owned_bom = bom_builder.build();
        if (const auto &paired = cfg.dspark_cpu)
        {
            // Price the entire original pair before any fit decision. Only
            // loader staging is serial; both prepared sets remain live.
            PhysicalMemoryPlanBuilder graph_bom;
            graph_bom.add(owned_bom);
            const auto admitted = paired->extendColdPlan(graph_bom.build()).build();
            owned_bom = *admitted.find(paired->participant());
        }
        if (cfg.post_plan_host_admission_reserve_bytes > 0u)
        {
            const DeviceId host_dev =
                cfg.device.is_cpu()
                    ? cfg.device
                    : (cfg.associated_host_memory ? cfg.associated_host_memory->device : DeviceId::cpu());
            const auto host_key = std::pair{cfg.world_rank, host_dev.toString()};
            auto &extra = post_plan_extra_host_reserve[host_key];
            extra = checkedAdd(
                extra,
                cfg.post_plan_host_admission_reserve_bytes,
                "post-plan host admission reserve");
        }
        if (ownsNgramLookup(profile, cfg) && !cfg.ngram_table_placement)
        {
            const ImmutableRowTablePolicy ngram_pol =
                cfg.ngram_execution_policy.value_or(ImmutableRowTablePolicy{});
            std::optional<ImmutableRowStorage> host_storage;
            switch (ngram_pol.storage)
            {
            case ImmutableRowStoragePreference::Automatic:
            case ImmutableRowStoragePreference::MemoryMapped:
                host_storage = ImmutableRowStorage::MemoryMapped;
                break;
            case ImmutableRowStoragePreference::RAM:
                host_storage = ImmutableRowStorage::RAM;
                break;
            case ImmutableRowStoragePreference::VRAM:
            case ImmutableRowStoragePreference::HostAdaptiveRAMSSD:
            case ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD:
                break;
            }
            if (host_storage)
            {
                const DeviceId host_dev =
                    cfg.device.is_cpu()
                        ? cfg.device
                        : (cfg.associated_host_memory ? cfg.associated_host_memory->device : DeviceId::cpu());
                const auto host_key = std::pair{cfg.world_rank, host_dev.toString()};
                const auto concrete = ImmutableRowTableStoragePolicy::forStorage(
                    *host_storage);
                std::size_t ngram_host_bytes =
                    ImmutableRowTable::physicalBytesForNativeExtent(ngramExtent(profile).nativeBytes(), concrete);
                if (!cfg.ngram_execution_policy)
                {
                    const auto costs = ngramModeMemory(profile, cfg, immutableRowLookupExecution(*host_storage));
                    if (cfg.device.is_cpu())
                        ngram_host_bytes = checkedAdd(ngram_host_bytes, costs.arena, "unresolved CPU ngram lookup arena");
                    ngram_host_bytes = checkedAdd(ngram_host_bytes, costs.mapped, "unresolved ngram lookup staging");
                }
                auto &slot = post_plan_ngram_host_reserve[host_key];
                slot = std::max(slot, ngram_host_bytes);
            }
        }
        if (cpu_ssd_routed_experts)
        {
            struct RoutedLayerTypes
            {
                std::optional<TensorType> gate;
                std::optional<TensorType> up;
                std::optional<TensorType> down;
                std::size_t up_k = 0;
            };
            std::map<int, RoutedLayerTypes> routed_layers;
            for (const auto &tensor : profile.tensors)
            {
                if (tensor.layer_index < cfg.first_layer || tensor.layer_index > last_layer)
                    continue;
                const auto parsed_type = tensorTypeFromName(tensor.quant_type);
                if (!parsed_type)
                    continue;
                if (tensor.name.ends_with(".ffn_gate_exps.weight"))
                    routed_layers[tensor.layer_index].gate = *parsed_type;
                else if (tensor.name.ends_with(".ffn_up_exps.weight"))
                {
                    routed_layers[tensor.layer_index].up = *parsed_type;
                    routed_layers[tensor.layer_index].up_k = tensor.K;
                }
                else if (tensor.name.ends_with(".ffn_down_exps.weight"))
                    routed_layers[tensor.layer_index].down = *parsed_type;
            }
            std::vector<MoERoutedExpertStorageLayerSpec> layer_specs;
            layer_specs.reserve(routed_layers.size());
            const int expert_inter =
                profile.expert_feed_forward_length > 0 ? profile.expert_feed_forward_length : profile.d_ff;
            const int top_k = std::max(1, profile.expert_used_count);
            for (const auto &[layer_idx, types] : routed_layers)
            {
                if (!types.up || !types.down)
                    continue;
                const bool has_gate = types.gate.has_value();
                const int layer_d_in = types.up_k > 0 ? static_cast<int>(types.up_k) : profile.d_model;
                layer_specs.push_back(CpuRoutedExpertStorageCacheGeometry::makeLayerSpec(
                    layer_idx,
                    profile.expert_count,
                    layer_d_in,
                    expert_inter,
                    top_k,
                    has_gate ? *types.gate : TensorType::FP32,
                    *types.up,
                    *types.down,
                    CPUProjectionNumericalPolicy::GPUAlignedExpert,
                    has_gate));
            }
            if (!layer_specs.empty())
            {
                pending_cpu_ssd_caches.push_back(PendingCpuSsdCache{
                    .world_rank = cfg.world_rank,
                    .device = cfg.device,
                    .first_layer = cfg.first_layer,
                    .last_layer = last_layer,
                    .resource = owned_bom.resource(),
                    .policy = cfg.moe_expert_storage_policy,
                    .placement = cfg.native_source_placement,
                    .max_seq = max_seq,
                    .activation_seq = activation_seq,
                    .layer_specs = std::move(layer_specs),
                });
            }
        }
        std::optional<PhysicalMemoryBOM> dspark_cuda_host_bom;
        if (const auto &paired = cfg.dspark_cuda)
        {
            // The draft loads through rank-local host staging; that serial peak
            // belongs to the original CPU allocator beside the CUDA participant.
            if (!cfg.associated_host_memory || !cfg.associated_host_memory->valid() ||
                !cfg.associated_host_memory->device.is_cpu() || cfg.associated_host_memory->world_rank != cfg.world_rank)
                throw std::invalid_argument("DeepSeek-V4 DSpark CUDA quote requires its original rank-local host observation");
            const auto host = cfg.native_context_preparation
                ? cfg.native_context_preparation->originalResource(DeviceId::cpu()) : *cfg.associated_host_memory;
            PhysicalMemoryPlanBuilder graph_bom;
            graph_bom.add(owned_bom);
            graph_bom.add(host, PhysicalMemoryOwner::WeightLoadStaging, 0u);
            const auto admitted = paired->extendColdPlan(graph_bom.build()).build();
            owned_bom = *admitted.find(paired->participant());
            if (const auto *staging = admitted.find(PhysicalMemoryAllocatorIdentity{cfg.world_rank, DeviceId::cpu()}))
                dspark_cuda_host_bom = *staging;
        }
        appendPhysicalPlan(result, DeviceMemoryPlan(owned_bom, max_seq, activation_seq));
        if (dspark_cuda_host_bom)
            appendPhysicalPlan(result, DeviceMemoryPlan(*dspark_cuda_host_bom, max_seq, activation_seq));
        // Fold the complete source-certified host/device contribution through
        // the existing physical merger before any optional capacity is sized.
        // ParentTerminal is test infrastructure and is deliberately absent.
        for(const auto& bom:hosted_ordering.resources())
            appendPhysicalPlan(result,DeviceMemoryPlan(bom,max_seq,activation_seq));
        for(const auto& bom:read_ahead_bom.resources())
            appendPhysicalPlan(result,DeviceMemoryPlan(bom,max_seq,activation_seq));
        // These groups share the table allocator but remain independent opaque
        // owners; extracting table/staging fields must not discard them.
        for(const auto& bom:remote_participant_bom.resources())
            appendPhysicalPlan(result,DeviceMemoryPlan(bom,max_seq,activation_seq));
        for(const auto& bom:adaptive_ordering_bom.resources())
            appendPhysicalPlan(result,DeviceMemoryPlan(bom,max_seq,activation_seq));
        for(const auto& bom:storage_only_bom.resources())
            appendPhysicalPlan(result,DeviceMemoryPlan(bom,max_seq,activation_seq));
        for(const auto& bom:executor_service_bom.resources())
            appendPhysicalPlan(result,DeviceMemoryPlan(bom,max_seq,activation_seq));
        for(const auto& bom:native_context_bom.resources())
            appendPhysicalPlan(result,DeviceMemoryPlan(bom,max_seq,activation_seq));

        if (cfg.device.is_gpu() &&
            (prefix_cache_host_tier_bytes != 0u ||
             prefix_cache_host_staging_bytes != 0u ||
             cfg.weight_load_staging.host_bytes != 0u || pipeline_host_bytes != 0u ||
             (native_table_bytes != 0u && !native_ngram_lookup) || immutable_lookup_host_bytes != 0u ||
             mixed_source_table || mixed_source_staging ||
             (cfg.rank_ordered_resources && cfg.rank_ordered_resources->hostBytes()) ||
             cfg.serving_pool_demand_bytes.has_value()))
        {
            if (!cfg.associated_host_memory.has_value() ||
                !cfg.associated_host_memory->valid() ||
                !cfg.associated_host_memory->device.is_cpu() ||
                cfg.associated_host_memory->world_rank != cfg.world_rank)
            {
                throw std::invalid_argument(
                    "GPU memory admission requires the exact rank-local host-memory resource for its CPU-side allocations");
            }
            if (native_table_bytes && !native_ngram_lookup && cfg.ngram_table_placement &&
                !cfg.ngram_table_placement->containsAllocator({cfg.world_rank, cfg.associated_host_memory->device}))
                throw std::invalid_argument("Ngram host BOM does not match the sealed CPU/NUMA allocator");
            PhysicalMemoryBOMBuilder host_builder(
                *cfg.associated_host_memory);
            host_builder.add(PhysicalMemoryOwner::ImmutableTableStorage,
                gpu_adaptive?mixed_source_table:(native_ngram_lookup ? 0u : native_table_bytes),
                gpu_adaptive?mixed_source_table_credit:(native_ngram_lookup ? 0u : native_table_credit));
            host_builder.add(PhysicalMemoryOwner::ImmutableLookupStaging,
                gpu_adaptive?checkedAdd(mixed_source_staging,immutable_lookup_host_bytes,
                    "original adaptive source plus per-consumer terminal metadata"):
                    checkedAdd(immutable_lookup_host_bytes,adaptive_request_bytes,"hosted channel and shared adaptive request scratch"),
                gpu_adaptive?mixed_source_staging_credit:adaptive_request_credit);
            host_builder.add(
                PhysicalMemoryOwner::PrefixHostTier,
                prefix_cache_host_tier_bytes);
            host_builder.add(
                PhysicalMemoryOwner::PrefixArchiveStaging,
                prefix_cache_host_staging_bytes);
            host_builder.add(
                PhysicalMemoryOwner::WeightLoadStaging,
                checkedAdd(cfg.weight_load_staging.host_bytes,
                    weight_source_policy.sharedArithmetic(cfg.device, profile) ==
                        deepseek4::SharedArithmetic::HopperFP8K128V2
                        ? CPUStoragePlacement::local().physicalBytes<std::uint16_t>(
                            deepseek4::SharedFP8Geometry::packSourceAndScratchBytes() / sizeof(std::uint16_t))
                        : profile.deepseek_v41
                            ? deepSeekV41HostWeightCopyBytes(profile, cfg.device, cfg.shard_index, cfg.total_shards, cfg.tensor_parallel_assignment)
                            : 0u,
                    "cold host copies of dense weights"));
            host_builder.add(PhysicalMemoryOwner::ActivationTransportStaging, pipeline_host_bytes);
            if (cfg.rank_ordered_resources)
                host_builder.add(PhysicalMemoryOwner::LocalCollective, cfg.rank_ordered_resources->hostBytes());
            // SERVING POOL (exactly one config per rank carries the demand; the
            // aggregated host BOM receives the owner line once).
            if (cfg.serving_pool_demand_bytes)
                host_builder.add(PhysicalMemoryOwner::ServingResponsePool,
                                 *cfg.serving_pool_demand_bytes);
            appendPhysicalPlan(
                result,
                DeviceMemoryPlan(
                    host_builder.build(), max_seq, activation_seq));
        }
    }

    // Resolve deferred CPU SSD routed-expert caches AFTER every device in this group has
    // contributed its fixed BOMs (including GPU host upload rings, prefix host tiers, DSpark
    // host staging, and sibling CPU stages), while reserving mandatory post-plan host
    // admissions (n-gram/PLE tables and VisionHostTower).
    if (!pending_cpu_ssd_caches.empty())
    {
        PhysicalMemoryPlanBuilder provisional_builder;
        for (const auto &device_plan : result.devices)
            provisional_builder.add(device_plan.bom());
        const auto provisional_plan = provisional_builder.build();

        std::map<std::pair<int, std::string>, std::vector<std::size_t>> grouped_caches;
        for (std::size_t idx = 0; idx < pending_cpu_ssd_caches.size(); ++idx)
        {
            const auto &entry = pending_cpu_ssd_caches[idx];
            grouped_caches[{entry.world_rank, entry.device.toString()}].push_back(idx);
        }

        for (const auto &[alloc_key, indices] : grouped_caches)
        {
            const auto &first_entry = pending_cpu_ssd_caches[indices.front()];
            const PhysicalMemoryAllocatorIdentity alloc_id{first_entry.world_rank, first_entry.device};
            const auto *prov_bom = provisional_plan.find(alloc_id);
            const std::size_t raw_remaining = prov_bom ? prov_bom->remainingBytes() : 0u;
            std::size_t post_plan_reserve = 0u;
            if (const auto it = post_plan_ngram_host_reserve.find(alloc_key); it != post_plan_ngram_host_reserve.end())
                post_plan_reserve = checkedAdd(post_plan_reserve, it->second, "post-plan ngram host reserve");
            if (const auto it = post_plan_extra_host_reserve.find(alloc_key); it != post_plan_extra_host_reserve.end())
                post_plan_reserve = checkedAdd(post_plan_reserve, it->second, "post-plan extra host reserve");
            const std::size_t net_available =
                raw_remaining > post_plan_reserve ? (raw_remaining - post_plan_reserve) : 0u;
            const std::size_t host_available =
                prov_bom ? prov_bom->resource().admission_available_bytes : 0u;
            const bool auto_sized_ssd_budget =
                std::all_of(indices.begin(), indices.end(), [&](std::size_t idx) {
                    const auto &pol = pending_cpu_ssd_caches[idx].policy;
                    return pol.cache_budget_bytes == 0u && pol.max_cached_experts == 0u;
                });
            constexpr std::size_t kMinHostForOsHeadroom = 4ULL << 30;
            constexpr std::size_t kMinOsHeadroom = 512ULL << 20;
            constexpr std::size_t kMaxOsHeadroom = 2ULL << 30;
            const std::size_t desired_os_headroom =
                (auto_sized_ssd_budget && host_available >= kMinHostForOsHeadroom)
                    ? std::clamp(host_available / 20u, kMinOsHeadroom, kMaxOsHeadroom)
                    : 0u;

            if (indices.size() == 1u)
            {
                auto &entry = pending_cpu_ssd_caches[indices.front()];
                const std::size_t min_floor = CpuRoutedExpertStorageCacheGeometry::minimumRequiredBytes(
                    entry.layer_specs, entry.policy, entry.placement);
                std::size_t effective_available = net_available;
                if (desired_os_headroom > 0u && effective_available > min_floor)
                {
                    effective_available = std::max(
                        min_floor,
                        effective_available > desired_os_headroom
                            ? (effective_available - desired_os_headroom)
                            : min_floor);
                }
                // If physical memory cannot cover the minimum SSD working floor (while the
                // user's explicit policy budget itself is valid), record the minimum-floor BOM
                // so result.fits() becomes false, planLargestFittingResidentGraphRows can step
                // down rows, and PhysicalMemoryPlanAdmissionCertificate rejects cleanly with
                // PhysicalMemoryCapacityExhausted instead of aborting candidate search.
                const bool explicit_budget_below_floor =
                    entry.policy.cache_budget_bytes > 0u && entry.policy.cache_budget_bytes < min_floor;
                auto storage_geom = (!explicit_budget_below_floor && effective_available < min_floor)
                    ? [&]() {
                          MoERoutedExpertStoragePolicy floor_policy = entry.policy;
                          floor_policy.cache_budget_bytes = 0u;
                          return CpuRoutedExpertStorageCacheGeometry::resolve(
                              std::move(entry.layer_specs),
                              floor_policy,
                              min_floor,
                              entry.placement);
                      }()
                    : CpuRoutedExpertStorageCacheGeometry::resolve(
                          std::move(entry.layer_specs),
                          entry.policy,
                          effective_available,
                          entry.placement);
                const auto storage_plan = storage_geom.bom(entry.resource);
                for (const auto &row : storage_plan.resources())
                    appendPhysicalPlan(result, DeviceMemoryPlan(row, entry.max_seq, entry.activation_seq));
                result.cpu_expert_storage_geometries.push_back(AdmittedCpuRoutedExpertStorageGeometry{
                    .world_rank = entry.world_rank,
                    .device = entry.device,
                    .first_layer = entry.first_layer,
                    .last_layer = entry.last_layer,
                    .geometry = std::make_shared<const CpuRoutedExpertStorageCacheGeometry>(std::move(storage_geom)),
                });
            }
            else
            {
                std::vector<std::size_t> min_floors(indices.size(), 0u);
                std::vector<double> weights(indices.size(), 0.0);
                std::size_t total_min_floor = 0u;
                double total_weight = 0.0;
                for (std::size_t j = 0; j < indices.size(); ++j)
                {
                    const auto &entry = pending_cpu_ssd_caches[indices[j]];
                    min_floors[j] = CpuRoutedExpertStorageCacheGeometry::minimumRequiredBytes(
                        entry.layer_specs, entry.policy, entry.placement);
                    total_min_floor = checkedAdd(total_min_floor, min_floors[j], "multi-stage CPU SSD cache floor");
                    double w = 0.0;
                    for (const auto &spec : entry.layer_specs)
                    {
                        const double experts = static_cast<double>(std::max(1, spec.num_experts));
                        w += experts * static_cast<double>(
                                           spec.gate_prepared_bytes_per_expert +
                                           spec.up_prepared_bytes_per_expert +
                                           spec.down_prepared_bytes_per_expert);
                    }
                    weights[j] = std::max(1.0, w);
                    total_weight += weights[j];
                }
                std::size_t remaining_budget = net_available;
                if (desired_os_headroom > 0u && remaining_budget > total_min_floor)
                {
                    remaining_budget = std::max(
                        total_min_floor,
                        remaining_budget > desired_os_headroom
                            ? (remaining_budget - desired_os_headroom)
                            : total_min_floor);
                }
                std::size_t remaining_floors = total_min_floor;
                for (std::size_t j = 0; j < indices.size(); ++j)
                {
                    auto &entry = pending_cpu_ssd_caches[indices[j]];
                    remaining_floors -= min_floors[j];
                    std::size_t share_budget = 0u;
                    if (remaining_budget >= min_floors[j] + remaining_floors)
                    {
                        const std::size_t surplus = remaining_budget - min_floors[j] - remaining_floors;
                        const std::size_t surplus_share =
                            (j + 1u == indices.size())
                                ? surplus
                                : static_cast<std::size_t>((weights[j] / total_weight) * static_cast<double>(surplus));
                        share_budget = min_floors[j] + surplus_share;
                    }
                    else
                    {
                        share_budget = remaining_budget;
                    }
                    const bool explicit_budget_below_floor =
                        entry.policy.cache_budget_bytes > 0u && entry.policy.cache_budget_bytes < min_floors[j];
                    auto storage_geom = (!explicit_budget_below_floor && share_budget < min_floors[j])
                        ? [&]() {
                              MoERoutedExpertStoragePolicy floor_policy = entry.policy;
                              floor_policy.cache_budget_bytes = 0u;
                              return CpuRoutedExpertStorageCacheGeometry::resolve(
                                  std::move(entry.layer_specs),
                                  floor_policy,
                                  min_floors[j],
                                  entry.placement);
                          }()
                        : CpuRoutedExpertStorageCacheGeometry::resolve(
                              std::move(entry.layer_specs),
                              entry.policy,
                              share_budget,
                              entry.placement);
                    const std::size_t consumed = storage_geom.totalAdmittedBytes();
                    remaining_budget = remaining_budget > consumed ? (remaining_budget - consumed) : 0u;
                    const auto storage_plan = storage_geom.bom(entry.resource);
                    for (const auto &row : storage_plan.resources())
                        appendPhysicalPlan(result, DeviceMemoryPlan(row, entry.max_seq, entry.activation_seq));
                    result.cpu_expert_storage_geometries.push_back(AdmittedCpuRoutedExpertStorageGeometry{
                        .world_rank = entry.world_rank,
                        .device = entry.device,
                        .first_layer = entry.first_layer,
                        .last_layer = entry.last_layer,
                        .geometry = std::make_shared<const CpuRoutedExpertStorageCacheGeometry>(std::move(storage_geom)),
                    });
                }
            }
        }
    }


    for (std::size_t cfg_index = 0; cfg_index < device_configs.size(); ++cfg_index)
    {
        const auto &cfg = device_configs[cfg_index];
        if (!cfg.packed_cpu_serving_request) continue;
        const int same_rank = static_cast<int>(std::count_if(device_configs.begin(), device_configs.end(),
            [&](const DevicePlanConfig &other) { return other.world_rank == cfg.world_rank; }));
        if (same_rank != 1)
            throw std::invalid_argument("Packed serving requires one original CPU continuation per rank");
        const int packed_kv_heads = packed_heads_per_device[cfg_index].first;
        const int packed_mtp_kv_heads = packed_heads_per_device[cfg_index].second;
        const auto &request = *cfg.packed_cpu_serving_request;
        const auto allocator = std::find_if(result.devices.begin(), result.devices.end(),
            [&](const DeviceMemoryPlan &row) { return row.bom().resource().sameAllocator(cfg.deviceResource()); });
        if (allocator == result.devices.end())
            throw std::logic_error("Packed serving lost the mandatory physical allocator BOM");
        // A frame holds the attention layers the participant owns; recurrent
        // layers of a hybrid model own no pages (they are priced on their
        // own RecurrentLiveState line, already in the mandatory BOM).
        const bool with_predictor = request.mtp_verifier_rows > 0;
        ServingPageContent content;
        if (auto own_state = profile.servingState())
        {
            content.main = std::move(own_state->sections);
            if (with_predictor) content.shifted = std::move(own_state->predictor);
        }
        else
        {
            int attention_layers = 0;
            const int last_layer = cfg.last_layer >= 0 ? cfg.last_layer : profile.mainLayerCount() - 1;
            for (int layer = cfg.first_layer; layer <= last_layer; ++layer)
                attention_layers += PersistentStateMemoryEstimator::isFullAttentionLayer(profile, layer) ? 1 : 0;
            const auto sparse = profile.sparseServingState();
            content = ServingPageContent::attention(attention_layers, with_predictor, packed_kv_heads, profile.head_dim,
                parseKVStorageFormat(cfg.kv_precision), sparse ? std::optional(sparse->index) : std::nullopt, packed_mtp_kv_heads);
        }
        PhysicalMemoryBOMBuilder complete(allocator->bom());
        {
            // Recurrent checkpoints of a hybrid model are optional cache
            // content. They take at most a quarter of what the pool could
            // use, and none when one full-context request then no longer fits.
            const auto pool_budget = request.tiers.pool_cap_bytes
                ? std::min(request.tiers.pool_cap_bytes, allocator->bom().remainingBytes())
                : allocator->bom().remainingBytes();
            const auto records = static_cast<std::size_t>(cfg.batch_size) + request.tiers.idle_prefixes;
            // Every running request can publish its terminal row. Idle prompts
            // share what 1/64 of the budget holds; one without a row computes
            // its last token again.
            const bool terminal = cfg.prefix_cache.enabled &&
                cfg.prefix_cache.terminal_state == PrefixCacheTerminalStateMode::On;
            if (terminal && (cfg.batch_size <= 0 || profile.vocab_size <= 0))
                throw std::invalid_argument("Pooled terminal logits require positive CPU vocabulary and seats");
            // With MTP the hidden state of the last token is kept with its logits.
            const bool mtp = request.mtp_verifier_rows > 0;
            const std::size_t row_floats = terminal ? profile.vocab_size + (mtp ? servingMTPState(profile, cfg).residual_width : 0) : 0;
            std::size_t terminal_rows = terminal
                ? std::min(records, cfg.batch_size + pool_budget / 64 / (row_floats * sizeof(float))) : 0;
            if (request.agreed) terminal_rows = std::min(terminal_rows, request.agreed->terminal_rows);
            const std::size_t terminal_bytes = terminal ? CPUStorageRoot<float>(
                checkedMultiply(terminal_rows, row_floats, "pooled terminal logits"),
                PhysicalMemoryOwner::PrefixHostTier, cfg.device).physicalBytes() : 0;
            const std::size_t seat_bytes = cfg.prefix_cache.enabled
                ? allocator->bom().bytes(PhysicalMemoryOwner::RecurrentLiveState) / static_cast<std::size_t>(cfg.batch_size) +
                    (profile.flash_next ? (profile.sparseServingState()->arena_floats +
                        (mtp ? profile.flash_next->residual_width : 0u)) * sizeof(float) : 0u)
                : 0u;
            const PooledCheckpointPolicy checkpoint_policy{request.geometry.page_tokens, terminal, mtp};
            const std::size_t images_per_record = seat_bytes
                ? checkpoint_policy.imagesPerRecord(allocator->max_seq_len()) : 0u;
            std::size_t images = seat_bytes
                ? std::min(checkedMultiply(records, images_per_record,
                               "pooled recurrent checkpoints"), pool_budget / 4 / seat_bytes)
                : 0u;
            if (request.agreed) images = std::min(images, request.agreed->images);
            std::optional<PagedKVInstancePlan> packed;
            std::optional<PagedKVInstancePlan> shifted; ///< The predictor's page class, with MTP only.
            std::size_t image_bytes = 0;
            for (;; images = 0)
            {
                image_bytes = images ? CPUStorageRoot<float>(images * (seat_bytes / sizeof(float)),
                    PhysicalMemoryOwner::PrefixHostTier, cfg.device).physicalBytes() : 0u;
                PhysicalMemoryBOMBuilder with_checkpoints(allocator->bom());
                auto limits = request.tiers;
                const auto retained = terminal_bytes + image_bytes;
                if (retained)
                    with_checkpoints.add(PhysicalMemoryOwner::PrefixHostTier, retained);
                if (limits.pool_cap_bytes && retained)
                {
                    if (!images && limits.pool_cap_exact && limits.pool_cap_bytes <= retained)
                        throw PhysicalMemoryCapacityExhausted("Packed terminal rows exhaust --prefix-cache-ram-budget-mb");
                    // The PMA already subtracts these rows from physical availability;
                    // the user limit independently covers them and the KV pages.
                    limits.pool_cap_bytes = limits.pool_cap_bytes > retained
                        ? limits.pool_cap_bytes - retained : 1;
                }
                if (request.agreed) limits.idle_prefixes = std::min(limits.idle_prefixes, request.agreed->idle_prefixes);
                // Main and MTP-shifted histories are separate page classes: each
                // has its own instance, priced as its own contribution, and the
                // budget is split between them by per-token frame bytes.
                if (auto roles = planPackedCPUServing(with_checkpoints.build(), limits, request.geometry,
                        cfg.batch_size, allocator->max_seq_len(), content, CPUStoragePlacement::local(),
                        request.agreed ? request.agreed->frames : 0))
                {
                    packed = std::move(roles->main);
                    shifted = std::move(roles->shifted);
                }
                if (packed || !images) break;
            }
            if (!packed)
                throw PhysicalMemoryCapacityExhausted(
                    std::string("Packed CPU KV cannot hold one full-context request ") +
                    (mtp ? "in both the main and the MTP-shifted history " : "") +
                    "within --prefix-cache-ram-budget-mb and the remaining physical capacity");
            if (terminal_bytes + image_bytes)
                complete.add(PhysicalMemoryOwner::PrefixHostTier, terminal_bytes + image_bytes);
            packed->terminal_rows = terminal_rows;
            packed->recurrent_checkpoint_images = images;
            packed->recurrent_image_bytes = seat_bytes;
            packed->retained_state_bytes = terminal_bytes + image_bytes;
            complete.add(PhysicalMemoryOwner::KVCache, packed->total_bytes);
            if (device_configs.size() == 1)
                result.packed_cpu_serving_kv_ = std::make_shared<const PagedKVInstancePlan>(std::move(*packed));
            if (shifted)
            {
                shifted->mtp_state = servingMTPState(profile, cfg);
                complete.add(PhysicalMemoryOwner::KVCache, shifted->total_bytes);
                if (device_configs.size() == 1)
                    result.packed_cpu_serving_shifted_kv_ = std::make_shared<const PagedKVInstancePlan>(std::move(*shifted));
            }
        }
        *allocator = DeviceMemoryPlan(complete.build(), allocator->max_seq_len(), allocator->activation_seq_len());
    }

    if (gpu_serving_cards)
    {
        const auto &cfg = device_configs.front();
        const auto &request = *cfg.gpu_serving_request;
        const auto rowOf = [&](const DevicePlanConfig &card) -> DeviceMemoryPlan & {
            const auto row = std::ranges::find_if(result.devices, [&](const DeviceMemoryPlan &it) { return it.bom().resource().sameAllocator(card.deviceResource()); });
            if (row == result.devices.end()) throw std::logic_error("A card of a GPU serving session has no mandatory plan");
            return *row;
        };
        if (static_cast<std::size_t>(gpu_serving_cards) != device_configs.size()) throw std::logic_error("Every card of a GPU serving session needs the request for it");
        // All cards do the same with the same pages. So the card with the least memory left gives the size of the session.
        const auto shadow_req = buildLMHeadShadowAdmissionRequest(profile, device_configs);
        std::size_t left = std::numeric_limits<std::size_t>::max();
        std::size_t left_with_shadow = std::numeric_limits<std::size_t>::max();
        for (const auto &card : device_configs)
        {
            const auto &other = *card.gpu_serving_request;
            if (other.seats != request.seats || other.geometry.page_tokens != request.geometry.page_tokens || other.geometry.chunk_tokens != request.geometry.chunk_tokens ||
                other.window_steps != request.window_steps || other.drafts != request.drafts || other.records_logits != request.records_logits || other.most_bytes != request.most_bytes ||
                other.lower_tier.has_value() != request.lower_tier.has_value() || card.prefix_cache.enabled != cfg.prefix_cache.enabled ||
                card.prefix_cache.device_budget_bytes != cfg.prefix_cache.device_budget_bytes || rowOf(card).max_seq_len() != rowOf(cfg).max_seq_len())
                throw std::invalid_argument("The cards of a GPU serving session have different requests");
            std::size_t card_left = rowOf(card).bom().remainingBytes();
            if (ownsNgramLookup(profile, card) && !card.ngram_table_placement &&
                card.ngram_execution_policy && !card.ngram_execution_policy->isFixedHeadSharded() &&
                card.ngram_execution_policy->storage == ImmutableRowStoragePreference::VRAM)
            {
                const std::size_t ngram_vram = ngramExtent(profile).nativeBytes();
                card_left = card_left > ngram_vram ? (card_left - ngram_vram) : 0u;
            }
            left = std::min(left, card_left);
            std::size_t card_left_shadow = card_left;
            for (const auto &p : shadow_req.participants)
            {
                if (!card.deviceResource().sameAllocator(p.resource)) continue;
                const std::size_t weight_credit = p.already_resident ? p.shadow_weight_bytes : 0u;
                const std::size_t delta = (p.shadow_weight_bytes - weight_credit) + p.shadow_workspace_bytes;
                const std::size_t reserve = p.already_resident ? delta : (delta + kLMHeadShadowSafetyMarginBytes);
                card_left_shadow = card_left_shadow > reserve ? (card_left_shadow - reserve) : 0u;
                break;
            }
            left_with_shadow = std::min(left_with_shadow, card_left_shadow);
        }
        const int context = rowOf(cfg).max_seq_len();
        GPUServingGeometry session;
        session.cards = static_cast<std::uint32_t>(gpu_serving_cards);
        session.seats = static_cast<std::uint32_t>(request.seats);
        session.context = static_cast<std::uint32_t>(context);
        session.page_rows = static_cast<std::uint32_t>(request.geometry.page_tokens);
        session.most_chunk_rows = static_cast<std::uint32_t>(request.geometry.chunk_tokens);
        session.most_body_rows = servingMostBodyRows(profile, cfg);
        session.most_steps = static_cast<std::uint32_t>(request.window_steps);
        session.vocabulary = static_cast<std::uint32_t>(profile.vocab_size);
        session.records_logits = request.records_logits;
        session.reuses_prefixes = cfg.prefix_cache.enabled;
        session.state_bytes = gpu_seat_state_bytes;
        session.state_spans = static_cast<std::uint32_t>(gpu_seat_state_layers) * (profile.gdn_conv_kernel_size > 1 ? 2u : 1u)
            + static_cast<std::uint32_t>(gpu_sparse_seat_state.spanCount());
        session.most_drafts = static_cast<std::uint32_t>(request.drafts);
        session.hidden_width = request.drafts ? static_cast<std::uint32_t>(profile.flash_next ? profile.flash_next->residual_width : profile.d_model) : 0u;
        session.state_spans += request.drafts != 0;
        session.counted_pieces = servingCountedPieces(profile, cfg);
        if (gpu_serving_own_state)
        {
            session.state_spans = static_cast<std::uint32_t>(gpu_serving_own_state->regions.size());
            session.hidden_width = 0u;
            session.block_drafts = (cfg.dspark_cuda && request.drafts)
                ? static_cast<std::uint32_t>(cfg.dspark_cuda->weights().manifest().proposalLimit()) : 0u;
            const std::uint32_t is_dspark_block =
                (session.block_drafts && cfg.dspark_cuda->weights().manifest().method() != DrafterMethod::LearnedNextN) ? 1u : 0u;
            session.batched_block_drafts = is_dspark_block;
            session.mixed_block_verify = is_dspark_block;
            session.confidence_scheduled = is_dspark_block;
            // Leave session.cost_*_us at 0 so the serving window calibrates the affine step cost
            // ledger once at runtime startup on the live GPU(s), model weights, and quantization.
            if (profile.deepseek_v4->image_bank_rows)
            {
                session.image_token = deepseek4::kImageSentinelBase;
                session.image_tokens = static_cast<std::uint32_t>(deepseek4::kImageSentinelCount);
            }
        }
        session.pages = gpu_serving_own_state ? GPUServingPages::of(*gpu_serving_own_state, request.geometry.page_tokens, cfg.device)
                                              : GPUServingPages::of(*gpu_serving_attention, request.geometry.page_tokens, cfg.device);
        // Every seat can fill its context, and prompts that nobody runs may use the budget of the prefix cache on the device.
        const bool smallest = request.most_bytes && !*request.most_bytes;
        const auto stagingPagesFor = [&](std::size_t avail) -> std::uint32_t {
            if (!request.lower_tier) return 0u;
            const std::size_t chunk = request.geometry.chunk_tokens / request.geometry.page_tokens;
            return static_cast<std::uint32_t>(std::clamp(smallest ? chunk : avail / 16 / session.pages.frame_bytes, chunk, std::max(chunk, kMostGPUServingStagingPages)));
        };
        if (shadow_req.eligible())
        {
            // Keep Track 70 LMHead shadow headroom (slab + workspace + safety margin) out of greedy
            // KV-pool sizing whenever the card fits both the shadow slab and at least one full context,
            // preventing session.fit() from starving selectLMHeadShadowAdmission() into Standard1Pass.
            const std::size_t candidate_left = (request.most_bytes && !smallest)
                ? std::min(left_with_shadow, *request.most_bytes) : left_with_shadow;
            auto probe = session;
            probe.staging_pages = stagingPagesFor(candidate_left);
            const std::size_t probe_staging = probe.stagingBytes();
            const auto [least_pages, least_others] = probe.leastBytes();
            if (candidate_left >= probe_staging && candidate_left - probe_staging >= least_pages + least_others)
                left = left_with_shadow;
        }
        if (request.most_bytes && !smallest) left = std::min(left, *request.most_bytes);
        const std::size_t kept = cfg.prefix_cache.enabled ? cfg.prefix_cache.device_budget_bytes / session.pages.frame_bytes : 0;
        std::size_t staging = 0;
        if (request.lower_tier)
        {
            // At least one prompt chunk, and at most a sixteenth of the memory that is left.
            session.staging_pages = stagingPagesFor(left);
            staging = session.stagingBytes();
            if (staging >= left)
                throw PhysicalMemoryCapacityExhausted("The GPU has " + std::to_string(left >> 20) + " MiB left for KV pages, and exchanging pages with RAM takes " +
                    std::to_string(staging >> 20) + " MiB of it; use a smaller context (-c), a lower --parallel, or --prefix-cache-storage device");
            left -= staging;
        }
        if (!session.fit(left, smallest ? session.pagesPerRequest() : std::size_t(session.seats) * session.pagesPerRequest() + kept, smallest ? 0 : kMostGPUServingCheckpoints))
        {
            const auto [pages, others] = session.leastBytes();
            const auto mib = [](std::size_t bytes) { return std::to_string((bytes + (std::size_t(1) << 20) - 1) >> 20) + " MiB"; };
            throw PhysicalMemoryCapacityExhausted("The GPU has " + std::to_string(left >> 20) + " MiB left to serve requests, but the pages of one context of " +
                std::to_string(session.context) + " tokens take " + mib(pages) + " and the working memory of " + std::to_string(session.seats) + " requests " + mib(others) +
                "; use a smaller context (-c) or a lower --parallel");
        }
        const std::size_t images = session.checkpointBytes();
        if (auto reason = session.refusal(); !reason.empty()) throw std::invalid_argument("Serving on the GPU is refused: " + reason);
        for (const auto &card : device_configs)
        {
            auto &row = rowOf(card);
            PhysicalMemoryBOMBuilder complete(row.bom());
            complete.add(PhysicalMemoryOwner::KVCache, session.frameBytes());
            complete.add(PhysicalMemoryOwner::SequenceMetadata, session.controlBytes());
            if (images) complete.add(PhysicalMemoryOwner::RecurrentCheckpointState, images);
            if (staging) complete.add(PhysicalMemoryOwner::PrefixArchiveStaging, staging);
            row = DeviceMemoryPlan(complete.build(), context, row.activation_seq_len());
        }
        if (request.lower_tier)
        {
            // This can add a row for the host, so the rows found before are not valid any more.
            auto lower = planGPUServingLowerTier(profile, cfg, session,
                gpu_serving_attention ? gpu_serving_attention->format : KVStorageFormat::FP32, context, result);
            session.away_pages = static_cast<std::uint32_t>(lower.pool_geometry.frames);
            result.gpu_serving_lower_tier_ = std::make_shared<const PagedKVInstancePlan>(std::move(lower));
        }
        result.gpu_serving_ = std::make_shared<const GPUServingGeometry>(std::move(session));
    }

    /* Seal one aggregate before any fit decision. Per-device rows below are
     * presentation only; allocation authority comes from MemoryPlan::admit(). */
    result.sealPhysicalPlan();

    /* Diagnose this group's physical contributions. A multi-group caller must
     * admit the complete aggregate: an individually fitting stage does not
     * prove that the other stages can share the same allocator. */
    for (const auto &device_plan : result.devices)
    {
        if (!device_plan.fits())
        {
            std::ostringstream msg;
            msg << device_plan.bom().resource().id() << ": need "
                << formatMB(device_plan.incremental_bytes())
                << " of new allocation but only "
                << formatMB(device_plan.device_free_bytes()) << " available"
                << " (deficit: " << formatMB(device_plan.deficit()) << ")";
            result.diagnostics.push_back(msg.str());
        }
        else if (device_plan.remaining() < 256ULL * 1024 * 1024)
        {
            std::ostringstream msg;
            msg << device_plan.bom().resource().id()
                << ": tight fit — only "
                << formatMB(device_plan.remaining()) << " unallocated";
            result.diagnostics.push_back(msg.str());
        }
    }

    return result;
}

MemoryPlan MemoryPlanner::plan(
    const ModelMemoryProfile &profile,
    const std::vector<DevicePlanConfig> &device_configs)
{
    auto groups = planGroups(profile, std::span(&device_configs, 1));
    return std::move(groups.front());
}

std::vector<MemoryPlan> MemoryPlanner::planGroups(
    const ModelMemoryProfile &profile,
    std::span<const std::vector<DevicePlanConfig>> device_groups)
{
    if (device_groups.empty())
        throw std::invalid_argument("Memory planning requires an explicit ownership-group inventory");
    // Packed CPU admission currently belongs to one original rank-local continuation.
    // Never price an elastic owner against a partial group of a shared allocator.
    for (const auto &group : device_groups)
        for (const auto &cfg : group)
            if (cfg.packed_cpu_serving_request && (device_groups.size() != 1 || group.size() != 1 ||
                !cfg.device.is_cpu() || cfg.execution_role != DeviceExecutionMemoryRole::ContinuationGraph))
                throw std::invalid_argument("Packed serving requires one original CPU continuation");
    SharedOwnerIdentities shared;
    std::map<std::pair<int,std::string>,std::vector<DevicePlanConfig>> adaptive_consumers;
    std::map<std::pair<int,std::string>,std::shared_ptr<const ResolvedImmutableRowTablePlacement>> resolved_host_providers;
    std::map<std::pair<int,std::string>,std::shared_ptr<const ResolvedImmutableRowTablePlacement>> resolved_ngram_consumers;
    for(const auto &group:device_groups)for(const auto &cfg:group)
    {
        if(!ownsNgramLookup(profile,cfg) || !cfg.ngram_table_placement)continue;
        const auto &placement=cfg.ngram_table_placement;
        const auto consumer_key=std::pair{cfg.world_rank,cfg.device.toString()};
        const auto [previous,first]=resolved_ngram_consumers.emplace(consumer_key,placement);
        if(!first && *previous->second!=*placement)
            throw std::invalid_argument("One original ngram consumer cannot share conflicting storage modes or resolved source layouts");
        const auto execution=placement->lookupForConsumer({cfg.world_rank,cfg.device});
        if(execution!=ImmutableRowLookupExecution::HostProvider && execution!=ImmutableRowLookupExecution::AdaptiveGPUCache)continue;
        const auto owner=placement->isGPUAdaptive()?placement->gpuAdaptiveLayout().sourceServices().front().allocator:
            placement->allocators().front();const auto key=std::pair{owner.world_rank,owner.device.toString()};
        const auto [prior,inserted]=resolved_host_providers.emplace(key,placement);
        if(!inserted && *prior->second!=*placement)
            throw std::invalid_argument("One shared host provider cannot deduplicate conflicting resolved layouts/requests/live envelopes");
        if(placement->isHostAdaptive() && immutableRowTableMaximumLiveIds(ngramActivationRows(profile,cfg),cfg.batch_size,
            ngramRowsPerToken(profile),cfg.mtp_target_query_rows,cfg.mtp_enabled?cfg.mtp_target_query_rows:0)>
                placement->hostAdaptiveMaximumLiveRows())
            throw std::invalid_argument("Resolved adaptive provider is smaller than an actual consumer's live-ID envelope");
        if(placement->isGPUAdaptive())
        {
            requireGPUAdaptiveDomain(profile,cfg);
            if(immutableRowTableMaximumLiveIds(ngramActivationRows(profile,cfg),cfg.batch_size,
                profile.flash_next->ple_heads,cfg.mtp_target_query_rows,cfg.mtp_enabled?cfg.mtp_target_query_rows:0)>
                    placement->gpuAdaptiveMaximumLiveRows())
                throw std::invalid_argument("Resolved mixed domain cannot shrink its original live-ID envelope");
        }

    }
    for (const auto& [sourceKey, placement] : resolved_host_providers) {
        if (!placement->isGPUAdaptive() || placement->gpuAdaptiveLayout().consumers().size()<2)continue;
        const DevicePlanConfig* original = nullptr;
        for (const auto& group : device_groups) for (const auto& cfg : group)
            if (ownsNgramLookup(profile, cfg) && cfg.ngram_table_placement == placement) {
                requireGPUAdaptiveDomain(profile, cfg);
                original = &cfg;
            }
        if (!original) throw std::logic_error("Grouped resolved source has no original consumer");
        const auto devices = ngramGPUResources(*original);
        const auto& layout = placement->gpuAdaptiveLayout();
        PhysicalMemoryPlanBuilder complete;
        if(layout.adaptiveGPUDomain()==ImmutableRowTableAdaptiveGPUDomain::ConsumerLocal){
            const auto mandatory=AdaptiveImmutableLookupGeometry::consumerLocalMandatoryBOM(layout,ngramNativeSource(profile),
                placement->gpuAdaptiveRequest(),devices,*original->associated_host_memory,original->native_ordering_events);
            const auto optional=AdaptiveImmutableLookupGeometry::consumerLocalSlotDependentBOM(layout,ngramNativeSource(profile),
                placement->gpuAdaptiveRequest(),devices,*original->associated_host_memory,original->native_ordering_events);
            for(const auto& row:mandatory.resources())complete.add(row);
            for(const auto& row:optional.resources())complete.add(row);
        }else{
            const auto geometry=AdaptiveImmutableLookupGeometry::fromLayoutWithLocalHot(layout,ngramNativeSource(profile),
                placement->gpuAdaptiveRequest(),placement->gpuAdaptiveLocalHotCaches());
            const auto mandatory=geometry.mandatoryBOMWithOrderingProjection(devices,*original->associated_host_memory,original->native_ordering_events);
            const auto optional=geometry.cacheBOM(devices,*original->associated_host_memory);
            const auto remote=qwen4exp::PooledImmutableRetainedParticipantBudget::completeBOM(geometry,
                original->native_context_preparation->originalResource(DeviceId::cpu()),devices,
                ownerGraphObjects(device_groups,devices),original->native_ordering_events);
            // Retained local roots have independent optional cache/publication
            // growth; cacheBOM covers only the shared pool and RAM slots.
            const auto local_optional=geometry.localHotSlotDependentBOM(
                devices,*original->associated_host_memory,original->native_ordering_events);
            for(const auto& plan:{mandatory,optional,local_optional,remote})
                for(const auto& row:plan.resources())complete.add(row);
        }
        const auto plan = complete.build();
        for (const auto consumer : layout.consumers())
            shared.gpu_adaptive_grouped.emplace(std::pair{consumer.world_rank, consumer.device.toString()}, plan);
    }
    for(const auto &group:device_groups)for(const auto &cfg:group)
    {
        if(!ownsNgramLookup(profile,cfg) || !cfg.ngram_execution_policy || (!cfg.ngram_execution_policy->isHostAdaptive() && !cfg.ngram_execution_policy->isGPUAdaptive()) || cfg.ngram_table_placement)continue;
        const auto host=cfg.device.is_cpu()?cfg.deviceResource()
            :cfg.associated_host_memory.value_or(PhysicalMemoryResource{});
        if(!host.valid() || !host.device.is_cpu() || host.world_rank!=cfg.world_rank)
            throw std::invalid_argument("Host adaptive consumers require their exact pre-quota CPU resource");
        const auto key=std::pair{host.world_rank,host.device.toString()};
        if(resolved_host_providers.contains(key))
            throw std::invalid_argument("Shared host provider cannot mix unresolved and resolved adaptive admission");
        adaptive_consumers[key].push_back(cfg);
    }
    for(const auto &[key,configs]:adaptive_consumers)
    {
        const auto &first=configs.front();const auto &policy=*first.ngram_execution_policy;
        const auto host=first.device.is_cpu()?first.deviceResource()
            :first.associated_host_memory.value();
        std::size_t maximum=0;
        for(const auto &cfg:configs)
        {
            if(*cfg.ngram_execution_policy!=policy || cfg.ngram_host_placement!=first.ngram_host_placement)
                throw std::invalid_argument("Shared host adaptive consumers have conflicting policy/locality before admission");
            maximum=std::max(maximum,immutableRowTableMaximumLiveIds(ngramActivationRows(profile,cfg),cfg.batch_size,
                ngramRowsPerToken(profile),cfg.mtp_target_query_rows,cfg.mtp_enabled?cfg.mtp_target_query_rows:0));
        }
        const std::vector<std::vector<DevicePlanConfig>> groups{configs};
        const auto input=immutableRowTablePlacementInput(profile,groups,host,first.ngram_host_placement);
        if(policy.isGPUAdaptive())
        {
            for(const auto &cfg:configs)requireGPUAdaptiveDomain(profile,cfg);
            if (input.consumers().size() > 1) {
                if (configs.size() != input.consumers().size())
                    throw std::invalid_argument("ConsumerLocal lookup lost an original compute participant");
                std::vector<bool> coordinates(configs.size(), false);
                for (const auto& cfg : configs) {
                    if (cfg.total_shards != static_cast<int>(configs.size()) || cfg.device.type != first.device.type ||
                        cfg.shard_index < 0 || static_cast<std::size_t>(cfg.shard_index) >= coordinates.size() ||
                        coordinates[cfg.shard_index])
                        throw std::invalid_argument("ConsumerLocal lookup requires distinct original homogeneous compute coordinates");
                    coordinates[cfg.shard_index] = true;
                }
                const auto layout = input.gpuAdaptiveLayout(policy, 0, 0, maximum);
                PhysicalMemoryPlan mandatory;
                if(policy.gpu_adaptive.placement.mode==AdaptiveGPUCachePlacementMode::ConsumerLocal)
                    mandatory=AdaptiveImmutableLookupGeometry::consumerLocalMandatoryBOM(layout,ngramNativeSource(profile),policy.gpu_adaptive,
                        input.gpuResources(),host,first.native_ordering_events);
                else{
                    const auto geometry=AdaptiveImmutableLookupGeometry::fromLayoutFloor(layout,ngramNativeSource(profile),policy.gpu_adaptive);
                    PhysicalMemoryPlanBuilder complete(geometry.mandatoryBOMWithOrderingProjection(input.gpuResources(),host,first.native_ordering_events));
                    const auto remote=qwen4exp::PooledImmutableRetainedParticipantBudget::completeBOM(geometry,
                        first.native_context_preparation->originalResource(DeviceId::cpu()),input.gpuResources(),
                        input.graphObjects(),first.native_ordering_events);
                    for(const auto& line:remote.resources())complete.add(line);
                    mandatory=complete.build();
                }
                for (const auto consumer : input.consumers())
                    shared.gpu_adaptive_grouped.emplace(std::pair{consumer.world_rank, consumer.device.toString()}, mandatory);
                continue;
            }
            if(input.consumers().size()!=1 || !input.consumers().front().device.is_gpu())
                throw std::invalid_argument("Mixed source has no actual GPU PLE consumer");
            const auto requester=input.consumers().front();
            shared.gpu_adaptive.emplace(std::pair{requester.world_rank,requester.device.toString()},
                AdaptiveImmutableLookupGeometry::fromLayoutFloor(input.gpuAdaptiveLayout(policy,0,0,maximum),
                    ngramNativeSource(profile),policy.gpu_adaptive));
            continue;
        }
        shared.host_adaptive.emplace(key,CpuAdaptiveImmutableRowCacheGeometry::fromLayout(
            input.hostAdaptiveLayout(policy,0,maximum),{host.world_rank,host.device},maximum,policy.host_adaptive.policy));
    }
    std::vector<MemoryPlan> result;
    result.reserve(device_groups.size());
    for (const auto &group : device_groups)
        result.push_back(planOwnerGroup(profile, group, shared));
    return result;
}

ResidentGraphMemoryPlan MemoryPlanner::planLargestFittingResidentGraphRows(
    const ModelMemoryProfile& profile,
    const std::vector<DevicePlanConfig>& device_configs,
    const std::vector<int>& candidate_rows)
{
    ResidentGraphMemoryPlan selection;

    const auto usesResidentGraphRows = [](const DevicePlanConfig& config)
    {
        return config.device.is_gpu() ||
               config.execution_role ==
                   DeviceExecutionMemoryRole::RoutedExpertParticipant ||
               (config.device.is_cpu() && config.moe_expert_storage_policy.enabled());
    };
    const bool has_bucketed_participant = std::any_of(
        device_configs.begin(),
        device_configs.end(),
        usesResidentGraphRows);
    if (!has_bucketed_participant)
    {
        selection.memory_plan = plan(profile, device_configs);
        selection.device_inputs = device_configs;
        selection.resident_graph_rows =
            device_configs.empty()
                ? 0
                : std::max(
                      1,
                      device_configs.front().activation_seq_len > 0
                          ? device_configs.front().activation_seq_len
                          : device_configs.front().max_seq_len);
        return selection;
    }

    int common_max_rows = std::numeric_limits<int>::max();
    for (const auto& config : device_configs)
    {
        if (!usesResidentGraphRows(config))
            continue;
        const int max_rows =
            config.max_seq_len > 0 ? config.max_seq_len : profile.max_seq_len;
        if (max_rows > 0)
            common_max_rows = std::min(common_max_rows, max_rows);
    }

    const std::vector<int> candidates =
        residentPrefillGraphRowCandidates(candidate_rows, common_max_rows);

    if (candidates.empty())
    {
        selection.memory_plan = plan(profile, device_configs);
        selection.device_inputs = device_configs;
        return selection;
    }

    /*
     * Descending evaluation makes the first successful plan the most
     * economical throughput choice that respects the measured memory
     * contract. Keep the smallest failed plan for a useful hard-failure
     * diagnostic when even the minimum captured graph cannot be resident.
     */
    const bool has_gpu_serving = std::any_of(device_configs.begin(), device_configs.end(),
        [&](const DevicePlanConfig &c) { return usesResidentGraphRows(c) && c.gpu_serving_request.has_value(); });
    std::exception_ptr last_capacity_error;
    int last_evaluated_rows = 0;
    for (const int candidate : candidates)
    {
        /*
         * A configured prefill bucket is only one member of the retained graph
         * family. MTP verification may own a wider flattened row shape even
         * when the authenticated prompt deliberately uses a tiny exact bucket.
         * Publish and price one common capacity that covers both shapes on
         * every participant; otherwise preflight can approve (for example)
         * nine hidden rows and setup later tries to materialize the retained
         * depth-fifteen sixteen-row publication family into that arena.
         */
        int retained_graph_rows = candidate;
        for (const auto& config : device_configs)
        {
            if (usesResidentGraphRows(config) && config.mtp_enabled)
            {
                retained_graph_rows = std::max(
                    retained_graph_rows,
                    std::max(1, config.mtp_target_query_rows));
            }
            if (usesResidentGraphRows(config) && config.gpu_serving_request)
            {
                const auto &geom = config.gpu_serving_request->geometry;
                const int serving_min_rows = std::max(
                    geom.page_tokens,
                    static_cast<int>(servingCountedPieces(profile, config)));
                // GPU serving bodies only capture power-of-two prompt chunks <= chunk_tokens,
                // and serving workspace preflight declares capacity at chunk_tokens while
                // ForwardExecutionEngine sizes against activation_seq_len. Keep both equal at
                // a power-of-two chunk size so non-power-of-two buckets (e.g. 448) never cause
                // activation/workspace divergence or waste VRAM on unlaunchable rows.
                const int capped = std::min(retained_graph_rows, geom.chunk_tokens);
                const int pow2_chunk = static_cast<int>(std::bit_floor(static_cast<unsigned>(std::max(1, capped))));
                retained_graph_rows = std::max(pow2_chunk, serving_min_rows);
            }
        }
        if (has_gpu_serving)
        {
            const bool aligned = std::all_of(device_configs.begin(), device_configs.end(),
                [&](const DevicePlanConfig &config) {
                    if (!usesResidentGraphRows(config) || !config.gpu_serving_request) return true;
                    const int page_tokens = config.gpu_serving_request->geometry.page_tokens;
                    return retained_graph_rows > 0 &&
                        (retained_graph_rows & (retained_graph_rows - 1)) == 0 &&
                        retained_graph_rows % page_tokens == 0;
                });
            if (!aligned)
                continue;
        }
        if (retained_graph_rows == last_evaluated_rows)
            continue;
        last_evaluated_rows = retained_graph_rows;

        std::vector<DevicePlanConfig> evaluated = device_configs;
        for (auto& config : evaluated)
        {
            if (usesResidentGraphRows(config))
            {
                config.activation_seq_len = retained_graph_rows;
                if (config.gpu_serving_request)
                    config.gpu_serving_request->geometry.chunk_tokens = retained_graph_rows;
            }
        }

        try
        {
            MemoryPlan candidate_plan = plan(profile, evaluated);
            selection.resident_graph_rows = retained_graph_rows;
            selection.memory_plan = std::move(candidate_plan);
            selection.device_inputs = std::move(evaluated);
            if (selection.memory_plan.fits())
                return selection;
        }
        catch (const PhysicalMemoryCapacityExhausted &)
        {
            last_capacity_error = std::current_exception();
        }
    }

    if (selection.resident_graph_rows == 0 && last_capacity_error)
        std::rethrow_exception(last_capacity_error);
    if (selection.resident_graph_rows == 0)
        throw std::invalid_argument(
            "No prefill graph bucket satisfies the GPU serving page/chunk alignment requirement");

    return selection;
}

std::string MemoryPlan::renderTable() const
{
    fort::utf8_table table;
    table.set_border_style(FT_DOUBLE2_STYLE);

    // Header
    table << fort::header
          << "Device" << "Context" << "Act.Seq" << "Weights" << "Retained"
          << "KV Cache" << "State" << "Prefix Stage" << "Prefix Hot"
          << "Graphs" << "Snapshots" << "Collect." << "Activ." << "Wkspace" << "Ret.Wksp"
          << "Total" << "New" << "Avail." << "OK"
          << fort::endr;

    // Column alignments
    table.column(0).set_cell_text_align(fort::text_align::left);
    for (int c = 1; c <= 17; ++c)
    {
        table.column(c).set_cell_text_align(fort::text_align::right);
    }
    table.column(18).set_cell_text_align(fort::text_align::center);

    // Data rows
    for (const auto& d : devices)
    {
        table << d.device().to_string()
              << d.max_seq_len()
              << d.activation_seq_len()
              << formatMB(d.weight_bytes())
              << formatMB(d.retained_weight_bytes())
              << formatMB(d.kv_cache_bytes())
              << formatMB(d.persistent_state_bytes())
              << formatMB(d.prefix_cache_staging_bytes())
              << formatMB(d.prefix_cache_device_hot_bytes())
              << formatMB(d.captured_graph_bytes())
              << formatMB(d.graph_snapshot_bytes())
              << formatMB(d.collective_bytes())
              << formatMB(d.activation_bytes())
              << formatMB(d.workspace_bytes())
              << formatMB(d.retained_workspace_bytes())
              << formatMB(d.total_bytes())
              << formatMB(d.incremental_bytes())
              << formatMB(d.device_free_bytes())
              << (d.fits() ? "\xe2\x9c\x93" : "\xe2\x9c\x97")  // ✓ / ✗
              << fort::endr;
    }

    std::string output = table.to_string();

    // Append diagnostics
    if (!diagnostics.empty())
    {
        output += "\n";
        for (const auto& diag : diagnostics)
        {
            output += "  " + diag + "\n";
        }
    }

    return output;
}

ImmutableRowTablePlacementInput MemoryPlanner::immutableRowTablePlacementInput(
    const ModelMemoryProfile &profile, std::span<const std::vector<DevicePlanConfig>> groups,
    PhysicalMemoryResource host, ImmutableRowTableHostPlacement host_placement)
{
    auto input=immutableRowTablePlacementInputIfConsumed(profile,groups,host,host_placement);
    if(!input) throw std::invalid_argument("This rank has no actual native row-table consumer");
    return *input;
}
std::optional<ImmutableRowTablePlacementInput> MemoryPlanner::immutableRowTablePlacementInputIfConsumed(
    const ModelMemoryProfile &profile,std::span<const std::vector<DevicePlanConfig>> groups,
    PhysicalMemoryResource host, ImmutableRowTableHostPlacement host_placement)
{
    std::vector<PhysicalMemoryResource> consumers;
    PhysicalMemoryPlanBuilder observations;
    for (const auto &group : groups)
        for (const auto &cfg : group)
            if (ownsNgramLookup(profile, cfg))
            {
                const PhysicalMemoryResource r=cfg.deviceResource();
                observations.add(r, PhysicalMemoryOwner::ImmutableTableStorage, 0u);
                if (std::none_of(consumers.begin(), consumers.end(), [&](const auto &present) {
                    return present.world_rank == r.world_rank && present.device == r.device; })) consumers.push_back(r);
            }
    (void)observations.build();
    if(consumers.empty()) return std::nullopt;
    auto input=ImmutableRowTablePlacementInput::forConsumers(ngramExtent(profile),host,consumers,host_placement);
    std::shared_ptr<const ImmutableFixedHeadPipelineProjection> fixed_pipeline;
    std::vector<PhysicalMemoryResource> fixed_resources;
    for (const auto& group : groups)
        for (const auto& cfg : group)
            if (cfg.ngram_fixed_head_pipeline) {
                if (fixed_pipeline && fixed_pipeline != cfg.ngram_fixed_head_pipeline)
                    throw std::invalid_argument("Fixed PLE execution mixed original pipeline declarations");
                fixed_pipeline = cfg.ngram_fixed_head_pipeline;
                fixed_resources.push_back(cfg.deviceResource());
            }
    if (fixed_pipeline)
        input = input.withFixedHeadPipeline(std::move(fixed_pipeline), fixed_resources);
    std::optional<ImmutableRowTablePolicy> policy;
    std::vector<PhysicalMemoryResource> originals;
    std::optional<PeerAccessCoverage> peerAccess;
    bool hasPeerObservation = false;
    std::vector<ImmutableRowTableReaderPeerAccess> readerPeerAccess;
    for(const auto &group:groups)for(const auto &cfg:group)if(ownsNgramLookup(profile,cfg) && cfg.ngram_execution_policy && cfg.ngram_execution_policy->isGPUAdaptive())
    {
        if(policy && *policy!=*cfg.ngram_execution_policy)throw std::invalid_argument("Declared source owners require one unchanged consumer policy");
        policy=*cfg.ngram_execution_policy;
        if (hasPeerObservation && peerAccess != cfg.ngram_gpu_peer_access)
            throw std::invalid_argument("Pooled consumers changed the original peer observation");
        peerAccess = cfg.ngram_gpu_peer_access;
        if (hasPeerObservation && readerPeerAccess != cfg.ngram_reader_peer_access)
            throw std::invalid_argument("Pooled consumers changed their original reader-edge observations");
        readerPeerAccess = cfg.ngram_reader_peer_access;
        hasPeerObservation = true;
        const auto devices=ngramGPUResources(cfg);
        for (const auto& device : devices) {
            const auto prior = std::find_if(originals.begin(), originals.end(), [&](const auto& value) {
                return value.world_rank == device.world_rank && value.device == device.device;
            });
            if (prior == originals.end()) originals.push_back(device);
            else { PhysicalMemoryPlanBuilder same; same.add(*prior, PhysicalMemoryOwner::ImmutableTableStorage, 0);
                same.add(device, PhysicalMemoryOwner::ImmutableTableStorage, 0); (void)same.build(); }
        }
    }
    if(policy)input=input.withGPUCacheResources(*policy,originals);
    if (peerAccess) input = input.withGPUCachePeerAccess(*peerAccess);
    if (!readerPeerAccess.empty()) input = input.withReaderPeerAccess(readerPeerAccess);
    bool cpu_ssd_streaming = false;
    for (const auto &group : groups)
    {
        for (const auto &cfg : group)
        {
            if (cfg.device.is_cpu() && cfg.moe_expert_storage_policy.enabled() && profile.expert_count > 0)
            {
                cpu_ssd_streaming = true;
                break;
            }
        }
        if (cpu_ssd_streaming)
            break;
    }
    return input
        .withCpuRoutedExpertsStreamingFromSsd(cpu_ssd_streaming)
        .withGraphObjects(ownerGraphObjects(groups, input.gpuResources()));
}
std::vector<ImmutableRowTableUploadBinding> MemoryPlanner::immutableRowTableUploadBindings(
    const ModelMemoryProfile &profile,std::span<const std::vector<DevicePlanConfig>> groups)
{
    std::vector<ImmutableRowTableUploadBinding> result;
    for(const auto &group:groups)for(const auto &cfg:group)
    {
        if((!ownsNgramLookup(profile,cfg) && !fixedPLEPipeline(cfg))||!cfg.device.is_gpu()||!cfg.ordinary_weight_load_geometry)continue;
        const PhysicalMemoryAllocatorIdentity identity{cfg.world_rank,cfg.device};
        const auto found=std::find_if(result.begin(),result.end(),[&](const auto &binding){return binding.consumer==identity;});
        if(found==result.end())result.push_back({identity,*cfg.ordinary_weight_load_geometry});
        else
        {
            const auto &a=found->ordinary,&b=*cfg.ordinary_weight_load_geometry;
            if(!sameUploadGeometry(a,b))
                throw std::invalid_argument("One PLE consumer has conflicting original loader geometry");
        }
    }
    return result;
}
ImmutableRowTableModeContributions MemoryPlanner::immutableRowTableModeContributions(
    const ModelMemoryProfile &profile, const ImmutableRowTablePolicy &requested,
    std::span<const std::vector<DevicePlanConfig>> groups,
    std::span<const ImmutableRowTableUploadBinding> ordinary_upload)
{
    const auto extent=ngramExtent(profile);
    const auto hosted = [&](ImmutableRowStorage storage) {
        PhysicalMemoryPlanBuilder contribution;
        for (const auto &group : groups)
            for (const auto &cfg : group)
            {
                if (!ownsNgramLookup(profile, cfg)) continue;
                if (cfg.ngram_table_placement)
                    throw std::invalid_argument("Ngram candidates require unresolved inputs after higher-priority geometry is frozen");
                const auto ordering=hostedLookupRuntimeBOM(cfg,immutableRowLookupExecution(storage));
                for(const auto& bom:ordering.resources())
                    contribution.add(bom);
                const auto costs = ngramModeMemory(profile, cfg, immutableRowLookupExecution(storage));
                const PhysicalMemoryResource resource=cfg.deviceResource();
                contribution.add(resource, PhysicalMemoryOwner::ActivationArena, costs.arena)
                    .add(resource, PhysicalMemoryOwner::NativeGraphExecutable, costs.terminal);
                if (costs.mapped)
                {
                    if (!cfg.associated_host_memory || !cfg.associated_host_memory->valid() ||
                        !cfg.associated_host_memory->device.is_cpu() || cfg.associated_host_memory->world_rank != cfg.world_rank)
                        throw std::invalid_argument("Hosted ngram candidate requires exact rank-local CPU/NUMA authority");
                    contribution.add(*cfg.associated_host_memory, PhysicalMemoryOwner::ImmutableLookupStaging, costs.mapped);
                }
            }
        return contribution.build();
    };
    bool eligible=true;
    std::set<std::pair<int,std::string>> bindings;
    for(const auto &binding:ordinary_upload)
    {
        if(!binding.consumer.valid() || binding.consumer.world_rank<0 || !binding.consumer.device.is_gpu() ||
            !bindings.emplace(binding.consumer.world_rank,binding.consumer.device.toString()).second)
            throw std::invalid_argument("Resident ngram upload has invalid or duplicate consumer binding");
        bool actual=false;
        for(const auto &group:groups)
            for(const auto &cfg:group)
                actual=actual || ((ownsNgramLookup(profile,cfg) || fixedPLEPipeline(cfg)) &&
                    binding.consumer==PhysicalMemoryAllocatorIdentity{cfg.world_rank,cfg.device});
        if(!actual) throw std::invalid_argument("Resident ngram upload binding names a non-PLE participant");
    }
    for(const auto &group:groups)
        for(const auto &cfg:group)
            if((ownsNgramLookup(profile,cfg) || fixedPLEPipeline(cfg)) && cfg.device.is_gpu())
            {
                const auto found=std::find_if(ordinary_upload.begin(),ordinary_upload.end(),[&](const auto &binding) {
                    return binding.consumer==PhysicalMemoryAllocatorIdentity{cfg.world_rank,cfg.device}; });
                if(found==ordinary_upload.end()) { eligible=false; continue; }
                const auto &ordinary=found->ordinary;
                if(!cfg.ordinary_weight_load_geometry||!sameUploadGeometry(ordinary,*cfg.ordinary_weight_load_geometry))
                    throw std::invalid_argument("Resident ngram binding has no matching original loader geometry owner");
                if(cfg.weight_load_staging.host_bytes!=ordinary.host_staging_bytes ||
                    cfg.weight_load_staging.device_bytes!=ordinary.staging_bytes)
                    throw std::invalid_argument("Resident ngram candidate does not match its original ordinary-loader staging geometry");
                eligible=residentImmutableRowUploadFits(extent.rowBytes(),ordinary) && eligible;
            }
    // An explicit resident request cannot execute either hosted arm. Pricing an
    // unreachable arm would require an undeclared CPU service and reject a valid
    // all-VRAM configuration before the final tier selector even sees it.
    const bool hostedModes = requested.storage != ImmutableRowStoragePreference::VRAM;
    return {eligible ? std::optional{residentImmutableRowUploadIncrementalBOM()} : std::nullopt,
        hostedModes ? hosted(ImmutableRowStorage::RAM) : PhysicalMemoryPlan{},
        hostedModes ? hosted(ImmutableRowStorage::MemoryMapped) : PhysicalMemoryPlan{}};
}

std::optional<ImmutableRowTableAdmissionRequest> MemoryPlanner::immutableRowTableAdmissionRequest(
    const ModelMemoryProfile &profile, const ImmutableRowTablePolicy &requested,
    std::span<const std::vector<DevicePlanConfig>> groups,
    std::span<const ImmutableRowTableUploadBinding> ordinary_upload,
    ImmutableRowTableHostPlacement host_placement)
{
    std::optional<PhysicalMemoryResource> host;
    PhysicalMemoryPlanBuilder observations;
    for (const auto &group : groups)
        for (const auto &cfg : group)
        {
            if (!ownsNgramLookup(profile, cfg)) continue;
            // Reject changed participant policy before pricing any optional
            // mode: an invalid hosted arm must not request an undeclared worker.
            if (!cfg.ngram_execution_policy || *cfg.ngram_execution_policy != requested || cfg.ngram_table_placement)
                throw std::invalid_argument("Final ngram request requires the unchanged pre-quota execution policy on every actual consumer");
            const auto resource = cfg.device.is_cpu()
                ? std::optional{cfg.deviceResource()}
                : cfg.associated_host_memory;
            if (!resource || !resource->valid() || !resource->device.is_cpu() ||
                resource->world_rank != cfg.world_rank)
                throw std::invalid_argument("Ngram consumer has no exact frozen host allocator");
            const PhysicalMemoryAllocatorIdentity identity{resource->world_rank, resource->device};
            if (host && PhysicalMemoryAllocatorIdentity{host->world_rank, host->device} != identity)
                throw std::invalid_argument("Ngram consumers disagree on their frozen host allocator");
            host = resource;
            // The canonical BOM builder checks repeated capacity observations;
            // there is no second budget or inferred NUMA-to-device conversion.
            observations.add(*resource, PhysicalMemoryOwner::ImmutableTableStorage, 0u);
        }
    if (!host) return std::nullopt;
    (void)observations.build();
    auto input=immutableRowTablePlacementInput(profile,groups,*host,host_placement);
    auto contributions=requested.isGPUAdaptive()?ImmutableRowTableModeContributions{}:
        immutableRowTableModeContributions(profile,requested,groups,ordinary_upload);
    PhysicalMemoryPlanBuilder execution,required;
    std::vector<ImmutableRowTableExecutionConsumer> consumers;
    std::set<std::tuple<int, std::string>> executionWorkers;
    for(const auto &group:groups)for(const auto &cfg:group)
    {
        if(!ownsNgramLookup(profile,cfg))continue;
        const auto envelope=ngramExecutionEnvelope(profile,cfg);
        appendNgramExecution(execution, envelope, cfg, executionWorkers);
        consumers.push_back({cfg.deviceResource(),
            ngramActivationRows(profile,cfg),cfg.batch_size,cfg.max_seq_len>0?cfg.max_seq_len:profile.max_seq_len,
            cfg.tensor_parallel_assignment?cfg.tensor_parallel_assignment->head_count:
                std::max(1,profile.n_heads/std::max(1,cfg.total_shards)),
            cfg.first_layer,cfg.last_layer>=0?cfg.last_layer:profile.n_layers-1,cfg.total_shards,cfg.mtp_target_query_rows,
            cfg.mtp_enabled?cfg.mtp_target_query_rows:0,cfg.generation_request_capacity,
            continuationActivationGeometry(profile,cfg,std::nullopt),
            (requested.isFixedHeadSharded() || (requested.isGPUAdaptive() && cfg.total_shards > 1))?cfg.shard_index:-1,
            (requested.isFixedHeadSharded() || (requested.isGPUAdaptive() && cfg.total_shards > 1))?cfg.ngram_tp_topology:ImmutableRowTableTPTopology::None,
            cfg.device.is_gpu() && requested.storage!=ImmutableRowStoragePreference::VRAM
                ? cfg.retained_host_services->program({cfg.world_rank,ngramIOConsumer(cfg),RetainedHostServiceRole::ImmutableLookupIO}).resourceIdentity():std::string{},
            cfg.device.is_gpu() && requested.storage!=ImmutableRowStoragePreference::VRAM
                ? cfg.retained_host_services->program({cfg.world_rank,ngramIOConsumer(cfg),RetainedHostServiceRole::ImmutableLookupIO}).identity():std::string{},
            cfg.device.is_gpu() && requested.storage!=ImmutableRowStoragePreference::VRAM
                ? std::optional{cfg.retained_host_services->program({cfg.world_rank,ngramIOConsumer(cfg),RetainedHostServiceRole::ImmutableLookupIO}).resourceDeclaration()}:std::nullopt,
            cfg.tensor_parallel_assignment ? cfg.tensor_parallel_assignment->head_start : 0,
            cfg.tensor_parallel_assignment ? cfg.tensor_parallel_assignment->kv_head_start : 0,
            cfg.tensor_parallel_assignment ? cfg.tensor_parallel_assignment->kv_head_count : 0});
    }
    if(requested.isHostAdaptive() || requested.isGPUAdaptive())
    {
        std::size_t maximum=0;
        for(const auto &c:consumers)
            maximum=std::max(maximum,immutableRowTableMaximumLiveIds(c.rows,c.batch,ngramRowsPerToken(profile),
                c.mtp_rows,c.retained_mtp_rows));
        for(const auto &group:groups)for(const auto &cfg:group)
            if(ownsNgramLookup(profile,cfg) && cfg.ngram_host_placement!=host_placement)
                throw std::invalid_argument("Final adaptive locality differs from its pre-quota consumer contract");
        PhysicalMemoryPlan mandatory;
        if(requested.isGPUAdaptive())
        {
            const auto layout = input.gpuAdaptiveLayout(requested,0,0,maximum);
            const DevicePlanConfig* originalConsumer=nullptr;
            for(const auto& group:groups)for(const auto& cfg:group)
                if(ownsNgramLookup(profile,cfg)) {
                    if(requested.gpu_adaptive.placement.mode==AdaptiveGPUCachePlacementMode::ConsumerLocal ||
                       cfg.device==requested.gpu_adaptive.placement.coordinator->device())originalConsumer=&cfg;
                }
            if(!originalConsumer)throw std::invalid_argument("Adaptive ordering projection lost its actual PLE consumer");
            if (layout.adaptiveGPUDomain() == ImmutableRowTableAdaptiveGPUDomain::ConsumerLocal) {
                mandatory = AdaptiveImmutableLookupGeometry::consumerLocalMandatoryBOM(layout, ngramNativeSource(profile),
                    requested.gpu_adaptive, input.gpuResources(), *host, originalConsumer->native_ordering_events);
            } else {
            const auto geometry=AdaptiveImmutableLookupGeometry::fromLayoutFloor(layout,ngramNativeSource(profile),requested.gpu_adaptive);
            mandatory=geometry.mandatoryBOMWithOrderingProjection(input.gpuResources(),*host,originalConsumer->native_ordering_events);
            PhysicalMemoryPlanBuilder completeMandatory(mandatory);
            const auto remote=qwen4exp::PooledImmutableRetainedParticipantBudget::completeBOM(geometry,
                originalConsumer->native_context_preparation?originalConsumer->native_context_preparation->originalResource(DeviceId::cpu()):*host,
                input.gpuResources(),input.graphObjects(),originalConsumer->native_ordering_events);
            for(const auto& line:remote.resources())completeMandatory.add(line);
            mandatory=completeMandatory.build();
            }
        }
        else
            mandatory=CpuAdaptiveImmutableRowCacheGeometry::fromLayout(input.hostAdaptiveLayout(requested,0,maximum),
                {host->world_rank,host->device},maximum,requested.host_adaptive.policy).mandatoryBOM(*host);
        for(const auto &bom:mandatory.resources())execution.add(bom);
    }
    // Reuse the same complete fixed owner construction. Comparing this required
    // footprint prevents common arena bytes from disguising an omitted provision.
    std::vector<std::vector<DevicePlanConfig>> consumer_groups;
    for(const auto &group:groups)
    {
        std::vector<DevicePlanConfig> actual;
        for(const auto &cfg:group)
            if(ownsNgramLookup(profile,cfg) || (input.fixedHeadPipeline() && cfg.ngram_fixed_head_pipeline))
                actual.push_back(cfg);
        if(!actual.empty())consumer_groups.push_back(std::move(actual));
    }
    const auto fixed=planGroups(profile,consumer_groups);
    for(const auto &group:fixed)for(const auto &bom:group.physicalPlan().resources())required.add(bom);
    auto provision=std::shared_ptr<const ImmutableRowTableExecutionProvision>(new ImmutableRowTableExecutionProvision(
        requested,*immutableRowTableDescription(profile),profile.flash_next,host_placement,std::move(consumers),execution.build(),required.build()));
    if(requested.isFixedHeadSharded())provision->require(requested,input,provision->requiredBase());
    // Execution is already in the frozen base; only the original bulk table
    // and genuinely incremental resident upload remain lowest priority.
    contributions.ram={};contributions.mmap={};
    auto ordering=NativeOrderingEventBudgetProjection::installed();
    for(const auto& group:groups)for(const auto& cfg:group)
        if(ownsNgramLookup(profile,cfg)){ordering=cfg.native_ordering_events;break;}
        std::shared_ptr<const RetainedHostServiceDeclarations> services;
    for(const auto& group:groups)for(const auto& cfg:group)if(ownsNgramLookup(profile,cfg)){
        if(services&&services!=cfg.retained_host_services)throw std::logic_error("Ngram source mixed original CPU service declarations");
        services=cfg.retained_host_services;
    }
    return ImmutableRowTableAdmissionRequest{requested,std::move(input),std::move(contributions),std::move(provision),std::move(ordering),std::move(services)};
}

std::shared_ptr<const ImmutableRowTableExecutionProvision> MemoryPlanner::restoreImmutableRowTableExecutionProvision(
    const ModelMemoryProfile &profile,const ImmutableRowTablePolicy &requested,
    const ImmutableRowTablePlacementInput &input,std::vector<ImmutableRowTableExecutionConsumer> consumers,
    PhysicalMemoryPlan execution,PhysicalMemoryPlan required_base)
{
    return restoreImmutableRowTableExecutionProvisionWithOrderingProjection(profile,requested,input,
        std::move(consumers),std::move(execution),std::move(required_base),NativeOrderingEventBudgetProjection::installed());
}
std::shared_ptr<const ImmutableRowTableExecutionProvision> MemoryPlanner::restoreImmutableRowTableExecutionProvisionWithOrderingProjection(
    const ModelMemoryProfile &profile,const ImmutableRowTablePolicy &requested,
    const ImmutableRowTablePlacementInput &input,std::vector<ImmutableRowTableExecutionConsumer> consumers,
    PhysicalMemoryPlan execution,PhysicalMemoryPlan required_base,const NativeOrderingEventBudgetProjection& ordering,
    const std::shared_ptr<const RetainedHostServiceDeclarations>& originalServices)
{
    if(!immutableRowTableDescription(profile) || ngramExtent(profile)!=input.extent() || consumers.empty())
        throw std::invalid_argument("Remote ngram provision requires the receiver's exact original source metadata");
    PhysicalMemoryPlanBuilder independently_derived;
    std::set<std::tuple<int, std::string>> executionWorkers;
    for(const auto &identity:consumers)
    {
        if(identity.rows<=0 || identity.batch<=0 || identity.context<identity.rows || identity.local_heads<=0 ||
            identity.local_heads>profile.n_heads || identity.shards<=0 || identity.first_layer<0 ||
            identity.last_layer<identity.first_layer || identity.last_layer>=profile.n_layers ||
            identity.mtp_rows<0 || identity.retained_mtp_rows<0 || identity.request_capacity<=0 ||
            (identity.retained_mtp_rows!=0 && identity.retained_mtp_rows!=identity.mtp_rows) ||
            std::none_of(input.consumers().begin(),input.consumers().end(),[&](const auto &c) {
                return c.sameAllocator(identity.resource); }))
            throw std::invalid_argument("Remote ngram provision has invalid or foreign graph geometry");
        const auto &a=identity.activation;
        if (identity.query_head_start < 0 || identity.query_head_start > profile.n_heads - identity.local_heads ||
            identity.kv_head_start < 0 || identity.assigned_kv_heads < 0 ||
            identity.kv_head_start > profile.n_kv_heads - (identity.assigned_kv_heads ? identity.assigned_kv_heads : a.local_n_kv_heads) ||
            (requested.isGPUAdaptive() && identity.shards > 1 && !identity.assigned_kv_heads))
            throw std::invalid_argument("Remote ngram provision changed original head coordinates");
        qwen4exp::validateQwenSparseAttentionArithmetic(a.attention_arithmetic,
                                                        identity.resource.device.type);
        if (a.attention_arithmetic ==
                qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33 ||
            (a.attention_phase_schedule ==
                 qwen4exp::QwenSparseAttentionPhaseSchedule::Prefill8Decode33 &&
             a.attention_arithmetic !=
                 qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals))
            throw std::invalid_argument("Remote QSA setup policy is unresolved or conflicting");
        if(a.attention_phase_schedule!=qwen4exp::QwenSparseAttentionPhaseSchedule::Uniform &&
           a.attention_phase_schedule!=qwen4exp::QwenSparseAttentionPhaseSchedule::Prefill8Decode33)
            throw std::invalid_argument("Remote ngram attention phase schedule is invalid");
        if(a.ngram_lookup || a.ngram_fixed_head_participants!=0 || a.batch_size!=identity.batch || a.resident_graph_rows!=identity.rows ||
            a.context_tokens!=identity.context || a.first_layer!=identity.first_layer || a.last_layer!=identity.last_layer ||
            a.total_shards!=identity.shards || a.mtp_target_query_rows!=identity.mtp_rows ||
            a.retained_mtp_candidate_rows!=identity.retained_mtp_rows || a.generation_request_capacity!=identity.request_capacity ||
            a.local_d_ff<=0 || a.local_n_heads<=0 || a.local_n_heads>profile.n_heads ||
            a.local_n_kv_heads<=0 || a.local_n_kv_heads>profile.n_kv_heads || a.local_vocab<0 || a.local_vocab>profile.vocab_size ||
            (a.routed_compute_policy!=RoutedExpertComputePolicy::Replicated &&
             a.routed_compute_policy!=RoutedExpertComputePolicy::Apportioned &&
             a.routed_compute_policy!=RoutedExpertComputePolicy::TensorSharded &&
             a.routed_compute_policy!=RoutedExpertComputePolicy::GateUpOwnedDownColumns) ||
            (a.mtp_terminal_logits_layout!=MTPTerminalLogitsLayout::FullVocabularyPerParticipant &&
             a.mtp_terminal_logits_layout!=MTPTerminalLogitsLayout::VocabularyShardPerParticipant) ||
            (a.mtp_shifted_kv_head_layout!=MTPShiftedKVHeadLayout::PrimaryTensorParallelShard &&
             a.mtp_shifted_kv_head_layout!=MTPShiftedKVHeadLayout::FullModelPerParticipant))
            throw std::invalid_argument("Remote ngram provision has inconsistent common activation geometry");
        // A canonical unsharded descriptor cannot invent a smaller vocabulary
        // or projection. Unequal TP slices remain explicit sender-owned shape
        // metadata; the startup rank is their existing compilation authority.
        if((identity.shards==1 && (a.local_d_ff!=profile.d_ff || a.local_n_heads!=profile.n_heads ||
                a.local_n_kv_heads!=profile.n_kv_heads || a.local_vocab!=(a.replicated_dense_decode?profile.vocab_size:0))) ||
            (a.replicated_dense_decode && (a.local_d_ff!=profile.d_ff || a.local_n_heads!=profile.n_heads ||
                a.local_vocab!=profile.vocab_size || a.mtp_terminal_logits_layout!=MTPTerminalLogitsLayout::FullVocabularyPerParticipant)) ||
            (!a.replicated_dense_decode && a.local_n_heads!=identity.local_heads) || a.local_d_ff>profile.d_ff)
            throw std::invalid_argument("Remote ngram common descriptor contradicts canonical whole-storage/sharding geometry");
        DevicePlanConfig cfg;cfg.native_ordering_events=ordering;cfg.world_rank=identity.resource.world_rank;cfg.device=identity.resource.device;
        cfg.adoptDeviceResource(identity.resource);
        cfg.ngram_execution_policy=requested;cfg.ngram_gpu_peer_access=input.gpuCachePeerAccess();cfg.ngram_reader_peer_access.assign(input.readerPeerAccess().begin(),input.readerPeerAccess().end());cfg.associated_host_memory=input.host();cfg.total_shards=identity.shards;
        const bool needsService=cfg.device.is_gpu()&&requested.storage!=ImmutableRowStoragePreference::VRAM;
        if(needsService){
            if(!identity.host_service_declaration)throw std::invalid_argument("Ngram wire omitted exact CPU service declaration");
            const RetainedHostServiceInstance role{cfg.world_rank,ngramIOConsumer(cfg),RetainedHostServiceRole::ImmutableLookupIO};
            auto program=originalServices?originalServices->program(role):RetainedHostServiceProgram::fromInstalledWire(role.role,identity.host_service_resource_identity,identity.host_service_live_identity,*identity.host_service_declaration);
            if(program.resourceIdentity()!=identity.host_service_resource_identity||program.identity()!=identity.host_service_live_identity||program.resourceDeclaration()!=*identity.host_service_declaration)
                throw std::logic_error("Ngram wire CPU service identity changed original local declaration");
            RetainedHostServiceDeclarations::Builder declared(cfg.world_rank);declared.add(role,std::move(program));cfg.retained_host_services=std::move(declared).freeze();
        }else if(!identity.host_service_resource_identity.empty()||!identity.host_service_live_identity.empty()||identity.host_service_declaration)
            throw std::logic_error("Native/CPU lookup wire cannot invent an I/O worker");
        cfg.activation_seq_len=identity.rows;cfg.batch_size=identity.batch;cfg.max_seq_len=identity.context;
        cfg.first_layer=identity.first_layer;cfg.last_layer=identity.last_layer;cfg.total_shards=identity.shards;
        if(requested.isFixedHeadSharded() || (requested.isGPUAdaptive() && identity.shards > 1))
        {
            cfg.shard_index=identity.tp_coordinate;cfg.ngram_tp_topology=identity.tp_topology;
            if (cfg.device.is_gpu())
                cfg.local_tp_backend=cfg.device.is_cuda()?CollectiveBackendType::NCCL:CollectiveBackendType::RCCL;
        }
        cfg.tensor_parallel_assignment=DeviceShardingAssignment{.device=cfg.device,
            .head_start=identity.query_head_start,.head_count=identity.local_heads,
            .kv_head_start=identity.kv_head_start,.kv_head_count=identity.assigned_kv_heads ? identity.assigned_kv_heads : a.local_n_kv_heads};
        cfg.mtp_target_query_rows=identity.mtp_rows;cfg.mtp_enabled=identity.retained_mtp_rows!=0;
        cfg.generation_request_capacity=identity.request_capacity;
        if(!ownsNgramLookup(profile,cfg))throw std::invalid_argument("Remote ngram geometry names a non-PLE interval");
        const auto envelope=ngramExecutionEnvelope(profile,cfg);
        appendNgramExecution(independently_derived, envelope, cfg, executionWorkers);
    }
    if(requested.isHostAdaptive() || requested.isGPUAdaptive())
    {
        std::size_t maximum=0;
        for(const auto &c:consumers)
            maximum=std::max(maximum,immutableRowTableMaximumLiveIds(c.rows,c.batch,ngramRowsPerToken(profile),
                c.mtp_rows,c.retained_mtp_rows));
        PhysicalMemoryPlan mandatory;
        if(requested.isGPUAdaptive()){
            const auto layout = input.gpuAdaptiveLayout(requested,0,0,maximum);
            if (layout.adaptiveGPUDomain() == ImmutableRowTableAdaptiveGPUDomain::ConsumerLocal) {
                mandatory = AdaptiveImmutableLookupGeometry::consumerLocalMandatoryBOM(layout, ngramNativeSource(profile),
                    requested.gpu_adaptive, input.gpuResources(), input.host(), ordering);
            } else {
            const auto geometry=AdaptiveImmutableLookupGeometry::fromLayoutFloor(layout,ngramNativeSource(profile),requested.gpu_adaptive);
            PhysicalMemoryPlanBuilder completeMandatory(geometry.mandatoryBOMWithOrderingProjection(input.gpuResources(),input.host(),ordering));
            const auto* nativeHost=execution.find({input.host().world_rank,DeviceId::cpu()});
            const auto remote=qwen4exp::PooledImmutableRetainedParticipantBudget::completeBOM(geometry,
                nativeHost?nativeHost->resource():input.host(),input.gpuResources(),
                input.graphObjects(),ordering);
            for(const auto& line:remote.resources())completeMandatory.add(line);
            mandatory=completeMandatory.build();
            }
        }
        else
            mandatory=CpuAdaptiveImmutableRowCacheGeometry::fromLayout(input.hostAdaptiveLayout(requested,0,maximum),
                {input.host().world_rank,input.host().device},maximum,requested.host_adaptive.policy).mandatoryBOM(input.host());
        for(const auto &bom:mandatory.resources())independently_derived.add(bom);
    }
    const auto derived=independently_derived.build();
    if(derived.requiredFootprintMismatch(execution) || execution.requiredFootprintMismatch(derived))
        throw std::invalid_argument("Remote ngram provision execution bytes disagree with canonical source/geometry");
    PhysicalMemoryPlanBuilder mandatory_floor(derived);
    for(const auto &identity:consumers)
        mandatory_floor.add(identity.resource,PhysicalMemoryOwner::ActivationArena,
            PlanningMemoryQuoteReuse::activation(profile,identity.activation,identity.resource.device));
    if(required_base.requiredFootprintMismatch(mandatory_floor.build()))
        throw std::invalid_argument("Remote ngram provision fixed base omits common activation plus mandatory execution");
    auto result=std::shared_ptr<const ImmutableRowTableExecutionProvision>(new ImmutableRowTableExecutionProvision(
        requested,*immutableRowTableDescription(profile),profile.flash_next,input.hostPlacement(),std::move(consumers),std::move(execution),std::move(required_base)));
    result->require(requested,input,result->requiredBase());return result;
}

std::vector<std::shared_ptr<const CPUSerialExpertStorageAdmission>>
MemoryPlanner::cpuSerialExpertStorageAdmissions(std::span<const DevicePlanConfig> configs)
{
    std::vector<std::shared_ptr<const CPUSerialExpertStorageAdmission>> result;
    for(const auto &config:configs)
        if(config.cpu_serial_expert_storage)
        {
            if(config.cpu_serial_expert_storage->allocator!=PhysicalMemoryAllocatorIdentity{config.world_rank,config.device})
                throw std::invalid_argument("CPU serial declaration differs from its admitted allocator");
            result.push_back(config.cpu_serial_expert_storage);
        }
    return result;
}

} // namespace llaminar2

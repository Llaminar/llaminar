/**
 * @file OrchestrationCandidateAdmission.cpp
 * @brief Canonical compiler/BOM composition for a complete candidate namespace.
 *
 * Every rank is priced on the root's immutable observation without constructing
 * remote runners or entering MPI collectives. Runtime uses the same input and
 * capacity builders after live resource initialization. Only typed capacity
 * exhaustion permits another graph-row candidate; invalid geometry, overflow
 * and unsupported codebooks remain their original errors.
 */
#include "execution/config/ServingCapacity.h"
#include "collective/NativeCollectiveQualifiedLimits.h"
#include "execution/config/ServingPoolMemoryDemand.h"
#include "planning/OrchestrationCandidateAdmission.h"
#include "execution/mtp/MTPWeightManifest.h"
#include "planning/ResolvedRankOrchestration.h"
#include "planning/PlanningAdmissionPreparation.h"
#include "config/OrchestrationStartupPolicy.h"
#include "planning/RankMemoryPlanInputs.h"
#include "planning/GPUServingDeclaration.h"
#include "planning/LMHeadShadowAdmission.h"
#include "planning/PersistentStateMemoryEstimator.h"
#include "planning/MoEOverlayMemoryPlanInputs.h"
#include "planning/MoEOverlayPlanningInputs.h"
#include "execution/config/GPUServingSelection.h"
#include "execution/config/PackedCPUServingSelection.h"
#include "execution/global/NamedDomainGraphBuilder.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "loaders/ModelLoader.h"
#include "memory/NUMAAllocator.h"
#include "models/deepseek4/DeepSeekV4SpeculativeAdmission.h"
#include "models/deepseek4/DeepSeekV4SpeculativePlan.h"
#include "utils/DebugEnv.h"
#include "utils/PrefillGraphBucketDefaults.h"
#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace llaminar2
{
    namespace
    {
        /** @return The bound for the communicators of @p rank: one for each LocalTP stage of a pipeline, or the one of plain LocalTP. */
        std::vector<NativeCollectiveDeviceMemory> candidateCollectiveBounds(const ResolvedRankOrchestration &rank)
        {
            std::vector<std::vector<DeviceId>> communicators;
            const auto add = [&](const std::vector<GlobalDeviceAddress> &members) {
                auto &group = communicators.emplace_back();
                for (const auto &member : members) group.push_back(member.toLocalDeviceId());
            };
            const auto &plan = rank.rankPlan();
            if (!rank.pipelineStages().empty())
            {
                for (const auto &stage : rank.pipelineStages())
                    if (stage.rankPlan().usesLocalTP()) add(stage.rankPlan().local_tp_devices);
            }
            else if (plan.usesLocalPP())
                for (const auto &stage : plan.local_pp_stage_tp_info) add(stage.devices);
            else if (plan.usesLocalTP()) add(plan.local_tp_devices);
            return nativeCollectiveBounds(communicators);
        }

        /** @brief Project final per-rank table inputs from already frozen graph geometry.
         * @param profile Complete original source directory and immutable model metadata.
         * @param ranks Compiled execution ranks carrying the lossless requested policy.
         * @param devices Winning higher-priority participant inputs, never a new row candidate.
         * @return At most one canonical table request per rank with actual PLE consumers.
         */
        std::vector<ImmutableRowTableAdmissionRequest> candidateTableRequests(
            const ModelMemoryProfile &profile,const std::vector<RankExecutionPlan> &ranks,
            const std::vector<DevicePlanConfig> &devices,
            bool probe_local_ram_node_placement = false)
        {
            std::vector<ImmutableRowTableAdmissionRequest> requests;
            for(const auto &rank:ranks)
            {
                std::vector<DevicePlanConfig> local;
                for(const auto &device:devices)if(device.world_rank==rank.rank)local.push_back(device);
                const std::vector<std::vector<DevicePlanConfig>> groups{std::move(local)};
                const auto upload=MemoryPlanner::immutableRowTableUploadBindings(profile,groups);
                auto request=MemoryPlanner::immutableRowTableAdmissionRequest(profile,
                    rank.runtime.ngram_table_policy,groups,upload,ImmutableRowTableHostPlacement::fromObservedNUMANode(rank.numa_node));
                if(request)
                {
                    if(probe_local_ram_node_placement)
                        if(const auto node=request->input.hostPlacement().numaNode())
                            request->input=request->input.withRAMNodePlacementSupported(
                                NUMAAllocator::instance().canBindExternalRangeOnNode(*node));
                    requests.push_back(std::move(*request));
                }
            }
            return requests;
        }

        /** @brief Publish the same sealed placement into its compiled rank and exact consumers.
         * @param placements Final canonical selections from this candidate's sole certificate.
         * @param ranks Mutable setup publication into returned runtime configurations.
         * @param devices Frozen participant geometry; only placement metadata is added.
         * @throws std::logic_error For a placement without its compiled rank or consumer.
         */
        void publishCandidateTables(
            const std::vector<std::shared_ptr<const ResolvedImmutableRowTablePlacement>> &placements,
            std::vector<RankExecutionPlan> &ranks,std::vector<DevicePlanConfig> &devices)
        {
            for(const auto &placement:placements)
            {
                const auto rank=std::find_if(ranks.begin(),ranks.end(),[&](const auto &r) {
                    return placement && r.rank==placement->worldRank();
                });
                if(rank==ranks.end())throw std::logic_error("Final candidate table has no exact compiled rank");
                rank->runtime.ngram_table_placement=placement;
                for(const auto &consumer:placement->consumers())
                {
                    bool found=false;
                    for(auto &device:devices)
                        if(device.world_rank==consumer.world_rank && device.device==consumer.device)
                        {device.ngram_table_placement=placement;found=true;}
                    if(!found)throw std::logic_error("Final candidate table has no exact compiled PLE consumer");
                }
            }
        }
    }

    OrchestrationCandidateMemoryPolicy OrchestrationCandidateMemoryPolicy::fromStartup()
    {
        const auto &env = debugEnv();
        return {.prefill_bucket_rows = env.execution.prefill_graph_bucket_sizes,
            .minimum_prefill_sequence_rows = env.execution.prefill_graph_min_seq,
            .maximum_cached_prefill_buckets = env.execution.prefill_graph_max_cached_buckets,
            .weight_load = configuredGPUWeightLoadMemoryPolicy(),
            .require_native_context_budgets=true,
            .probe_local_ram_node_placement=true};
    }

    AdmittedOrchestrationCandidate::AdmittedOrchestrationCandidate(
        AutomaticOrchestrationCandidate candidate, std::vector<RankExecutionPlan> ranks,
        std::vector<DevicePlanConfig> devices,
        std::shared_ptr<const PhysicalMemoryPlanAdmissionCertificate> admission,
        std::shared_ptr<const MoEOverlayResolvedCapacityPlan> overlay,
        std::shared_ptr<const AdmittedMoEPipelineMemory> pipeline)
        : candidate_(std::move(candidate)), ranks_(std::move(ranks)), devices_(std::move(devices)),
          admission_(std::move(admission)), overlay_(std::move(overlay)), pipeline_(std::move(pipeline))
    {
        if (!admission_ || ranks_.size() != candidate_.membership.discoveryRanks().size())
            throw std::logic_error("Candidate admission did not seal its complete rank/physical plan");
        if (pipeline_ && (overlay_ || pipeline_->physicalAdmission() != admission_))
            throw std::logic_error("Candidate pipeline admission has conflicting expert or physical authorities");
        // All rank references in the compiled configuration are already in
        // this compact namespace. Saving only that configuration would lose
        // which discovery processes must actually construct its runners.
        candidate_.config.execution_rank_selection = candidate_.membership.selection();
        candidate_.config.mpi_procs = candidate_.membership.discoverySize();
    }

    std::optional<AdmittedMoELayerView> AdmittedOrchestrationCandidate::expertLayer(int layer) const
    {
        const auto owns = [layer](const auto &capacity) {
            return std::any_of(capacity.layer_footprints.begin(), capacity.layer_footprints.end(),
                [layer](const auto &entry) { return entry.layer_idx == layer; });
        };
        if (pipeline_)
        {
            for (const auto &stage : pipeline_->stages())
                if (owns(*stage.capacity()))
                    return AdmittedMoELayerView{*stage.topology().config().moe_routed_expert_plan, *stage.capacity()};
        }
        else if (overlay_)
        {
            if (owns(*overlay_)) return AdmittedMoELayerView{*candidate_.config.moe_routed_expert_plan, *overlay_};
        }
        else return std::nullopt;
        throw std::invalid_argument("Candidate has no admitted expert authority for global layer " + std::to_string(layer));
    }

    AdmittedOrchestrationCandidate AdmittedOrchestrationCandidate::admit(
        AutomaticOrchestrationCandidate candidate, const PlanningModelSource &source,
        const OrchestrationCandidateMemoryPolicy &policy, PlanningAdmissionPreparation *preparation)
    {
        // The resolver replaces the recurrent MTP projection by its speculative plan.
        // A saved placement must resolve to that plan again, so it keeps the request.
        const auto authored = std::pair{candidate.config.mtp, candidate.config.mtp_activation_policy};
        std::optional<ResolvedRankOrchestration::SpeculationNote> note;
        auto admitted = admitResolved(std::move(candidate), source, policy, preparation, note);
        if (source.metadata().drafterPair())
            std::tie(admitted.candidate_.config.mtp, admitted.candidate_.config.mtp_activation_policy) = authored;
        admitted.speculation_note_ = std::move(note);
        return admitted;
    }

    AdmittedOrchestrationCandidate AdmittedOrchestrationCandidate::admitResolved(
        AutomaticOrchestrationCandidate candidate, const PlanningModelSource &source,
        const OrchestrationCandidateMemoryPolicy &policy, PlanningAdmissionPreparation *preparation,
        std::optional<ResolvedRankOrchestration::SpeculationNote> &note)
    {
        if (candidate.config.model_path != source.path() || candidate.config.shared_predictor != source.predictorSource())
            throw std::invalid_argument("Candidate model path does not name the retained planning source");
        if (!std::holds_alternative<ApplyOrchestrationRequest>(resolveOrchestrationIntent(candidate.config)))
            throw std::invalid_argument("Candidate admission requires explicit placement, not a second automatic search");
        if (policy.prefill_bucket_rows.empty() ||
            std::any_of(policy.prefill_bucket_rows.begin(), policy.prefill_bucket_rows.end(), [](int rows) { return rows <= 0; }))
            throw std::invalid_argument("Candidate admission requires explicit positive captured-prefill buckets");
        const auto &model = source.metadata();
        const auto &profile = model.memoryProfile();
        const auto &loader = source.loader();
        std::optional<PlanningAdmissionPreparation> local_preparation;
        if (!preparation) { local_preparation.emplace(loader,model,policy.weight_load); preparation=&*local_preparation; }
        preparation->requireOriginal(loader,model,policy.weight_load);
        if (!model.drafterPair())
        {
            resolveMTPStartupPolicy(candidate.config, profile);
            // Direct callers of candidate admission must obey the same learned-
            // predictor contract as automatic startup, before publishing a BOM.
            if (retainsMTPGraphCapacity(candidate.config.mtp))
                preparation->requireMTP();
        }
        resolveModelPlacementStartupPolicy(candidate.config, profile);
        const auto &inventory = candidate.membership.inventory();
        resolveModelCollectiveStartupPolicy(candidate.config, profile, !inventory.hasAnyGPU());
        const auto &weight_load = preparation->weightLoadGeometry();

        ExecutionPlanBuilder builder;
        std::vector<ResolvedRankOrchestration> compiled;
        std::vector<RankExecutionPlan> ranks;
        compiled.reserve(inventory.ranks.size());
        ranks.reserve(inventory.ranks.size());
        for (int rank = 0; rank < inventory.world_size; ++rank)
        {
            compiled.push_back(ResolvedRankOrchestration::resolve(candidate.config, model, inventory, builder, rank));
            ranks.push_back(compiled.back().rankPlan());
        }
        // The shared compiler has already bound the complete topology. Keep its
        // normalized configuration rather than the unbound proposal or a second
        // frontend reconstruction of continuation and expert-only roles.
        candidate.config = compiled.front().config();
        note = compiled.front().speculationNote();
        const auto &config = candidate.config;
        // No communicator exists yet: a candidate gets the bound, so that the automatic choice and the admission agree.
        for (std::size_t rank = 0; rank < ranks.size(); ++rank)
            ranks[rank].runtime.native_collective_memory = candidateCollectiveBounds(compiled[rank]);
        if (!compiled.front().pipelineStages().empty())
        {
            if (std::any_of(compiled.begin(), compiled.end(), [](const auto &rank) {
                    return std::any_of(rank.pipelineStages().begin(), rank.pipelineStages().end(),
                        [](const auto &stage) {
                            const auto &devices = stage.overlayExecution().currentRankPlan().local_devices;
                            return std::any_of(devices.begin(), devices.end(), [](DeviceId device) { return device.is_gpu(); });
                        });
                }) && (!debugEnv().execution.gpu_graphs || !debugEnv().execution.prefill_graph_buckets))
                throw std::logic_error("Automatic GPU pipeline admission requires production captured generation");
            std::vector<MoEPipelinePlanningRankBudget> budgets;
            budgets.reserve(ranks.size());
            for (const auto &rank : ranks)
            {
                const auto native = policy.native_context_budgets.find(candidate.membership.discoveryRanks().at(rank.rank));
                budgets.push_back({
                    .host = projectPlanningHostServiceBudget(policy.retained_host_services, candidate.membership, rank.rank),
                    .native_contexts = native != policy.native_context_budgets.end()
                        ? native->second : std::vector<PlanningNativeContextDeclaration>{},
                    .native_collective_memory = rank.runtime.native_collective_memory});
            }
            auto pipeline = std::make_shared<const AdmittedMoEPipelineMemory>(AdmittedMoEPipelineMemory::admit(
                compiled.front(), model, loader, inventory, {
                    .prefill = {.bucket_rows = policy.prefill_bucket_rows,
                        .minimum_sequence_rows = policy.minimum_prefill_sequence_rows,
                        .maximum_cached_buckets = policy.maximum_cached_prefill_buckets},
                    .gpu_weight_load = {.policy = policy.weight_load, .maximum_source_bytes = weight_load.maximum_source_bytes},
                    .native_ordering_events=policy.native_ordering_events,
                    .require_native_context_budgets=policy.require_native_context_budgets,
                    .native_graph_objects=policy.native_graph_objects.projectedOnto(candidate.membership.discoveryRanks()),
                    .source_preparation=preparation,
                    .candidate_rank_budgets=std::move(budgets)}));
            std::vector<DevicePlanConfig> devices;
            for (const auto &stage : pipeline->stages())
                devices.insert(devices.end(), stage.devicePlans().begin(), stage.devicePlans().end());
            ranks = pipeline->candidateRankPlans();
            auto certificate = pipeline->physicalAdmission();
            return {std::move(candidate), std::move(ranks), std::move(devices),
                std::move(certificate), nullptr, std::move(pipeline)};
        }
        // Match the original standalone LocalTP owner before either dense or
        // overlay capacity solving. Never charge expert-only domains as TP, or
        // interpret an execution rank as its pre-selection discovery rank.
        if (policy.cuda_peer_push)
            for (auto &rank : ranks)
            {
                if (!rank.usesLocalTP() || (rank.local_tp_backend != CollectiveBackendType::NCCL &&
                                            rank.local_tp_backend != CollectiveBackendType::AUTO))
                    continue;
                std::vector<DeviceId> devices;
                for (const auto &member : rank.local_tp_devices) devices.push_back(member.toLocalDeviceId());
                if (!std::all_of(devices.begin(), devices.end(), [](DeviceId d) { return d.is_cuda(); })) continue;
                const int original = candidate.membership.discoveryRanks().at(rank.rank);
                rank.runtime.rank_ordered_resources = policy.cuda_peer_push->at(original).project(
                    inventory.ranks.at(rank.rank), devices);
            }
        const bool overlay = compiled.front().overlayExecution().has_value();
        if (std::any_of(compiled.begin(), compiled.end(), [&](const auto &rank) {
                return rank.overlayExecution().has_value() != overlay;
            })) throw std::logic_error("Candidate ranks disagree on their expert authority");

        if (!overlay)
        {
            std::vector<std::vector<DevicePlanConfig>> per_rank_local;
            per_rank_local.reserve(ranks.size());
            for (auto &rank : ranks)
            {
                auto local = buildRankMemoryPlanInputs({
                    .model = profile, .plan = rank, .inventory = inventory.ranks.at(rank.rank),
                    .weight_load_geometry = weight_load,
                    .native_weight_source_policy = policy.weight_load,
                    .weight_precision = WeightPrecision::NATIVE,
                    .native_source_placement = loader.nativeWeightSourcePlacement(),
                    .captured_prefill_buckets = policy.prefill_bucket_rows,
                    .max_gpu_memory_bytes = config.memoryLimitBytes(DeviceType::CUDA),
                    .max_cpu_memory_bytes = config.memoryLimitBytes(DeviceType::CPU),
                    .serving_pool_demand_bytes = config.serve_mode
                        ? std::optional<std::uint64_t>{servingPoolMemoryDemand(
                              resolveInstalledServingCapacity(config.servingCapacityRequest()),
                              ServingPoolPerResponseBudget::defaultPolicy(),
                              ServingSlotDecisionGeometry::forVocabulary(profile.vocab_size))}
                        : std::nullopt});
                if (rank.speculation)
                {
                    if (local.size() != 1) throw std::logic_error("DeepSeek-V4 speculation requires one participant");
                    deepseek4::declareSpeculativeMemory(source.drafterLoader(), model, *rank.speculation, config.top_k, local.front());
                }
                const auto found=policy.native_context_budgets.find(candidate.membership.discoveryRanks().at(rank.rank));
                for(auto& cfg:local)if(cfg.device.is_gpu()){
                    const auto* keys=found==policy.native_context_budgets.end()?nullptr:&found->second;
                    const auto key=keys?std::find_if(keys->begin(),keys->end(),[&](const auto& k){return k.device==cfg.device;}):std::vector<PlanningNativeContextDeclaration>::const_iterator{};
                    if(keys && key!=keys->end())cfg.planning_native_context_birth=*key;
                    else if(policy.require_native_context_budgets)throw std::invalid_argument("Automatic dense admission omitted native birth evidence");
                }
                const auto graph_objects=policy.native_graph_objects.projectedOnto(candidate.membership.discoveryRanks());
                for(auto& cfg:local){cfg.native_ordering_events=policy.native_ordering_events;cfg.native_graph_objects=graph_objects;}
                per_rank_local.push_back(std::move(local));
            }
            // Mirror OrchestrationRunner's paged serving pool admission so automatic
            // planning prices the same single-GPU CUDA or packed CPU session that
            // runtime materializes, instead of the per-request ring cache.
            {
                const int world_ranks = static_cast<int>(ranks.size());
                const bool stages = config.pp_stage_definitions.size() > 1;
                const bool over_ranks = world_ranks > 1 && config.servesRequests() && !config.moe_routed_expert_plan &&
                    (requiresNamedDomainGlobalGraph(config) ||
                     (ranks.front().usesGlobalTP() && ranks.front().global_tp_domain_size == world_ranks));
                const auto attentionLayers = [&profile](int first, int last) {
                    int count = 0;
                    const int bounded = last >= 0 ? std::min(last, profile.mainLayerCount() - 1)
                                                  : profile.mainLayerCount() - 1;
                    for (int layer = first; layer <= bounded; ++layer)
                        count += PersistentStateMemoryEstimator::isFullAttentionLayer(profile, layer) ? 1 : 0;
                    return count;
                };
                const bool stage_without_pages = stages && std::any_of(
                    config.pp_stage_definitions.begin(), config.pp_stage_definitions.end(),
                    [&](const PPStageDefinition &stage) {
                        return attentionLayers(stage.first_layer, stage.last_layer) == 0;
                    });
                bool all_single_cpu = !ranks.empty() && !config.moe_routed_expert_plan;
                for (std::size_t idx = 0; idx < ranks.size() && all_single_cpu; ++idx)
                {
                    const auto &r = ranks[idx];
                    const auto &loc = per_rank_local[idx];
                    all_single_cpu = loc.size() == 1 && loc.front().device.is_cpu() &&
                        (over_ranks || (!r.usesGlobalTP() && world_ranks == 1)) &&
                        !r.usesLocalTP() && !r.usesLocalPP();
                }
                const auto &lead_rank = ranks.front();
                const auto cpu_selection = resolvePackedCPUServingRoute({
                    .serving = config.servesRequests(),
                    .single_cpu_participant = all_single_cpu,
                    .drafter = static_cast<bool>(lead_rank.speculation),
                    .ranks = world_ranks,
                    .unsharded_feature =
                        profile.expert_count > 0 ? "routed experts"
                        : profile.servingState() || profile.sparseServingState()
                            ? "state besides K and V"
                        : stage_without_pages ? "a pipeline stage without attention layers"
                        : stages && retainsMTPGraphCapacity(lead_rank.runtime.mtp) ? "MTP with pipeline stages"
                        : stages && packedCPUServingUsesDisk(lead_rank.runtime.prefix_cache)
                            ? "a disk tier with pipeline stages (--prefix-cache-storage ram)"
                        : "",
                    .architecture = profile.architecture,
                });
                if (cpu_selection.packed())
                {
                    for (std::size_t idx = 0; idx < ranks.size(); ++idx)
                    {
                        auto &rank = ranks[idx];
                        auto &participant = per_rank_local[idx].front();
                        if (config.benchmark_mode)
                            rank.runtime.prefix_cache.enabled = participant.prefix_cache.enabled = false;
                        const auto &prefix = rank.runtime.prefix_cache;
                        if (const std::string refusal = packedCPUServingRamBudgetRefusal(prefix); !refusal.empty())
                            throw std::invalid_argument(refusal);
                        const auto serving_geometry = resolveServingGeometry(
                            profile, prefix.block_size, config.prefill_max_bucket_size);
                        if (std::string geometry_error; !serving_geometry.aligned(&geometry_error))
                            throw std::invalid_argument("Packed CPU serving page geometry refused: " + geometry_error);
                        auto limits = resolvePackedCPUServingLimits(prefix);
                        participant.packed_cpu_serving_request = PackedCPUServingRequest{
                            limits, serving_geometry,
                            participant.mtp_enabled ? resolveMTPRetainedDraftCapacity(rank.runtime.mtp) + 1 : 0};
                        participant.prefix_cache = prefix;
                    }
                }
                else if (ranks.size() == 1 && per_rank_local.front().size() == 1 &&
                         per_rank_local.front().front().device.is_cuda())
                {
                    auto &rank = ranks.front();
                    auto &participant = per_rank_local.front().front();
                    const bool whole = !rank.usesGlobalTP() && !rank.usesLocalTP() && !rank.usesLocalPP() &&
                        !stages && !config.moe_routed_expert_plan;
                    const std::string refusal = gpuServingRefusal({
                        .serving = config.servesRequests(),
                        .cuda_cards = whole ? 1 : 0,
                        .mtp = retainsMTPGraphCapacity(rank.runtime.mtp),
                        .drafter = static_cast<bool>(rank.speculation),
                        .block_drafter = rank.speculation &&
                            (rank.speculation->method() == DrafterMethod::DSparkBlock ||
                             rank.speculation->method() == DrafterMethod::LearnedNextN),
                        .architecture = profile.architecture,
                    });
                    if (refusal.empty())
                    {
                        std::optional<PagedKVTierLimits> lower_tier;
                        if (const std::string tier_refusal = gpuServingLowerTierLimits(
                                rank.runtime.prefix_cache, config.benchmark_mode, lower_tier);
                            !tier_refusal.empty())
                            throw std::invalid_argument(tier_refusal);
                        const int drafts = rank.speculation
                            ? gpuServingDrafts(rank.speculation->comparisons())
                            : participant.mtp_enabled
                                ? gpuServingDrafts(resolveMTPRetainedDraftCapacity(rank.runtime.mtp)) : 0;
                        // Price the smallest session (one full context, zero checkpoints) so optional
                        // VRAM tables (PLE/Ngram) and LMHead shadow admission are not starved during
                        // candidate admission; runtime admission then gives remaining VRAM to the pool.
                        declareSingleGPUServing(participant, {
                            .profile = profile,
                            .seats = std::max(1, rank.runtime.batch_size),
                            .block_size = rank.runtime.prefix_cache.block_size,
                            .most_chunk_rows = config.prefill_max_bucket_size,
                            .drafts = drafts,
                            .lower_tier = std::move(lower_tier),
                            .records_logits = false,
                            .most_bytes = std::size_t{0},
                        });
                        if (config.benchmark_mode)
                            rank.runtime.prefix_cache.enabled = participant.prefix_cache.enabled = false;
                    }
                    else if (const std::string ring_refusal = ringPrefixCacheStorageRefusal(rank.runtime.prefix_cache);
                             !ring_refusal.empty())
                    {
                        throw std::invalid_argument(ring_refusal);
                    }
                }
                else if (!ranks.empty())
                {
                    if (const std::string ring_refusal = ringPrefixCacheStorageRefusal(ranks.front().runtime.prefix_cache);
                        !ring_refusal.empty())
                        throw std::invalid_argument(ring_refusal);
                }
            }
            std::vector<DevicePlanConfig> devices;
            for (std::size_t idx = 0; idx < ranks.size(); ++idx)
            {
                auto &rank = ranks[idx];
                auto &local = per_rank_local[idx];
                rank.runtime.retained_host_services = MemoryPlanner::declareRetainedHostServices(
                    profile, local, rank.rank, nullptr, inventory,
                    projectPlanningHostServiceBudget(policy.retained_host_services, candidate.membership, rank.rank));
                devices.insert(devices.end(), std::make_move_iterator(local.begin()), std::make_move_iterator(local.end()));
            }
            const bool gpu = std::any_of(devices.begin(), devices.end(), [](const auto &device) { return device.device.is_gpu(); });
            if (gpu && (!debugEnv().execution.gpu_graphs || !debugEnv().execution.prefill_graph_buckets))
                throw std::logic_error("Automatic GPU admission requires production captured generation");
            // The same selector owns CPU full-context and GPU bucket geometry;
            // do not duplicate its interpretation of an unset activation row cap.
            auto memory = MemoryPlanner::planLargestFittingResidentGraphRows(profile, devices,
                normalizePrefillGraphBuckets(policy.prefill_bucket_rows));
            // The row selector may return its smallest failed diagnostic plan.
            // Authenticate mandatory capacity through the canonical authority
            // before optional-table selection, whose input must already fit.
            // This rejects the candidate; it never reopens frozen rows/quotas.
            const PhysicalMemoryPlanAdmissionCertificate mandatory(memory.memory_plan.physicalPlan());
            auto final_plan=mandatory.plan();
            std::vector<std::shared_ptr<const ResolvedImmutableRowTablePlacement>> placements;
            for(const auto &request:candidateTableRequests(profile,ranks,memory.device_inputs,policy.probe_local_ram_node_placement))
            {
                auto selected=ImmutableRowTablePlacementPlanner::select(request,final_plan);
                placements.push_back(std::move(selected.placement));
                final_plan=std::move(selected.physical_plan);
            }
            {
                auto shadow_sel = selectLMHeadShadowAdmission(profile, memory.device_inputs, final_plan);
                for (auto &rank : ranks)
                    rank.runtime.lm_head_shadow_screen_policy = shadow_sel.policy;
                final_plan = std::move(shadow_sel.physical_plan);
            }
            auto certificate=std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(final_plan);
            publishCandidateTables(placements,ranks,memory.device_inputs);
            for (auto &rank : ranks)
                rank.runtime.attention_participants = projectAdmittedQwenSparseAttentionPrograms(
                    profile, memory.device_inputs, rank.rank);
            if (memory.resident_graph_rows <= 0)
                throw std::logic_error("Candidate admission returned no executable graph rows");
            for (auto &rank : ranks)
            {
                rank.runtime.resident_graph_rows = memory.resident_graph_rows;
                rank.runtime.cpu_expert_storage_geometries.clear();
                for (const auto &entry : memory.memory_plan.cpu_expert_storage_geometries)
                {
                    if (entry.world_rank == rank.rank)
                        rank.runtime.cpu_expert_storage_geometries.push_back(entry);
                }
            }
            // The memory selector preserves ordinary CPU continuation capacity
            // even when a GPU peer uses a smaller bucket. Return its exact
            // evaluated inputs instead of repeating that policy here.
            return {std::move(candidate), std::move(ranks), std::move(memory.device_inputs),
                std::move(certificate), nullptr};
        }

        const auto &overlay_plan = *config.moe_routed_expert_plan;
        if (std::any_of(overlay_plan.domains.begin(), overlay_plan.domains.end(), [](const auto &domain) {
                return std::any_of(domain.participants.begin(), domain.participants.end(), [](const auto &device) { return device.isGPU(); });
            }) && (!debugEnv().execution.gpu_graphs || !debugEnv().execution.prefill_graph_buckets))
            throw std::logic_error("Automatic GPU overlay admission requires production captured generation");
        const auto &runtime = ranks.front().runtime;
        const auto &mtp = runtime.mtp;
        const int decode_rows = retainsMTPGraphCapacity(mtp) ? std::max(1, resolveMTPRetainedTargetQueryRows(mtp))
            : ranks.front().speculative_target_rows;
        const auto family = resolveMoEOverlayInferenceGraphFamilyIdentity(loader, loader.architecture(), loader.blockCount(),
            retainsMTPGraphCapacity(mtp) ? MoEOverlayMTPGraphFamilyPolicy::RetainModelSidecars : MoEOverlayMTPGraphFamilyPolicy::MainOnly,
            1, std::max(decode_rows, std::max(1, runtime.moe_routed_prefill.overlay_segment_rows)),
            decode_rows, std::max(1, runtime.batch_size),
            retainsMTPGraphCapacity(mtp) ? resolveMTPRetainedDraftCapacity(mtp) : decode_rows - 1);
        const auto &manifest = preparation->manifest(0,family.routedLayerCapacity(),family.routedLayerCapacity());
        const auto capacity_policy = resolveMoEOverlayCapacityAdmissionPolicy(
            overlay_plan, config, inventory.world_size, family.routedLayerCapacity(), profile.expert_count);
        const auto rows = segmentedPrefillGraphRowCandidates(policy.prefill_bucket_rows,
            runtime.max_seq_len, runtime.moe_routed_prefill.overlay_segment_rows);
        if (rows.empty()) throw std::invalid_argument("Candidate overlay has no captured-prefill row choices");
        std::string last_capacity_error;
        std::optional<MoEOverlayCapacityDraft> selected_draft;
        std::optional<LMHeadShadowAdmissionRequest> selected_shadow_req;
        std::vector<MoEOverlayLocalCapacityPlannerResult> selected_local;
        std::vector<int> selected_segments;
        for (const int candidate_rows : rows)
        {
            try
            {
                std::vector<MoEOverlayBoundPhysicalMemoryBudget> budgets;
                std::vector<MoEOverlayLocalCapacityPlannerResult> local;
                std::vector<int> segments;
                for (size_t index = 0; index < ranks.size(); ++index)
                {
                    auto inputs = buildMoEOverlayMemoryPlanInputs({
                        .model = profile, .rank_plan = ranks[index], .config = config,
                        .inventory = inventory, .execution = *compiled[index].overlayExecution(),
                        .capacity_policy = capacity_policy, .retained_mtp = mtp, .graph_family = family,
                        .prefill = {.bucket_rows = policy.prefill_bucket_rows,
                            .minimum_sequence_rows = policy.minimum_prefill_sequence_rows,
                            .maximum_cached_buckets = policy.maximum_cached_prefill_buckets},
                        .gpu_weight_load = {.policy = policy.weight_load, .maximum_source_bytes = weight_load.maximum_source_bytes},
                        .original_expert_manifest=manifest,
                        .weight_precision=WeightPrecision::NATIVE,
                        .native_source_placement=ranks[index].numa_node>=0
                            ? CPUStoragePlacement::onNode(ranks[index].numa_node):CPUStoragePlacement::local()},
                        candidate_rows);
                    inputs.local_capacity.require_native_context_budgets=policy.require_native_context_budgets;
                    inputs.local_capacity.native_graph_objects=policy.native_graph_objects.projectedOnto(candidate.membership.discoveryRanks());
                    const int discovery=candidate.membership.discoveryRanks().at(index);
                    const auto birth=policy.native_context_budgets.find(discovery);
                    if(birth!=policy.native_context_budgets.end())inputs.local_capacity.native_context_budgets=birth->second;
                    if(policy.require_native_context_budgets){
                        const auto& local=ranks[index];
                        for(const auto device:local.local_tp_devices)if(device.toLocalDeviceId().is_gpu() &&
                            std::none_of(inputs.local_capacity.native_context_budgets.begin(),inputs.local_capacity.native_context_budgets.end(),[&](const auto& key){return key.device==device.toLocalDeviceId();}))
                            throw std::invalid_argument("Automatic admission omitted selected GPU native birth evidence");
                    }
                    inputs.local_capacity.native_ordering_events=policy.native_ordering_events;
                    inputs.local_capacity.retained_host_services = projectPlanningHostServiceBudget(
                        policy.retained_host_services, candidate.membership, ranks[index].rank);
                    if (ranks[index].speculation)
                        inputs.local_capacity.declare_speculation = [&](DevicePlanConfig &member, int members) {
                            deepseek4::declareSpeculativeMemory(source.drafterLoader(), model, *ranks[index].speculation,
                                config.top_k, member, members);
                        };
                    // A server opens one session over these GPUs: price it as the runner will.
                    if (const auto &serving = ranks[index].runtime; serving.gpu_serving_group_seats > 0)
                    {
                        std::optional<PagedKVTierLimits> lower_tier;
                        if (const std::string refusal = gpuServingLowerTierLimits(serving.prefix_cache, config.benchmark_mode, lower_tier); !refusal.empty())
                            throw std::invalid_argument(refusal);
                        const auto *drafter = ranks[index].speculation ? &*ranks[index].speculation : nullptr;
                        const int drafts = drafter && (drafter->method() == DrafterMethod::DSparkBlock || drafter->method() == DrafterMethod::LearnedNextN)
                            ? gpuServingDrafts(drafter->comparisons()) : 0;
                        inputs.local_capacity.declare_serving = [&, lower_tier, drafts](DevicePlanConfig &card, int cards) {
                            // Price the smallest session (one context, zero checkpoints) so routed experts fit first;
                            // runtime admission then gives the remaining device memory to the shared pool.
                            (void)declareGPUServingGroup(card, {.profile = profile, .seats = serving.gpu_serving_group_seats,
                                .block_size = serving.prefix_cache.block_size, .most_chunk_rows = config.prefill_max_bucket_size,
                                .drafts = drafts, .lower_tier = lower_tier, .most_bytes = std::size_t{0}}, cards);
                        };
                    }
                    local.push_back(MoEOverlayLocalCapacityPlanner::plan(inputs.local_capacity));
                    segments.push_back(inputs.prefill_segment_rows);
                    budgets.insert(budgets.end(), local.back().physical_budgets.begin(), local.back().physical_budgets.end());
                }
                std::vector<DevicePlanConfig> candidate_devices;
                for (const auto &rank_local : local)
                    candidate_devices.insert(candidate_devices.end(),
                                             rank_local.device_inputs.begin(),
                                             rank_local.device_inputs.end());
                auto candidate_shadow_req = buildLMHeadShadowAdmissionRequest(profile, candidate_devices);
                std::vector<PhysicalMemoryAllocatorIdentity> fallback_allocators;
                for (const auto &tier : overlay_plan.routed_tiers)
                {
                    if (!tier.fallback)
                        continue;
                    for (const auto &domain : overlay_plan.domains)
                    {
                        if (domain.name != tier.domain)
                            continue;
                        for (std::size_t idx = 0; idx < domain.participants.size(); ++idx)
                        {
                            const int world_rank =
                                (idx < domain.world_ranks.size() && domain.world_ranks[idx] >= 0)
                                    ? domain.world_ranks[idx]
                                    : (domain.owner_rank >= 0 ? domain.owner_rank : 0);
                            fallback_allocators.push_back({
                                .world_rank = world_rank,
                                .device = domain.participants[idx].toLocalDeviceId(),
                            });
                        }
                    }
                }
                std::optional<MoEOverlayCapacityDraft> draft;
                const bool wide_cuda_mtp_shadow =
                    retainsMTPGraphCapacity(candidate.config.mtp) &&
                    !candidate_shadow_req.participants.empty() &&
                    std::all_of(candidate_shadow_req.participants.begin(),
                                candidate_shadow_req.participants.end(),
                                [](const LMHeadShadowParticipantCharge &p) {
                                    return p.resource.device.is_cuda() && p.vocab_local >= 96000;
                                });
                const bool allow_q6k_for_mtp =
                    retainsMTPGraphCapacity(candidate.config.mtp) &&
                    (resolveEffectiveMTPDraftDiet(candidate.config.mtp_draft_diet).usesQ4ShadowDraftHead() ||
                     wide_cuda_mtp_shadow);
                if (lmHeadShadowShouldPreReserveAheadOfOverlayExperts(
                        candidate_shadow_req, fallback_allocators, allow_q6k_for_mtp))
                {
                    PhysicalMemoryPlanBuilder base_builder;
                    for (const auto &b : budgets)
                        base_builder.add(b.bom());
                    const auto sel = selectLMHeadShadowAdmission(candidate_shadow_req, base_builder.build());
                    if (sel.policy == LMHeadShadowScreenPolicy::CertifiedQ4_0L2Opt)
                    {
                        auto cert = std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(sel.physical_plan);
                        std::vector<MoEOverlayBoundPhysicalMemoryBudget> reserved;
                        reserved.reserve(budgets.size());
                        for (const auto &b : budgets)
                        {
                            reserved.emplace_back(
                                b.resourceId(), cert,
                                PhysicalMemoryAllocatorIdentity{b.worldRank(), b.device()});
                        }
                        try
                        {
                            draft.emplace(MoEOverlayCapacityAdmission::resolveCapacityDraft(
                                overlay_plan, profile.expert_count, manifest, reserved, capacity_policy));
                            candidate_shadow_req.pre_reserved_in_base_plan = true;
                        }
                        catch (const MoEOverlayCapacityExhausted &)
                        {
                            candidate_shadow_req.pre_reserved_in_base_plan = false;
                        }
                    }
                }
                if (!draft)
                {
                    draft.emplace(MoEOverlayCapacityAdmission::resolveCapacityDraft(
                        overlay_plan, profile.expert_count, manifest, budgets, capacity_policy));
                }
                selected_draft.emplace(std::move(*draft));
                selected_shadow_req = std::move(candidate_shadow_req);
                selected_local=std::move(local);
                selected_segments=std::move(segments);
                break;
            }
            catch (const PhysicalMemoryCapacityExhausted &error)
            {
                // Only the higher-priority row/quota draft may choose a smaller shape.
                last_capacity_error=error.what();
            }
        }
        if(!selected_draft)
            throw PhysicalMemoryCapacityExhausted("No complete ExpertOverlay candidate graph fits: " + last_capacity_error);
        for(size_t index=0;index<ranks.size();++index)
        {
            ranks[index].runtime.retained_host_services = retainedHostServicesFromInputs(
                selected_local[index].device_inputs, ranks[index].rank);
            ranks[index].runtime.resident_graph_rows=selected_local[index].resident_graph_rows;
            ranks[index].runtime.moe_routed_prefill.overlay_segment_rows=selected_segments[index];
        }
        std::vector<DevicePlanConfig> devices;
        for(auto &rank:selected_local)
            devices.insert(devices.end(),std::make_move_iterator(rank.device_inputs.begin()),
                std::make_move_iterator(rank.device_inputs.end()));
        // This extension is outside every row/quota catch. No incomplete PMA
        // certificate exists and a table rejection cannot change the frozen draft.
        const auto requests=candidateTableRequests(profile,ranks,devices,policy.probe_local_ram_node_placement);
        const auto shadow_req = selected_shadow_req.has_value()
            ? *selected_shadow_req
            : buildLMHeadShadowAdmissionRequest(profile,devices);
        auto capacities=selected_draft->admit(requests, shadow_req.eligible() ? std::optional<LMHeadShadowAdmissionRequest>(shadow_req) : std::nullopt);
        if(capacities.size()!=1u)
            throw std::logic_error("Candidate overlay final admission lost its exact stage");
        auto capacity=std::move(capacities.front());
        publishCandidateTables(capacity.ngram_table_placements,ranks,devices);
        for (auto &rank : ranks)
            rank.runtime.lm_head_shadow_screen_policy = capacity.lm_head_shadow_screen_policy;
        for (auto &rank : ranks)
            rank.runtime.attention_participants =
                projectAdmittedQwenSparseAttentionPrograms(profile, devices, rank.rank);
        /*
         * Auto's capacity result proves and ranks this topology at
         * discovery time; it is not a user-authored fixed quota.
         * Backend contexts and rank-local graph resources are created
         * after that observation. Persisting every last estimated
         * expert slot as FixedPerLayer would turn a small, legitimate
         * change in free VRAM into a startup failure even though the
         * same automatic policy fits with one fewer resident expert.
         * Preserve auto quota intent in the apply document. The live
         * runner resolves its complete BOM against its refreshed
         * PhysicalMemoryAuthority observation before allocating any
         * expert, without changing topology or movement policy.
         */
        auto certificate=capacity.physical_memory_admission;
        return {std::move(candidate),std::move(ranks),std::move(devices),std::move(certificate),
            std::make_shared<const MoEOverlayResolvedCapacityPlan>(std::move(capacity))};
    }
}

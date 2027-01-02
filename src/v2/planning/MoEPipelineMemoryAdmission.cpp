/**
 * @file MoEPipelineMemoryAdmission.cpp
 * @brief Compose model-owned stage manifests and complete pipeline memory admission.
 *
 * Shared archive backing and pipeline channels are assembled by the fixed-owner
 * planner once. Expert capacity then joins every contribution through PMA before
 * optional replicas consume remaining capacity. No per-stage free-byte arithmetic
 * or temporary publication of a partially admitted topology is permitted here.
 * CPU serial storage declarations survive admission and runtime projection.
 * Final immutable source placements reach both rank runtime and stage device
 * inputs, so setup and automatic costing consume the same admitted authority.
 *
 * Local and global pipeline stages share the original rank-owned prepared
 * source and PMA handoff. Global topology remains immutable metadata; remote
 * execution, activation transport and model-context reuse are not impersonated.
 */
#include "planning/MoEPipelineMemoryAdmission.h"
#include "planning/LMHeadShadowAdmission.h"
#include "planning/OriginalRankCapacityExchange.h"
#include "execution/runner/RankInitializationLifecycle.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include <map>
#include "execution/moe/MoEOverlayNoPeerResidency.h"
#include "backends/NativeContextPreparation.h"
#include "planning/MoEOverlayPlanningInputs.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/PlanningAdmissionPreparation.h"
#include "planning/PlanningHostServiceEvidence.h"
#include "execution/local_execution/engine/PrefillBucketUtils.h"
#include "execution/mtp/MTPWeightManifest.h"
#include "loaders/ModelLoader.h"
#include <algorithm>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Bind one original cold source into a runtime copy without changing topology.
         * @param plan Parent or child runtime projection, still before fixed/optional planning.
         * @param source Exact serving source; null preserves source-free discovery only.
         * @throws std::logic_error For an absent/replaced inherited owner or an unfrozen/foreign source.
         */
        void bindOriginalPipelineSource(RankExecutionPlan& plan,
            const std::shared_ptr<NativeContextPreparation>& source)
        {
            const auto& inherited=plan.runtime.native_context_preparation;
            if(inherited && (!source || inherited.get()!=source.get() ||
                inherited.owner_before(source) || source.owner_before(inherited)))
                throw std::logic_error("Pipeline admission cannot omit or replace its original native source");
            if(source){
                if(source->memory()->worldRank()!=plan.rank ||
                    source->memory()->phase()!=PhysicalMemoryAuthorityPhase::Preparing)
                    throw std::logic_error("Pipeline admission requires its original Preparing rank source");
                (void)source->mandatoryBOM(); // Requires the original closed planning snapshot.
            }
            plan.runtime.native_context_preparation=source;
        }
    }
    void AdmittedMoEPipelineMemory::publishRuntimeCapacity(RuntimeConfig &runtime) const
    {
        const auto& original=rank_plan_.runtime.native_context_preparation;
        const auto& current=runtime.native_context_preparation;
        if(current && (!original || current.get()!=original.get() ||
            current.owner_before(original) || original.owner_before(current)))
            throw std::logic_error("Pipeline capacity publication cannot replace its original native source");
        runtime.native_context_preparation=original;
        runtime.resident_graph_rows = rank_plan_.runtime.resident_graph_rows;
        runtime.moe_routed_prefill.overlay_segment_rows = rank_plan_.runtime.moe_routed_prefill.overlay_segment_rows;
        runtime.ngram_table_placement = rank_plan_.runtime.ngram_table_placement;
        runtime.attention_participants = rank_plan_.runtime.attention_participants;
        runtime.cpu_serial_expert_storage = rank_plan_.runtime.cpu_serial_expert_storage;
        runtime.retained_host_services = rank_plan_.runtime.retained_host_services;
        runtime.lm_head_shadow_screen_policy = rank_plan_.runtime.lm_head_shadow_screen_policy;
        if (!rank_plan_.runtime.rank_ordered_resources.empty())
            runtime.rank_ordered_resources = rank_plan_.runtime.rank_ordered_resources;
        if (!rank_plan_.runtime.native_collective_memory.empty())
            runtime.native_collective_memory = rank_plan_.runtime.native_collective_memory;
    }

    AdmittedMoEPipelineMemory AdmittedMoEPipelineMemory::admit(
        const ResolvedRankOrchestration &topology, const PlanningModelMetadata &model,
        const ModelLoader &loader, const ClusterInventory &inventory,
        const MoEPipelineMemoryPolicy &policy)
    {
        const auto &profile = model.memoryProfile();
        auto parent = topology.rankPlan();
        const bool global = topology.globalPipeline().has_value();
        // SINGLE PARENT REQUEST/POOL AUTHORITY before aggregate admission: the
        // global pipeline's vocabulary-head owner (or the sole local-process
        // rank). Every child's overlay inputs are gated on THIS authority so
        // only the parent serving rank is charged — never every stage root.
        const std::optional<int> serving_pool_authority =
            global ? std::optional<int>{requestAuthorityRank(*topology.globalPipeline())}
                   : std::optional<int>{parent.rank};
        const int expected_profile_layers =
            (loader.architecture() == "qwen4exp" || loader.architecture() == "nemochonk")
                ? mainLayerCountExcludingMTP(
                      loader, loader.architecture(), static_cast<int>(loader.blockCount()))
                : static_cast<int>(loader.blockCount());
        if (topology.pipelineStages().empty() || (!global && topology.pipelineStages().size() < 2) ||
            topology.overlayExecution() || topology.config().moe_routed_expert_plan ||
            (!global && (!parent.usesLocalPP() || inventory.world_size != 1 || parent.rank != 0)) || inventory.world_size <= 0 ||
            inventory.ranks.size() != static_cast<size_t>(inventory.world_size) ||
            parent.rank < 0 || parent.rank >= inventory.world_size ||
            inventory.ranks[parent.rank].rank != parent.rank ||
            (global && topology.globalPipeline()->world_size != inventory.world_size) || profile.expert_count <= 0 ||
            profile.architecture != loader.architecture() ||
            profile.n_layers != expected_profile_layers ||
            policy.prefill.bucket_rows.empty() ||
            std::any_of(policy.prefill.bucket_rows.begin(), policy.prefill.bucket_rows.end(),
                [](int rows) { return rows <= 0; }))
            throw std::invalid_argument("MoE pipeline admission requires one complete rank-owned topology, source and capture policy");

        for (int rank = 0; rank < inventory.world_size; ++rank)
            if (inventory.ranks[rank].rank != rank)
                throw std::invalid_argument("MoE pipeline admission requires exact observed rank membership");
        std::optional<PlanningAdmissionPreparation> local_preparation;
        auto *preparation=policy.source_preparation;
        if(!preparation){local_preparation.emplace(loader,model,policy.gpu_weight_load.policy);preparation=&*local_preparation;}
        preparation->requireOriginal(loader,model,policy.gpu_weight_load.policy);
        // The immutable topology predates serving-context preparation. Carry
        // the actual already-created owner through runtime copies before the
        // existing shared fixed-BOM planner deduplicates it across all stages.
        bindOriginalPipelineSource(parent,policy.native_context_preparation);
        if (!policy.rank_ordered_resources.empty())
            parent.runtime.rank_ordered_resources = policy.rank_ordered_resources;
        if (!policy.native_collective_memory.empty())
            parent.runtime.native_collective_memory = policy.native_collective_memory;
        AdmittedMoEPipelineMemory result(parent);
        result.global_pipeline_ = topology.globalPipeline();
        result.stages_.reserve(topology.pipelineStages().size());
        const auto &mtp = parent.runtime.mtp;
        const int decode_rows = retainsMTPGraphCapacity(mtp) ? resolveMTPRetainedTargetQueryRows(mtp) : 1;
        const auto &family = preparation->graphFamily(retainsMTPGraphCapacity(mtp)
                ? MoEOverlayMTPGraphFamilyPolicy::RetainModelSidecars : MoEOverlayMTPGraphFamilyPolicy::MainOnly,
            1, std::max(decode_rows, parent.runtime.moe_routed_prefill.overlay_segment_rows),
            decode_rows, parent.runtime.batch_size, resolveMTPRetainedDraftCapacity(mtp));
        if (family.main_layer_count != model.mainLayerCount())
            throw std::invalid_argument("MoE pipeline descriptor differs from the model's main-layer manifest");
        const auto declaration=[&](const ResolvedMoEPipelineStage& child,bool own_source) {
            AdmittedMoEPipelineStage stage(child);
            // Every stage carries the total of its card; the planner charges a card once.
            if (!policy.candidate_rank_budgets.empty())
                stage.rank_plan_.runtime.native_collective_memory =
                    policy.candidate_rank_budgets.at(stage.rank_plan_.rank).native_collective_memory;
            if(own_source)
            {
                bindOriginalPipelineSource(stage.rank_plan_,policy.native_context_preparation);
                if (!policy.native_collective_memory.empty())
                    stage.rank_plan_.runtime.native_collective_memory = policy.native_collective_memory;
                if (!policy.rank_ordered_resources.empty() && stage.rank_plan_.usesLocalTP())
                {
                    stage.rank_plan_.runtime.rank_ordered_resources.clear();
                    for (const auto &resource : policy.rank_ordered_resources)
                    {
                        const bool in_stage = std::any_of(
                            stage.rank_plan_.local_tp_devices.begin(),
                            stage.rank_plan_.local_tp_devices.end(),
                            [&](const GlobalDeviceAddress &addr)
                            { return addr.toLocalDeviceId() == resource.device; });
                        if (in_stage)
                            stage.rank_plan_.runtime.rank_ordered_resources.push_back(resource);
                    }
                }
            }
            const auto &scope = child.scope();
            const int routed_count = scope.has_lm_head
                ? family.routedLayerCapacity() - scope.first_layer : scope.layerCount();
            stage.family_ = family.forRoutedLayerInterval(scope.first_layer, routed_count);
            stage.manifest_ = preparation->manifest(scope.first_layer,routed_count,family.routedLayerCapacity());
            stage.storage_policy_ = resolveMoEOverlayCapacityAdmissionPolicy(
                *child.config().moe_routed_expert_plan, child.config(), inventory.world_size,
                routed_count, profile.expert_count);
            return stage;
        };

        // All stage policies are already authored-domain normalized here. A
        // Static tail still consumes the minimum when an upstream controller
        // is Dynamic; parent defaults cannot replace these original policies.
        std::optional<DeviceType> native_type;
        bool homogeneous_local = !global;
        bool active_upstream = false;
        const auto observe_native = [&](const GlobalDeviceAddress &device) {
            if (!native_type) native_type = device.device_type;
            homogeneous_local &= device.toLocalDeviceId().is_gpu() && device.device_type == *native_type;
        };
        for (const auto &device : parent.local_pp_devices) observe_native(device);
        for (const auto &stage : parent.local_pp_stage_tp_info) for (const auto &device : stage.devices) observe_native(device);
        for (const auto &child : topology.pipelineStages()) {
            active_upstream |= !child.scope().has_lm_head && child.config().moe_rebalance.mode == MoERebalanceRuntimeMode::Dynamic &&
                child.config().moe_routed_expert_plan && !MoEOverlayNoPeerResidency::hasNoPeerTopology(*child.config().moe_routed_expert_plan);
        }
        const bool native_maintenance_budget = homogeneous_local && active_upstream && mtp.enabled;

        const std::vector<int> buckets(policy.prefill.bucket_rows.begin(), policy.prefill.bucket_rows.end());
        const auto candidates = segmentedPrefillGraphRowCandidates(buckets,
            parent.runtime.max_seq_len, parent.runtime.moe_routed_prefill.overlay_segment_rows);
        if (candidates.empty())
            throw std::invalid_argument("MoE pipeline admission has no captured-prefill row choices");
        std::optional<MoEOverlayCapacityDraft> selected;
        const auto cpu_programs=topology.globalPipeline()
            ? originalCPUPipelinePrograms(topology.config(),*topology.globalPipeline(),inventory)
            : std::vector<OriginalCPUPipelineProgram>{};
        const auto &original = policy.original_parent;
        const bool planning_candidate = !policy.candidate_rank_budgets.empty();
        if (planning_candidate && (original || policy.native_context_preparation ||
            policy.candidate_rank_budgets.size() != inventory.ranks.size()))
            throw std::invalid_argument("Source-free pipeline planning requires all exact original rank budgets and no live source");
        const bool cross_rank = global && (planning_candidate || !cpu_programs.empty()) && inventory.world_size > 1;
        // Multi-rank GPU-only global pipelines keep rank-local PMA certificates
        // (matching each rank's NativeContextPreparation observations), yet every
        // rank must still agree on one common resident_graph_rows envelope so
        // cross-stage activation_transport_staging BOMs and runtime transfer
        // channels size to the exact same boundary row capacity.
        const bool sync_rows = global && original && inventory.world_size > 1;
        if((cross_rank || sync_rows) && original && (original->rank()!=parent.rank || original->world_size()!=inventory.world_size ||
            original->communicator()==MPI_COMM_NULL))
            throw std::invalid_argument("Pipeline capacity requires its same original parent rank/context");
        if(global && inventory.world_size > 1 && !original && policy.native_context_preparation)
            throw std::invalid_argument("Serving pipeline capacity cannot replace original-rank evidence with source-free planning");
        const auto capacity_phase=[&](std::uint32_t ordinal,std::string_view name,auto&& work) {
            auto phase=RankInitializationLifecycle::execute({ordinal,name},std::forward<decltype(work)>(work),
                [&](auto identity,auto outcome)->RankInitializationConsensusResult {
                    if(!original)return {.outcome=outcome==RankInitializationLocalOutcome::Succeeded?
                        RankInitializationConsensusOutcome::AllRanksSucceeded:RankInitializationConsensusOutcome::AtLeastOneRankFailed};
                    return MPIRankInitializationConsensus::reach(original->communicator(),identity,outcome);
                });
            switch(phase.status) {
                case RankInitializationPhaseStatus::Succeeded:
                case RankInitializationPhaseStatus::LocalStepReturnedFailure:
                case RankInitializationPhaseStatus::LocalStepThrewException:
                case RankInitializationPhaseStatus::PeerStepFailed:return phase;
                default:throw std::runtime_error(phase.diagnostic("Original pipeline capacity"));
            }
        };
        std::map<int,ResolvedRankOrchestration> compiled;
        std::map<int,std::vector<AdmittedMoEPipelineStage>> owned;
        std::vector<AdmittedMoEPipelineStage> canonical;
        const auto declare_original=[&] {
            for(const auto& child:topology.pipelineStages())result.stages_.push_back(declaration(child,true));
            if(!cross_rank)return true;
            compiled.emplace(parent.rank,topology);owned.emplace(parent.rank,result.stages_);
            for(int rank=0;rank<inventory.world_size;++rank)if(rank!=parent.rank) {
                ExecutionPlanBuilder compiler;
                auto foreign=ResolvedRankOrchestration::resolve(topology.config(),model,inventory,compiler,rank);
                const auto entry=compiled.emplace(rank,std::move(foreign)).first;
                std::vector<AdmittedMoEPipelineStage> stages;
                for(const auto& child:entry->second.pipelineStages())stages.push_back(declaration(child,false));
                owned.emplace(rank,std::move(stages));
            }
            // Metadata comes from the SAME original declaration/model/inventory.
            // Only actual local native/fixed contributions are exchanged below;
            // these foreign projections never create contexts or grant capacity.
            for(const auto& stage:topology.globalPipeline()->stages) {
                const int owner=stage.is_global_tp?stage.participating_ranks.front():stage.owning_rank;
                const auto& declarations=owned.at(owner);
                const auto found=std::find_if(declarations.begin(),declarations.end(),
                    [&](const auto& child){return child.topology_.stageId()==stage.stage_id;});
                if(found==declarations.end() || found->topology_.scope().first_layer!=stage.first_layer ||
                    found->topology_.scope().last_layer!=stage.last_layer+1)
                    throw std::invalid_argument("Pipeline capacity omitted an original semantic stage declaration");
                canonical.push_back(*found);
            }
            return true;
        };
        if((cross_rank || sync_rows) && original) {
            const auto ready=capacity_phase(0,"pipeline-capacity.original-declarations",declare_original);
            if(!ready.succeeded())throw std::invalid_argument(ready.diagnostic("Original pipeline capacity declarations"));
            requireIdenticalOverlayGraphRowCandidates(candidates,original);
        } else (void)declare_original();
        std::vector<MoEOverlayLocalCapacityPlannerResult> selected_fixed;
        std::vector<int> selected_segments;
        using FixedRankInputs = std::pair<std::vector<MoEOverlayLocalCapacityPlannerResult>, std::vector<int>>;
        std::map<int, FixedRankInputs> selected_source_free;
        std::string last_capacity_error;
        auto prefill_policy = policy.prefill;
        prefill_policy.exact_fixed_pipeline_widths = !global && parent.runtime.ngram_table_policy.isGPUFixedHeadSharded();
        const auto fixed_for=[&](const ResolvedRankOrchestration& owner_topology,
            const std::vector<AdmittedMoEPipelineStage>& declarations,int rows) {
            std::vector<MoEOverlayLocalCapacityPlannerInput> inputs;
            std::vector<int> segments;
            for (const auto &stage : declarations)
            {
                const auto &child = stage.topology_;
                const auto original_cpu=std::find_if(cpu_programs.begin(),cpu_programs.end(),
                    [&](const auto& program){return program.stageId()==child.stageId();});
                auto input = buildMoEOverlayPipelineStageInputs({
                    .model = profile, .rank_plan = stage.rank_plan_, .config = child.config(),
                    .inventory = inventory, .execution = child.overlayExecution(),
                    .capacity_policy = stage.storage_policy_, .retained_mtp = stage.rank_plan_.runtime.mtp,
                    .graph_family = stage.family_, .prefill = prefill_policy,
                    .gpu_weight_load = policy.gpu_weight_load, .snapshot_capacity = policy.snapshot_capacity,
                    .model_graph_topology_variant_count = policy.model_graph_topology_variant_count,
                    .pipeline_stage = child.scope(), .original_expert_manifest=stage.manifest_,
                    .weight_precision=WeightPrecision::NATIVE,
                    .native_source_placement=loader.nativeWeightSourcePlacement(),
                    .native_pipeline_maintenance_budget=native_maintenance_budget,
                    .original_cpu_stage_program=original_cpu==cpu_programs.end()?nullptr:&*original_cpu},
                    rows,
                    // MANDATORY contribution plan (typed pipeline entry): only
                    // the parent serving STAGE (vocabulary-head stage on the
                    // parent authority) contributes — every other stage is an
                    // explicit no-contribution. No default-to-child-root path.
                    MoEOverlayPipelineStageContribution{
                        .parent_authority = *serving_pool_authority,
                        .contributes = stage.rank_plan_.has_lm_head &&
                                        (global ? stage.rank_plan_.rank ==
                                                      *serving_pool_authority
                                                : true)});
                input.local_capacity.original_cpu_pipeline_programs=cpu_programs;
                const auto rank = owner_topology.rankPlan().rank;
                const auto *budget = planning_candidate ? &policy.candidate_rank_budgets.at(rank) : nullptr;
                input.local_capacity.native_context_budgets = budget ? budget->native_contexts : policy.native_context_budgets;
                input.local_capacity.require_native_context_budgets=policy.require_native_context_budgets;
                input.local_capacity.native_graph_objects=policy.native_graph_objects;
                input.local_capacity.native_ordering_events=policy.native_ordering_events;
                input.local_capacity.retained_host_services = budget ? budget->host : policy.retained_host_services;
                inputs.push_back(std::move(input.local_capacity));
                segments.push_back(input.prefill_segment_rows);
            }
            auto fixed = MoEOverlayLocalCapacityPlanner::planPipeline(owner_topology, inputs);
            return std::pair{std::move(fixed),std::move(segments)};
        };
        for(const int rows:candidates) {
            std::vector<MoEOverlayLocalCapacityPlannerResult> fixed;
            std::vector<int> segments;
            std::optional<OriginalPipelineCapacitySendFrame> frame;
            std::map<int, FixedRankInputs> source_free;
            const auto local_work=[&] {
                auto candidate=fixed_for(topology,result.stages_,rows);
                fixed=std::move(candidate.first);segments=std::move(candidate.second);
                if(cross_rank && original) {
                    std::vector<OriginalPipelineFixedContribution> contributions;
                    for(size_t index=0;index<result.stages_.size();++index)
                        contributions.push_back({result.stages_[index].topology_.stageId(),fixed[index].physical_budgets});
                    frame=OriginalPipelineCapacitySendFrame::prepare(*topology.globalPipeline(),parent.rank,contributions);
                }
                return true;
            };
            const auto complete_work=[&] {
                std::vector<OriginalPipelineStageBudgets> complete;
                if(cross_rank && original) complete=gatherOriginalPipelineCapacityBudgets(*frame,original,*topology.globalPipeline());
                else if(cross_rank) {
                    for(const auto& stage:canonical)complete.push_back({stage.topology_.stageId(),{}});
                    // Source-free discovery reuses the SAME fixed planner on
                    // every immutable original rank projection. It performs no
                    // native birth/admission and never supplies serving evidence.
                    for(int rank=0;rank<inventory.world_size;++rank) {
                        auto candidate=rank==parent.rank?std::pair{fixed,segments}:fixed_for(compiled.at(rank),owned.at(rank),rows);
                        for(size_t index=0;index<owned.at(rank).size();++index) {
                            const int stage=owned.at(rank)[index].topology_.stageId();
                            auto target=std::find_if(complete.begin(),complete.end(),[&](const auto& entry){return entry.stage_id==stage;});
                            if(target==complete.end())throw std::logic_error("Source-free planning produced a foreign original stage");
                            target->budgets.insert(target->budgets.end(),candidate.first[index].physical_budgets.begin(),candidate.first[index].physical_budgets.end());
                        }
                        if (rank != parent.rank)
                            source_free.emplace(rank, std::move(candidate));
                    }
                }
                std::vector<MoEOverlayStageCapacityRequest> requests;
                const auto& declarations=cross_rank?canonical:result.stages_;
                for(size_t index=0;index<declarations.size();++index) {
                    const auto& stage=declarations[index];
                    if(cross_rank && (index>=complete.size() || complete[index].stage_id!=stage.topology_.stageId()))
                        throw std::logic_error("Pipeline capacity exchange changed original stage order");
                    requests.push_back({*stage.topology_.config().moe_routed_expert_plan,profile.expert_count,stage.manifest_,
                        cross_rank?complete[index].budgets:fixed[index].physical_budgets,stage.storage_policy_});
                }
                selected=MoEOverlayCapacityAdmission::resolvePipelineCapacityDraft(requests);
                return true;
            };
            if(cross_rank && original) {
                if (auto rejected = runOriginalPipelineCapacityTrial(*original, rows,
                        "pipeline-capacity.local-fixed", "Original pipeline fixed capacity", local_work)) {
                    last_capacity_error = std::move(*rejected);
                    continue;
                }
                if (auto rejected = runOriginalPipelineCapacityTrial(*original, rows,
                        "pipeline-capacity.complete-fixed", "Original pipeline complete capacity", complete_work)) {
                    last_capacity_error = std::move(*rejected);
                    selected.reset();
                    continue;
                }
            } else if(sync_rows) {
                if (auto rejected = runOriginalPipelineCapacityTrial(*original, rows,
                        "pipeline-capacity.local-complete", "Original pipeline common row capacity",
                        [&] { (void)local_work(); (void)complete_work(); })) {
                    last_capacity_error = std::move(*rejected);
                    selected.reset();
                    continue;
                }
            } else {
                try {(void)local_work();(void)complete_work();}
                catch(const PhysicalMemoryCapacityExhausted& error){selected.reset();last_capacity_error=error.what();continue;}
            }
            selected_fixed=std::move(fixed);selected_segments=std::move(segments);
            selected_source_free=std::move(source_free);break;
        }
        if(!selected)
            throw PhysicalMemoryCapacityExhausted("No complete MoE pipeline graph fits: "+last_capacity_error);
        std::vector<ImmutableRowTableAdmissionRequest> requests;
        const auto build_table_requests=[&] {
            std::vector<std::vector<DevicePlanConfig>> groups;
            for(const auto &stage:selected_fixed)groups.push_back(stage.device_inputs);
            const auto upload=MemoryPlanner::immutableRowTableUploadBindings(profile,groups);
            const auto request=MemoryPlanner::immutableRowTableAdmissionRequest(profile,parent.runtime.ngram_table_policy,
                groups,upload,ImmutableRowTableHostPlacement::fromObservedNUMANode(parent.numa_node));
            if(request)requests.push_back(*request);
            for(const auto& [rank,rank_inputs]:selected_source_free) {
                std::vector<std::vector<DevicePlanConfig>> rank_groups;
                for (const auto &stage : rank_inputs.first)
                    rank_groups.push_back(stage.device_inputs);
                const auto bindings=MemoryPlanner::immutableRowTableUploadBindings(profile,rank_groups);
                const auto extra=MemoryPlanner::immutableRowTableAdmissionRequest(profile,parent.runtime.ngram_table_policy,
                    rank_groups,bindings,ImmutableRowTableHostPlacement::fromObservedNUMANode(compiled.at(rank).rankPlan().numa_node));
                if(extra)requests.push_back(*extra);
            }
        };
        // Table rejection is outside the row and replica searches. No earlier
        // physical authority exists, and this failure cannot choose fewer rows.
        std::optional<ImmutableRowTableAdmissionSendFrame> table_frame;
        if(cross_rank && original) {
            const auto ready=capacity_phase(0,"pipeline-capacity.final-table-frame",[&] {
                build_table_requests();
                table_frame=ImmutableRowTableAdmissionSendFrame::prepare(requests,parent.rank,&profile);
                return true;
            });
            if(!ready.succeeded())throw std::invalid_argument(ready.diagnostic("Original pipeline final table metadata"));
            requests=gatherOverlayImmutableTableRequests(*table_frame,original,profile);
        } else build_table_requests();
        // Track 70 Certified Q4_0_L2opt M=1 LMHead shadow screening: evaluate
        // post-mandatory headroom symmetrically across every terminal GPU
        // continuation participant owned by this PMA certificate (local PP,
        // rank-local live GPU PP, source-free multi-rank planning, and live
        // cross-rank CPU+GPU PP where all ranks share one aggregate plan).
        std::vector<DevicePlanConfig> shadow_devices;
        for (const auto &stage : selected_fixed)
            shadow_devices.insert(shadow_devices.end(), stage.device_inputs.begin(), stage.device_inputs.end());
        for (const auto &[rank, rank_inputs] : selected_source_free)
            for (const auto &stage : rank_inputs.first)
                shadow_devices.insert(shadow_devices.end(), stage.device_inputs.begin(), stage.device_inputs.end());
        if (cross_rank && original)
        {
            for (const auto &stage : canonical)
            {
                if (!stage.topology_.scope().has_lm_head)
                    continue;
                const auto &exec = stage.topology_.overlayExecution();
                if (!exec.ownsContinuationGraph())
                    continue;
                const auto cont = std::find_if(
                    exec.domains.begin(), exec.domains.end(),
                    [&](const auto &domain) { return domain.name == exec.base_model_domain; });
                if (cont == exec.domains.end())
                    continue;
                const int shards = std::max(1, static_cast<int>(cont->participants.size()));
                for (const auto &member : cont->participants)
                {
                    const DeviceId dev = member.address.toLocalDeviceId();
                    if (!member.world_rank_known || member.world_rank == parent.rank || !dev.is_gpu())
                        continue;
                    const auto *bom = selected->physicalPlan().find({member.world_rank, dev});
                    if (!bom)
                        continue;
                    DevicePlanConfig cfg;
                    cfg.device = dev;
                    cfg.world_rank = member.world_rank;
                    cfg.adoptDeviceResource(bom->resource());
                    cfg.execution_role = DeviceExecutionMemoryRole::ContinuationGraph;
                    cfg.first_layer = stage.topology_.scope().first_layer;
                    cfg.last_layer = stage.topology_.scope().last_layer - 1;
                    cfg.total_shards = shards;
                    shadow_devices.push_back(std::move(cfg));
                }
            }
        }
        // On ROCm wide TP (>= 4 shards, vocab_local < 96K, e.g. 4xMI50 N_local=62080),
        // the 1-launch wide-slab Q6_K Standard1Pass kernel (~223 us) already beats
        // 2-AllGather Q4_0 shadow screening (~203 us + SeedAllGather + Pass2 = ~250 us),
        // whereas Q8_0 (~268 -> ~202 us raw, -42 us/hop net) and narrower Q6_K shards
        // (TP <= 2 or vocab_local >= 96K) win decisively. Keep Standard1Pass on ROCm
        // wide-TP small-shard Q6_K to avoid regressing Q6_K PP models and save 85 MiB/GPU.
        auto shadow_req = buildLMHeadShadowAdmissionRequest(profile, shadow_devices);
        const bool rocm_wide_tp_small_q6k =
            shadow_req.eligible() && shadow_req.participants.size() >= 4u &&
            std::all_of(shadow_req.participants.begin(), shadow_req.participants.end(), [](const auto &p) {
                return p.native_codebook_id == kLMHeadShadowCodebookQ6_K &&
                       p.resource.device.type == DeviceType::ROCm &&
                       p.vocab_local < 96000;
            });
        if (rocm_wide_tp_small_q6k)
            shadow_req.participants.clear();
        auto capacities = selected->admit(
            requests,
            shadow_req.eligible() ? std::optional<LMHeadShadowAdmissionRequest>(shadow_req) : std::nullopt);
        const auto &declarations = cross_rank ? canonical : result.stages_;
        if (capacities.size() != declarations.size() || capacities.empty())
            throw std::logic_error("MoE pipeline finalization lost its exact stage count");
        result.admission_ = capacities.front().physical_memory_admission;
        if (!result.admission_)
            throw std::logic_error("MoE pipeline capacity did not publish one complete transaction");

        // A source-free projection retains each rank's exact BOM and runtime
        // geometry, while live admission exposes only the actual local stages.
        const auto publish_rank = [&](RankExecutionPlan &rank, std::vector<AdmittedMoEPipelineStage> &stages,
                                      auto &fixed, const auto &segments) {
            if (stages.empty() || stages.size() != fixed.size() || stages.size() != segments.size())
                throw std::logic_error("MoE pipeline admission omitted an original rank stage");
            const auto &placements = capacities.front().ngram_table_placements;
            const auto shadow_policy = capacities.front().lm_head_shadow_screen_policy;
            const auto table = std::find_if(placements.begin(), placements.end(),
                [&](const auto &placement) { return placement->worldRank() == rank.rank; });
            if (table != placements.end())
                rank.runtime.ngram_table_placement = *table;
            bool rank_owns_terminal_head = false;
            for (std::size_t index = 0; index < stages.size(); ++index)
            {
                auto &stage = stages[index];
                const auto found = std::find_if(declarations.begin(), declarations.end(),
                    [&](const auto &entry) { return entry.topology_.stageId() == stage.topology_.stageId(); });
                if (found == declarations.end())
                    throw std::logic_error("Pipeline capacity cannot project a foreign rank stage");
                auto capacity = capacities[static_cast<std::size_t>(found - declarations.begin())];
                auto &local = fixed[index];
                if (capacity.physical_memory_admission != result.admission_ ||
                    local.resident_graph_rows != fixed.front().resident_graph_rows || segments[index] != segments.front())
                    throw std::logic_error("MoE pipeline stages disagree on their aggregate admission or row envelope");
                if (table != placements.end())
                {
                    stage.rank_plan_.runtime.ngram_table_placement = *table;
                    for (auto &device : local.device_inputs)
                        if (device.world_rank == rank.rank)
                            device.ngram_table_placement = *table;
                }
                const bool stage_has_head = stage.topology_.scope().has_lm_head;
                rank_owns_terminal_head |= stage_has_head;
                stage.rank_plan_.runtime.lm_head_shadow_screen_policy =
                    stage_has_head ? shadow_policy : LMHeadShadowScreenPolicy::Standard1Pass;
                capacity.host_demand_memory = local.host_demand_memory;
                capacity.activation_batch_inventory = local.activation_batch_inventory;
                capacity.physical_gpu_lane_demand = local.physical_gpu_lane_demand;
                capacity.cpu_serial_expert_storage = MemoryPlanner::cpuSerialExpertStorageAdmissions(local.device_inputs);
                stage.rank_plan_.runtime.cpu_serial_expert_storage = capacity.cpu_serial_expert_storage;
                stage.capacity_ = std::make_shared<const MoEOverlayResolvedCapacityPlan>(std::move(capacity));
                stage.devices_ = std::move(local.device_inputs);
                stage.rank_plan_.runtime.retained_host_services = retainedHostServicesFromInputs(stage.devices_, rank.rank);
                stage.rank_plan_.runtime.resident_graph_rows = local.resident_graph_rows;
                stage.rank_plan_.runtime.moe_routed_prefill.overlay_segment_rows = segments[index];
            }
            rank.runtime.lm_head_shadow_screen_policy =
                rank_owns_terminal_head ? shadow_policy : LMHeadShadowScreenPolicy::Standard1Pass;
            rank.runtime.retained_host_services = stages.front().rank_plan_.runtime.retained_host_services;
            rank.runtime.resident_graph_rows = fixed.front().resident_graph_rows;
            rank.runtime.moe_routed_prefill.overlay_segment_rows = segments.front();
            std::vector<DevicePlanConfig> attention_inputs;
            for (auto &stage : stages)
            {
                if (stage.rank_plan_.runtime.retained_host_services != rank.runtime.retained_host_services)
                    throw std::logic_error("Pipeline stages lost their single original CPU service declaration session");
                stage.rank_plan_.runtime.attention_participants =
                    projectAdmittedQwenSparseAttentionPrograms(profile, stage.devices_, rank.rank);
                attention_inputs.insert(attention_inputs.end(), stage.devices_.begin(), stage.devices_.end());
            }
            rank.runtime.attention_participants =
                projectAdmittedQwenSparseAttentionPrograms(profile, attention_inputs, rank.rank);
        };

        publish_rank(result.rank_plan_, result.stages_, selected_fixed, selected_segments);
        if (planning_candidate)
        {
            for (int rank = 0; rank < inventory.world_size; ++rank)
            {
                if (rank == parent.rank)
                {
                    result.candidate_ranks_.push_back(result.rank_plan_);
                    continue;
                }
                auto rank_plan = compiled.at(rank).rankPlan();
                auto &stages = owned.at(rank);
                auto &fixed = selected_source_free.at(rank);
                publish_rank(rank_plan, stages, fixed.first, fixed.second);
                result.candidate_ranks_.push_back(std::move(rank_plan));
                result.stages_.insert(result.stages_.end(),
                    std::make_move_iterator(stages.begin()), std::make_move_iterator(stages.end()));
            }
        }
        return result;
    }
}

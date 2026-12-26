/**
 * @file MoEPipelineMemoryAdmission.h
 * @brief One metadata-to-PMA transaction for every physically local MoE pipeline stage.
 *
 * The topology compiler owns stage boundaries; the GGUF manifest owns routed
 * source geometry. This adapter composes their existing fixed and expert BOM
 * builders before publishing any result. It owns no allocator, live byte ledger,
 * GPU context, weight payload or mutable inference state. A serving policy only
 * retains the original already-created native source through its planning copies.
 * CPU serial storage declarations survive admission and runtime projection.
 *
 * Local and global pipeline stages share the original rank-owned prepared
 * source and PMA handoff. Global topology remains immutable metadata; remote
 * execution, activation transport and model-context reuse are not impersonated.
 */
#pragma once

#include "backends/NativeGraphObjectGeometry.h"
#include "collective/RankOrderedNativeResources.h"
#include "planning/MoEOverlayMemoryPlanInputs.h"
#include "planning/ResolvedRankOrchestration.h"

namespace llaminar2
{
    class ModelLoader;
    class PlanningAdmissionPreparation;
    class PlanningModelMetadata;
    class NativeContextPreparation;
    class IMPIContext;

    /** @brief Exact source-free evidence for a single compact rank of the candidate. */
    struct MoEPipelinePlanningRankBudget
    {
        RetainedHostServiceBudgetProjection host = RetainedHostServiceBudgetProjection::installed({});
        std::vector<PlanningNativeContextDeclaration> native_contexts;
        /** @brief Bound for the communicators that this rank will create, in total for each card. */
        std::vector<NativeCollectiveDeviceMemory> native_collective_memory;
    };

    /** @brief Frozen setup policy shared by discovery and live runner admission. */
    struct MoEPipelineMemoryPolicy
    {
        MoEOverlayPrefillMemoryPolicy prefill;
        MoEOverlayGPUWeightLoadCapacityInput gpu_weight_load;
        GraphSnapshotMemoryCapacity snapshot_capacity;
        std::size_t model_graph_topology_variant_count = 1;
        /** Retain the parent's sealed event-program source in every actual child lowering. */
        NativeOrderingEventBudgetProjection native_ordering_events=NativeOrderingEventBudgetProjection::installed();
        /** Same original rank evidence is shared by stage declarations before quota search. */
        RetainedHostServiceBudgetProjection retained_host_services=RetainedHostServiceBudgetProjection::installed({});
        /** @brief Exact serving source created after topology compilation; null only for source-free planning/CPU admission. */
        std::shared_ptr<NativeContextPreparation> native_context_preparation;
        /** @brief Original rank-local stage LocalTP cold peer-push resource quotes; empty in source-free planning. */
        std::vector<RankOrderedNativeResources> rank_ordered_resources;
        /** @brief Memory of the native collective library per card of this rank; the planner charges it once per card. */
        std::vector<NativeCollectiveDeviceMemory> native_collective_memory;
        /** Same original parent used for all-rank fixed contribution/candidate/final admission metadata. */
        std::shared_ptr<IMPIContext> original_parent;
        /** Original immutable birth declarations projected before stage quotas. */
        std::vector<PlanningNativeContextDeclaration> native_context_budgets;
        bool require_native_context_budgets=false;
        /** Execution-rank owner graph-adapter evidence when declarations are absent. */
        NativeGraphObjectGeometry native_graph_objects;
        /** @brief Per-search original source declarations only; never shares physical admission or quotas. */
        PlanningAdmissionPreparation *source_preparation=nullptr;
        /** @brief Compact-rank ordered budgets for source-free evaluation of the complete candidate. */
        std::vector<MoEPipelinePlanningRankBudget> candidate_rank_budgets;
    };

    /**
     * @brief One stage's immutable projection of the complete admission transaction.
     *
     * The normalized topology preserves automatic quota intent. Resolved quotas
     * are evidence in capacity(), and may be frozen for live setup only after
     * admission against the runtime's current physical observation.
     */
    class AdmittedMoEPipelineStage final
    {
    public:
        /** @return Exact scope, participants and requested expert policy. */
        const ResolvedMoEPipelineStage &topology() const noexcept { return topology_; }
        /** @return Child plan with the admitted graph and prefill row capacities. */
        const RankExecutionPlan &rankPlan() const noexcept { return rank_plan_; }
        /** @return Main and terminal-only predictor source identities. */
        const MoEOverlayInferenceGraphFamilyIdentity &graphFamily() const noexcept { return family_; }
        /** @return Exact migration storage and controller geometry. */
        const MoEOverlayCapacityAdmissionPolicy &storagePolicy() const noexcept { return storage_policy_; }
        /** @return Metadata-only projection directory retaining global layer indices. */
        const std::vector<MoEOverlayLayerWeightManifest> &weightManifest() const noexcept { return manifest_; }
        /** @return Fixed participant inputs; routed quotas belong to capacity(). */
        const std::vector<DevicePlanConfig> &devicePlans() const noexcept { return devices_; }
        /** @return Stage quotas retaining the same aggregate certificate as every sibling. */
        const std::shared_ptr<const MoEOverlayResolvedCapacityPlan> &capacity() const noexcept { return capacity_; }

    private:
        friend class AdmittedMoEPipelineMemory;
        /** @brief Only complete aggregate admission may publish this stage. */
        explicit AdmittedMoEPipelineStage(const ResolvedMoEPipelineStage &topology)
            : topology_(topology), rank_plan_(topology.rankPlan()) {}
        ResolvedMoEPipelineStage topology_;
        RankExecutionPlan rank_plan_;
        MoEOverlayInferenceGraphFamilyIdentity family_;
        MoEOverlayCapacityAdmissionPolicy storage_policy_;
        std::vector<MoEOverlayLayerWeightManifest> manifest_;
        std::vector<DevicePlanConfig> devices_;
        std::shared_ptr<const MoEOverlayResolvedCapacityPlan> capacity_;
    };

    /** @brief Complete rank-owned pipeline admission, never a list of independent admissions. */
    class AdmittedMoEPipelineMemory final
    {
    public:
        /**
         * @brief Admit all fixed owners and routed populations against one observation.
         * @param topology Exact compiler result retaining the authored local pipeline.
         * @param model Complete immutable model descriptor, including predictor metadata.
         * @param loader The same model's metadata loader; no payload bytes are read.
         * @param inventory Discovery or refreshed live observation, in topology rank space.
         * @param policy Explicit captured-prefill, upload and snapshot owner geometry.
         * @return Every stage and one shared physical certificate after complete admission.
         * @throws PhysicalMemoryCapacityExhausted when no declared graph shape fits.
         * @throws std::invalid_argument for invalid source, topology or capture policy.
         * @throws std::logic_error if the existing builders publish inconsistent owners.
         *
         * Only typed capacity exhaustion selects a smaller declared row bucket.
         * Malformed geometry never becomes a capacity rejection or changes topology.
         */
        static AdmittedMoEPipelineMemory admit(const ResolvedRankOrchestration &topology,
            const PlanningModelMetadata &model, const ModelLoader &loader,
            const ClusterInventory &inventory, const MoEPipelineMemoryPolicy &policy);

        /** @return Exact original global stage topology, absent for local PP. */
        const std::optional<GlobalPPTopology> &globalPipeline() const noexcept { return global_pipeline_; }
        /** @return Parent PP geometry with the jointly admitted row envelope. */
        const RankExecutionPlan &rankPlan() const noexcept { return rank_plan_; }
        /**
         * @brief Publish the complete admission-selected runtime geometry together.
         * @param runtime Current request runtime whose model/source authority has
         * already been matched to this admission by the prepared-plan owner.
         *
         * Rows, expert segments and the resolved native table placement form one
         * immutable setup decision. Preserve all active request policies: retained
         * MTP capacity permits different enabled/depth choices on later requests.
         * This operation neither allocates nor reopens any admission decision.
         * @throws std::logic_error Before mutation if publication would omit/replace an existing native source.
         */
        void publishRuntimeCapacity(RuntimeConfig &runtime) const;
        /** @return Complete original rank plan projections for automatic evaluation, when requested. */
        const std::vector<RankExecutionPlan> &candidateRankPlans() const noexcept { return candidate_ranks_; }
        /** @return Immutable ordered stages; source-free candidate results include every original rank. */
        const std::vector<AdmittedMoEPipelineStage> &stages() const noexcept { return stages_; }
        /** @return Sole aggregate admission behind every stage's quota evidence. */
        const std::shared_ptr<const PhysicalMemoryPlanAdmissionCertificate> &physicalAdmission() const noexcept
        { return admission_; }

    private:
        /** @brief Only admit() can return a fully sealed pipeline transaction. */
        explicit AdmittedMoEPipelineMemory(RankExecutionPlan parent) : rank_plan_(std::move(parent)) {}
        RankExecutionPlan rank_plan_;
        std::optional<GlobalPPTopology> global_pipeline_;
        std::vector<AdmittedMoEPipelineStage> stages_;
        std::vector<RankExecutionPlan> candidate_ranks_;
        std::shared_ptr<const PhysicalMemoryPlanAdmissionCertificate> admission_;
    };
}

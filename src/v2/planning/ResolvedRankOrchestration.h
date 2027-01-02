/**
 * @file ResolvedRankOrchestration.h
 * @brief One model-aware topology resolution boundary for planning and execution.
 *
 * The existing ExecutionPlanBuilder compiles participant/shard geometry. This
 * boundary composes it with the existing ExpertOverlay normalizer and role
 * resolver, so frontends cannot install a different topology from the runner.
 * It performs no discovery, MPI, weight loading, allocation, or memory admission.
 * A resolved topology is an input to PhysicalMemoryAuthority, not a reservation.
 *
 * Local and global pipeline stages share the original rank-owned prepared
 * source and PMA handoff. Global topology remains immutable metadata; remote
 * execution, activation transport and model-context reuse are not impersonated.
 */
#pragma once

#include "execution/global_pp/GlobalPPTopology.h"
#include "config/OrchestrationConfig.h"
#include "execution/mpi_orchestration/RankExecutionPlan.h"
#include "execution/moe/MoEExpertOverlayAuthorityPlan.h"
#include "execution/moe/MoEExpertOverlayExecutionPlan.h"
#include <optional>
#include <utility>
#include <vector>

namespace llaminar2
{
    class IExecutionPlanBuilder;
    class PlanningModelMetadata;
    struct ClusterInventory;
    class ResolvedRankOrchestration;
    struct ModelMemoryProfile;

    /**
     * @brief Resolve one measured local GPU model/domain policy from immutable planning inputs.
     * @param plan Topology already bound to original rank/device inventory.
     * @param model Validated model metadata from the original source.
     * @param inventory Existing cluster inventory for each original endpoint.
     * @param whole_model Whether this is the unsplit, GPU-only model graph.
     * @param requested_compute Authored compute policy before inventory resolution.
     * @return The measured QFN profile only when the complete original four-card contract holds.
     */
    LocalGPUExpertKernelPolicy selectLocalGPUExpertKernelPolicy(
        const MoERoutedExpertPlacementPlan &plan, const ModelMemoryProfile &model, const ClusterInventory &inventory,
        bool whole_model,
        RoutedExpertComputePolicy requested_compute = RoutedExpertComputePolicy::TensorSharded);

    /**
     * @brief Resolve the original intermediate partition once for planning and runtime.
     * @param plan Original bound expert domains and their numerical execution policies.
     * @param model Original routed Down source formats and widths.
     * @return Native K32 cuts for an exactly aligned CPU/GPU cohort, or the existing
     *         device-specific tiling policy for other admitted source geometries.
     */
    GPUExpertIntermediateTiling selectGPUExpertIntermediateTiling(
        const MoERoutedExpertPlacementPlan& plan, const ModelMemoryProfile& model);

    /**
     * @brief Immutable topology and BOM projection of one authored local PP stage.
     *
     * The parent remains the rank's execution plan. The child rank view supplies
     * owned layers and exact participants to memory planning; its missing global
     * edge roles describe a local pipeline boundary, never a fabricated MPI peer.
     * Only the production compiler can construct this metadata-only value.
     */
    class ResolvedMoEPipelineStage final
    {
    public:
        /** @return Original global stage ID; local PP uses its canonical ordered index. */
        [[nodiscard]] int stageId() const noexcept { return stage_id_; }
        /** @return Main-model interval and global embedding/output ownership. */
        [[nodiscard]] const FactoryPPStageConfig &scope() const noexcept { return scope_; }
        /** @return Stage-only normalized policy and expert domain declarations. */
        [[nodiscard]] const OrchestrationConfig &config() const noexcept { return config_; }
        /** @return Stage-owned memory-planning view inside the enclosing rank. */
        [[nodiscard]] const RankExecutionPlan &rankPlan() const noexcept { return rank_plan_; }
        /** @return Hardware-resolved expert role of this stage on the parent rank. */
        [[nodiscard]] const MoEExpertOverlayExecutionPlan &overlayExecution() const noexcept { return execution_; }

    private:
        friend class ResolvedRankOrchestration;
        /**
         * @brief Retain one compiler-authenticated scope and its exact projections.
         * @param scope Owned main interval and global component roles.
         * @param config Normalized child expert and serving policy.
         * @param rank_plan Child projection of the retained parent rank plan.
         * @param execution Bound child expert authority role on that rank.
         * @param stage_id Original canonical stage ID retained by the global/local pipeline.
         */
        ResolvedMoEPipelineStage(FactoryPPStageConfig scope, OrchestrationConfig config,
            RankExecutionPlan rank_plan, MoEExpertOverlayExecutionPlan execution, int stage_id)
            : stage_id_(stage_id), scope_(scope), config_(std::move(config)), rank_plan_(std::move(rank_plan)), execution_(std::move(execution)) {}
        int stage_id_ = -1;
        FactoryPPStageConfig scope_;
        OrchestrationConfig config_;
        RankExecutionPlan rank_plan_;
        MoEExpertOverlayExecutionPlan execution_;
    };

    /**
     * @brief Validated configuration and exact rank plan published as one result.
     *
     * Construction is private so a caller cannot publish a preliminary plan
     * with an unbound expert authority or a mismatched hardware MTP profile.
     * This type owns topology only; the existing runtime remains the owner of
     * mutable CPU/device state, events, prepared weights and physical bytes.
     */
    class ResolvedRankOrchestration final
    {
    public:
        /**
         * @brief Resolve model-aware placement through the production compiler.
         * @param requested User configuration, copied before normalization.
         * @param model Root-published real metadata or a device-free test descriptor.
         * @param inventory Exact immutable inventory for this rank namespace.
         * @param builder Canonical rank/shard compiler, also injectable by tests.
         * @param rank Rank in that inventory; negative or absent ranks are errors.
         * @param terminal_projection Ordinary diagnostic output demand, frozen before child projection.
         * @return Validated topology with no resources materialized.
         * @throws std::invalid_argument for invalid topology, inventory or policy.
         * @throws std::logic_error for an unimplemented explicit execution form.
         */
        [[nodiscard]] static ResolvedRankOrchestration resolve(
            const OrchestrationConfig &requested,
            const PlanningModelMetadata &model,
            const ClusterInventory &inventory,
            IExecutionPlanBuilder &builder,
            int rank,
            OrdinaryTerminalProjectionCapacity terminal_projection = {});

        /**
         * @brief Name the first reason why a placement cannot run the model's bound drafter.
         * @param config Explicit placement and serving policy.
         * @param model Metadata with a drafter pair.
         * @param world_size Execution ranks of the placement.
         * @param leader Observed devices of the rank that owns the dense layers.
         * @return nullopt if the drafter's method is implemented for the complete request.
         */
        [[nodiscard]] static std::optional<std::string> speculationUnsupported(
            const OrchestrationConfig &config, const PlanningModelMetadata &model, int world_size, const RankInventory &leader);

        /** @return Whether the request demands @p model's drafter, so that a placement without it is an error. */
        [[nodiscard]] static bool speculationRequired(const OrchestrationConfig &config, const PlanningModelMetadata &model);

        /** @brief What became of the model's drafter, for one log line or plan summary. */
        struct SpeculationNote
        {
            bool used;        ///< False if an available drafter was left out without a request to do so.
            std::string text; ///< Complete sentence without the model prefix.
        };
        /** @return The note, or nullopt without a drafter or with `--no-mtp`. */
        [[nodiscard]] const std::optional<SpeculationNote> &speculationNote() const noexcept { return speculation_note_; }

        /** @return Configuration after hardware/authority/MTP normalization. */
        [[nodiscard]] const OrchestrationConfig &config() const noexcept { return config_; }
        /** @return Exact continuation or expert-participant plan for this rank. */
        [[nodiscard]] const RankExecutionPlan &rankPlan() const noexcept { return rank_plan_; }
        /** @return Overlay roles when a model-owned overlay authority is installed. */
        [[nodiscard]] const std::optional<MoEExpertOverlayExecutionPlan> &overlayExecution() const noexcept
        { return overlay_execution_; }
        /** @return Explicit origin for passive diagnostics, never an execution decision. */
        [[nodiscard]] MoEExpertOverlayAuthorityPlanDisposition overlayOrigin() const noexcept
        { return overlay_origin_; }
        /** @return Original complete cross-rank topology, absent for rank-local PP. */
        [[nodiscard]] const std::optional<GlobalPPTopology> &globalPipeline() const noexcept
        { return global_pipeline_; }
        /** @return Ordered expert stages physically owned by this rank. */
        [[nodiscard]] const std::vector<ResolvedMoEPipelineStage> &pipelineStages() const noexcept
        { return pipeline_stages_; }

        /**
         * @brief Say why `serve` cannot answer requests on this placement, before any weight is loaded.
         *
         * Applies the rules of the loaded server (GPUServingSelection.h) to the resolved plan. Automatic planning does not
         * call it: one unservable proposal must not end the search.
         * @param model Metadata from which this placement was resolved.
         * @return Empty for every other command and for a placement that the server can use.
         */
        [[nodiscard]] std::string serveRefusal(const PlanningModelMetadata &model) const;

    private:
        /** @brief Only resolve() may seal a complete validated topology. */
        ResolvedRankOrchestration(
            OrchestrationConfig config, RankExecutionPlan rank_plan,
            std::optional<MoEExpertOverlayExecutionPlan> overlay_execution,
            MoEExpertOverlayAuthorityPlanDisposition origin);

        OrchestrationConfig config_;
        RankExecutionPlan rank_plan_;
        std::optional<MoEExpertOverlayExecutionPlan> overlay_execution_;
        MoEExpertOverlayAuthorityPlanDisposition overlay_origin_;
        std::vector<ResolvedMoEPipelineStage> pipeline_stages_;
        std::optional<GlobalPPTopology> global_pipeline_;
        std::optional<SpeculationNote> speculation_note_;
    };
}

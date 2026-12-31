/**
 * @file NamedDomainGraphBuilder.h
 * @brief Physical named-domain graph construction inside the ordinary lifecycle.
 *
 * This builder owns no request, snapshot, model-loading, or admission state.
 * OrchestrationRunner supplies its validated plan and admitted model context;
 * the result enters the same snapshot installation and serving preparation
 * phases as a rank-local graph. Cross-rank transport remains explicit in the
 * GlobalOrchestrator, never hidden inside a participant compute stage.
 *
 * Local and global pipeline stages share the original rank-owned prepared
 * source and PMA handoff. Global topology remains immutable metadata; remote
 * execution, activation transport and model-context reuse are not impersonated.
 */
#pragma once

#include "../mpi_orchestration/IExecutionPlanBuilder.h"
#include "../local_execution/orchestrators/IInferenceRunner.h"
#include <memory>
#include <span>
#include <unordered_map>

namespace llaminar2
{
    class ILocalTPContext;
    class ModelContext;
    class IMPIContext;
    class MoEOverlayPipelineStageBinding;

    /**
     * @brief Detect named pipeline ownership that crosses MPI ranks.
     * @param config Complete declarative topology, including stage owners.
     * @return Whether construction needs an explicit global graph.
     */
    bool requiresNamedDomainGlobalGraph(const OrchestrationConfig &config);

    /**
     * @brief Build physical stages after ordinary physical-memory admission.
     * @param config Validated declarative topology.
     * @param plan Canonical rank plan, including resolved runtime policy.
     * @param inventory Same hardware inventory used to build and admit the plan.
     * @param builder Topology authority used by ordinary planning.
     * @param model_ctx Already loaded, rank-owned model authority.
     * @param mpi_ctx Exact world context retained by the enclosing runner.
     * @param stage_bindings Every actual local expert stage, already jointly admitted; empty for dense models.
     * @param packed_cpu_serving_kv This rank's admitted serving pool, or null without one.
     * @return Global graph with participant-local stages and explicit transfers.
     * @throws std::invalid_argument for incomplete construction dependencies.
     * @throws std::runtime_error for invalid topology or stage construction.
     */
    std::unique_ptr<IInferenceRunner> buildNamedDomainGlobalGraph(
        const OrchestrationConfig &config,
        const RankExecutionPlan &plan,
        const ClusterInventory &inventory,
        IExecutionPlanBuilder &builder,
        const std::shared_ptr<ModelContext> &model_ctx,
        const std::shared_ptr<IMPIContext> &mpi_ctx,
        std::span<const std::shared_ptr<const MoEOverlayPipelineStageBinding>> stage_bindings = {},
        std::unordered_map<int, std::unique_ptr<ILocalTPContext>> *precreated_local_tp_contexts = nullptr,
        std::shared_ptr<const struct PagedKVInstancePlan> packed_cpu_serving_kv = nullptr);
}

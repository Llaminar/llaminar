/**
 * @file DeepSeekV4DSparkCPUColdExecutionRequirements.cpp
 * @brief Converge paired CPU graph, runtime workspace and native weight requirements before rank admission.
 */
#include "DeepSeekV4DSparkCPUColdExecutionRequirements.h"

#include "DeepSeekV4Config.h"
#include "loaders/ModelLoader.h"
#include "planning/MemoryPlanner.h"
#include "planning/PlanningModelMetadata.h"

namespace llaminar2::deepseek4
{
std::shared_ptr<const DSparkCPUColdExecutionRequirements> DSparkCPUColdExecutionRequirements::declare(
    ModelLoader &loader, const PlanningModelMetadata &target, PhysicalMemoryAllocatorIdentity participant,
    int contextLimit, int targetRows, DSparkCPUCompactEnvelope compact)
{
    target.requireOriginalDrafterPair(loader);
    const DeepSeekV4Config model(loader.getModel());
    if (participant.world_rank < 0 || !participant.device.is_cpu() || target.mainLayerCount() != model.layers())
        throw std::invalid_argument("DeepSeek-V4 DSpark requires the original whole CPU continuation and MPI rank");
    auto workspace = DSparkCPUWorkspacePlan::declare(loader, target.tensorIndex(), targetRows, participant.device, contextLimit);
    auto weights = DrafterPairedWeightRequirements::declare(loader, participant.device);
    DSparkCPUCanonicalStorage arena(weights.manifest(), model, participant.device, contextLimit,
        targetRows, compact.proposalSupport, compact.targetSupport);
    return std::shared_ptr<const DSparkCPUColdExecutionRequirements>(new DSparkCPUColdExecutionRequirements(
        participant, std::move(weights), std::move(workspace), std::move(arena)));
}

DSparkCPUColdExecutionRequirements::DSparkCPUColdExecutionRequirements(PhysicalMemoryAllocatorIdentity participant,
    DrafterPairedWeightRequirements weights, std::shared_ptr<const DSparkCPUWorkspacePlan> workspace, DSparkCPUCanonicalStorage arena)
    : participant_(participant), weights_(std::move(weights)), workspace_(std::move(workspace)), arena_(std::move(arena))
{}

void DSparkCPUColdExecutionRequirements::requireOriginal(const ModelMemoryProfile &profile, const DevicePlanConfig &input) const
{
    workspace_->requireOriginal(profile, input.device, input.max_seq_len);
    if (participant_ != PhysicalMemoryAllocatorIdentity{input.world_rank, input.device} ||
        input.execution_role != DeviceExecutionMemoryRole::ContinuationGraph || input.first_layer != 0 ||
        (input.last_layer >= 0 && input.last_layer != profile.mainLayerCount() - 1) ||
        !input.owns_embedding || input.ordinary_terminal_projection.hasExplicitRows() ||
        input.batch_size != 1 || input.total_shards != 1 || input.concurrent_workspace_owners != 1 ||
        input.cpu_serial_expert_storage || input.weight_residency.selectsRoutedExperts() ||
        input.routed_expert_compact_buffer_lifetime != RoutedExpertCompactBufferLifetime::PerLayerGraphOwned || input.mtp_enabled)
        throw std::invalid_argument("DeepSeek-V4 DSpark CPU cold plan does not match the original whole continuation");
}

PhysicalMemoryPlanBuilder DSparkCPUColdExecutionRequirements::extendColdPlan(const PhysicalMemoryPlan &admittedGraphBOM) const
{
    const auto *owner = admittedGraphBOM.find(participant_);
    if (!owner || owner->bytes(PhysicalMemoryOwner::ActivationArena) < arena_.activationBytes() ||
        owner->bytes(PhysicalMemoryOwner::ExecutionWorkspace) == 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark CPU graph contributions are missing from the rank BOM");
    return weights_.extendColdPlan(admittedGraphBOM, participant_, participant_);
}
} // namespace llaminar2::deepseek4

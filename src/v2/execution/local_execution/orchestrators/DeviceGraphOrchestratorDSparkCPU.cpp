/**
 * @file DeviceGraphOrchestratorDSparkCPU.cpp
 * @brief Bind and retire the original participant's exact paired CPU program.
 *
 * The device orchestrator owns the ordinary sequencer, graph arena and serial
 * workspace. The DSpark program borrows those roots and keeps only its own
 * draft weights and typed transaction operands alive.
 */
#include "DeviceGraphOrchestrator.h"

#include "loaders/ModelContext.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUColdExecutionRequirements.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUGeneration.h"
#include "models/deepseek4/DeepSeekV4Graph.h"

namespace llaminar2
{
void DeviceGraphOrchestrator::prepareDSparkCPUProgram()
{
    const auto &cold = dspark_cpu_cold_;
    auto *graph = dynamic_cast<DeepSeekV4Graph *>(graph_builder_.get());
    const auto model = std::dynamic_pointer_cast<ModelContext>(injected_model_ctx_);
    const auto *frozen = frozenWeightSet();
    const auto &pma = physical_memory_authority_;
    if (!cold || dspark_cpu_program_ || !graph || !model || !frozen || !preparedWeightStore() || !pma ||
        !mpi_ctx_ || mpi_ctx_->world_size() != 1 || !state_.isInitialized() || state_.batch_size != 1 ||
        !state_.device_id.is_cpu() || cold->participant() != PhysicalMemoryAllocatorIdentity{pma->worldRank(), state_.device_id} ||
        state_.max_seq_len != cold->arena().contextLimit() || state_.activation_seq_len < cold->workspace()->targetWidth() ||
        !arena_ || !arena_->usesPhysicalMemoryAuthority(*pma) || !state_.kv_cache ||
        forward_workspace_family_materialized_ || workspace_allocator_ || retainsMTPGraphCapacity(graph->config().mtp))
        throw std::invalid_argument("DeepSeek-V4 DSpark CPU preparation requires the original cold CPU continuation");
    const auto admitted = pma->admission();
    const auto *plan = admitted ? admitted->plan().find(cold->participant()) : nullptr;
    if (!plan || plan->bytes(PhysicalMemoryOwner::AdditionalModelWeights) != cold->weights().retainedBytes() ||
        plan->bytes(PhysicalMemoryOwner::ExecutionWorkspace) == 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark CPU factory has no original paired PMA certificate");
    setBuffers(state_.toModelBuffers());
    auto draft = std::make_shared<const deepseek4::DeepSeekV4DSparkPreparedSidecar>(
        deepseek4::DeepSeekV4DSparkPreparedSidecar::materializeCPU(model, cold->weights(), state_.device_id, pma));
    dspark_cpu_program_ = std::make_unique<deepseek4::DSparkCPUGeneration>(cold->arena(), *graph,
        *state_.kv_cache, *frozen, std::move(draft),
        deepseek4::DSparkDraftHeadPolicy{.topK = cold->arena().proposalSupport(), .topP = 1.f, .temperature = 1.f}, pma);
    // The original builder derives its full resident prefill envelope from
    // the admitted arena and joins it with the singleton decode declaration
    // and exact paired leaves. These cold declarations execute no model row.
    if (!materializeForwardGraphForShape(1, 1))
        throw std::runtime_error("DeepSeek-V4 DSpark CPU could not seal its original serial workspace family");
}

bool DeviceGraphOrchestrator::hasPreparedDSparkCPUProgram() const noexcept
{
    return dspark_cpu_program_ && forward_workspace_family_materialized_;
}

void DeviceGraphOrchestrator::resetDSparkCPURequest() noexcept
{
    if (dspark_cpu_program_) dspark_cpu_program_->reset();
}

void DeviceGraphOrchestrator::retireDSparkCPUProgram() noexcept
{
    if (!dspark_cpu_cold_) return;
    dspark_cpu_program_.reset();
    if (auto *graph = dynamic_cast<DeepSeekV4Graph *>(graph_builder_.get())) graph->retireCPUPairedPrefill();
}
} // namespace llaminar2

/**
 * @file DeviceGraphOrchestratorDSparkCUDA.cpp
 * @brief Bind and retire the original participant's exact paired CUDA program.
 *
 * The device orchestrator owns the ordinary sequencer, graph arena and serial
 * workspace. The DSpark program borrows those roots and keeps only its own
 * draft weights and typed transaction operands alive.
 */
#include "DeviceGraphOrchestrator.h"

#include "backends/GPUDeviceContextPool.h"
#include "loaders/ModelContext.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAColdRequirements.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAGeneration.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "utils/PerfStatsCollector.h"

namespace llaminar2
{
void DeviceGraphOrchestrator::prepareDSparkCUDAProgram()
{
    const auto &cold = dspark_cuda_cold_;
    auto *graph = dynamic_cast<DeepSeekV4Graph *>(graph_builder_.get());
    const auto model = std::dynamic_pointer_cast<ModelContext>(injected_model_ctx_);
    const auto *frozen = frozenWeightSet();
    const auto &pma = physical_memory_authority_;
    if (!cold || dspark_cuda_program_ || !graph || !model || !frozen || !preparedWeightStore() || !pma ||
        !mpi_ctx_ || mpi_ctx_->world_size() != 1 || !state_.isInitialized() || state_.batch_size != 1 ||
        !state_.device_id.is_gpu() || cold->participant() != PhysicalMemoryAllocatorIdentity{pma->worldRank(), state_.device_id} ||
        state_.max_seq_len != cold->weights().manifest().contextLimit() ||
        !arena_ || !arena_->usesPhysicalMemoryAuthority(*pma) || !state_.kv_cache ||
        forward_workspace_family_materialized_ || workspace_allocator_ || retainsMTPGraphCapacity(graph->config().mtp))
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA preparation requires the original cold CUDA continuation");
    const auto admitted = pma->admission();
    const auto *plan = admitted ? admitted->plan().find(cold->participant()) : nullptr;
    if (!plan || plan->bytes(PhysicalMemoryOwner::AdditionalModelWeights) != cold->weights().retainedBytes() ||
        plan->bytes(PhysicalMemoryOwner::ExecutionWorkspace) == 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA factory has no original paired PMA certificate");
    setBuffers(state_.toModelBuffers());
    auto permit = GPUDeviceContextPool::instance().retainExistingPreparedContext(state_.device_id, pma);
    auto sidecar = std::make_shared<const deepseek4::DeepSeekV4DSparkPreparedSidecar>(
        deepseek4::DeepSeekV4DSparkPreparedSidecar::materializeCUDA(model, cold->weights(), permit));
    dspark_cuda_program_ = std::make_unique<deepseek4::DeepSeekV4DSparkCUDAGeneration>(*cold, *graph,
        *state_.kv_cache, *frozen, std::move(sidecar),
        deepseek4::DSparkDraftHeadPolicy{.topK = cold->weights().manifest().block().vocab, .topP = 1.f, .temperature = 1.f}, pma);
    auto &worker = permit.worker();
    auto *backend = getBackendFor(state_.device_id);
    if (!backend) throw std::logic_error("DeepSeek-V4 DSpark CUDA has no owning backend");
    // Members are declared first so the serial workspace family covers them;
    // capture follows only after that family is sealed on the same stream.
    void *const stream = worker->defaultStream();
    dspark_cuda_program_->build(stream);
    if (!materializeForwardGraphForShape(1, 1))
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not seal its original serial workspace family");
    dspark_cuda_program_->prepare(executor_, *getDeviceContext(state_.device_id), *worker, stream, *backend);
}

bool DeviceGraphOrchestrator::hasPreparedDSparkCUDAProgram() const noexcept
{
    return dspark_cuda_program_ && forward_workspace_family_materialized_;
}

bool DeviceGraphOrchestrator::hasAdmittedDSparkCUDARequest() const noexcept
{
    return dspark_cuda_program_ && dspark_cuda_program_->hasAdmittedRequest();
}

deepseek4::DeepSeekV4DSparkCUDAGeneration &DeviceGraphOrchestrator::requireDSparkCUDAContinuation() const
{
    if (!hasPreparedDSparkCUDAProgram() || !workspace_allocator_ || state_.positions.size() != 1 ||
        state_.sequence_lengths.size() != 1 || state_.positions.front() <= 0)
        throw std::logic_error("DeepSeek-V4 DSpark CUDA requires its original completed prefill and sealed workspace");
    return *dspark_cuda_program_;
}

void DeviceGraphOrchestrator::admitDSparkCUDARequest(deepseek4::DSparkCUDAGenerationRequest request)
{
    requireDSparkCUDAContinuation().admit(std::move(request));
}

deepseek4::DSparkCUDAWindowResult DeviceGraphOrchestrator::decodeDSparkCUDAWindow(DecodeStepBudget budget)
{
    auto &program = requireDSparkCUDAContinuation();
    auto *context = getDeviceContext(state_.device_id);
    if (!context) throw std::logic_error("DeepSeek-V4 DSpark CUDA decode lost the original execution context");
    const auto result = program.decode(executor_, *context, state_.positions.front(), budget);
    state_.sequence_lengths.front() = state_.positions.front();
    PerfStatsCollector::addCounter("dspark", "native_cuda_publication_windows", 1.0, "decode");
    PerfStatsCollector::addCounter("dspark", "native_cuda_published_state_rows", result.committed, "decode");
    PerfStatsCollector::addCounter("dspark", "native_cuda_response_tokens", static_cast<double>(result.tokens.size()), "decode");
    PerfStatsCollector::addCounter("dspark", "native_cuda_transactions", result.transactions, "decode");
    PerfStatsCollector::addCounter("dspark", "native_cuda_draft_attempts", result.attempted, "decode");
    PerfStatsCollector::addCounter("dspark", "native_cuda_accepted_proposals", result.accepted, "decode");
    PerfStatsCollector::addCounter("dspark", "native_cuda_rejected_transactions", result.rejectedTransactions, "decode");
    PerfStatsCollector::addCounter("dspark", "native_cuda_verifier_rows", result.verifierRows, "decode");
    return result;
}

void DeviceGraphOrchestrator::resetDSparkCUDARequest() noexcept
{
    if (dspark_cuda_program_) dspark_cuda_program_->reset();
}

void DeviceGraphOrchestrator::retireDSparkCUDAProgram() noexcept
{
    if (!dspark_cuda_cold_) return;
    dspark_cuda_program_.reset();
    if (auto *graph = dynamic_cast<DeepSeekV4Graph *>(graph_builder_.get())) graph->retireCPUPairedPrefill();
}
} // namespace llaminar2

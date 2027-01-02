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
#include "kernels/KernelFactory.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "transfer/TransferEngine.h"
#include "loaders/ModelContext.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAColdRequirements.h"
#include "models/deepseek4/DeepSeekV4PreparedDrafter.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4GraphExtension.h"
#include "models/deepseek4/DeepSeekV4ServingRows.h"
#include "utils/PerfStatsCollector.h"

namespace llaminar2
{
void DeviceGraphOrchestrator::materializeClearedRoot(BufferId id, void *stream)
{
    auto *const backend = getBackendFor(state_.device_id);
    auto *const root = arena_->allocateDeviceStorage(id, state_.device_id) ? dynamic_cast<TensorBase *>(arena_->getTensor(id)) : nullptr;
    if (!backend || !root || !root->gpu_data_ptr() || !backend->memset(root->gpu_data_ptr(), 0, root->size_bytes(), state_.device_id.ordinal, stream))
        throw std::runtime_error(std::string("An admitted root of the arena could not be prepared: ") + arena_->bufferName(id));
    TransferEngine::publishDeviceWrite(root, state_.device_id, stream);
}

void DeviceGraphOrchestrator::materializeDeepSeekV4ServingRoots(void *stream)
{
    const auto &rows = deepseek4::graphExtensionOrDefault(graph_builder_->config()).serving_rows;
    if (!rows) throw std::logic_error("A serving session of DeepSeek-V4 has no memory for its rows");
    for (const auto &entry : rows->entries()) materializeClearedRoot(entry.id, stream);
    for (const auto id : graph_roots_) materializeClearedRoot(id, stream);
}

void DeviceGraphOrchestrator::prepareDSparkCUDAProgram()
{
    const auto &cold = dspark_cuda_cold_;
    auto *graph = dynamic_cast<DeepSeekV4Graph *>(graph_builder_.get());
    const auto model = std::dynamic_pointer_cast<ModelContext>(injected_model_ctx_);
    // A tensor-parallel member keeps its vocabulary shard for ordinary decode and a whole copy beside it.
    const auto *frozen = cold && cold->members() > 1 ? decode_replicated_dense_weight_set_.get() : frozenWeightSet();
    const auto &pma = physical_memory_authority_;
    if (!cold || dspark_cuda_sidecar_ || !graph || !model || !frozen || !preparedWeightStore() || !pma ||
        (cold->members() == 1 && (!mpi_ctx_ || mpi_ctx_->world_size() != 1)) || !state_.isInitialized() || state_.batch_size != 1 ||
        !state_.device_id.is_gpu() || cold->participant() != PhysicalMemoryAllocatorIdentity{pma->worldRank(), state_.device_id} ||
        state_.max_seq_len != cold->contextLimit() ||
        state_.activation_seq_len < cold->verifierWorkspace().geometry().maxRows ||
        !arena_ || !arena_->usesPhysicalMemoryAuthority(*pma) || !gpu_serving_ ||
        forward_workspace_family_materialized_ || workspace_allocator_ || retainsMTPGraphCapacity(graph->config().mtp))
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA preparation requires the original paged GPU serving session");
    const auto admitted = pma->admission();
    const auto *plan = admitted ? admitted->plan().find(cold->participant()) : nullptr;
    // A tensor-parallel member also keeps whole vocabulary tables under the same owner,
    // and single-card serving may also bill LMHead shadow weights under AdditionalModelWeights.
    const auto additional = plan ? plan->bytes(PhysicalMemoryOwner::AdditionalModelWeights) : 0;
    if (!plan || (cold->members() > 1 ? additional <= cold->weights().retainedBytes()
                                      : additional < cold->weights().retainedBytes()) ||
        plan->bytes(PhysicalMemoryOwner::ExecutionWorkspace) == 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA factory has no original paired PMA certificate");
    setBuffers(state_.toModelBuffers());
    // Materialize every admitted paired root on its accounted PMA lease before
    // any stage authenticates it; nothing is allocated after this point.
    for (const auto &entry : cold->activationEntries())
        if (!arena_->allocateDeviceStorage(entry.id, state_.device_id))
            throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not materialize admitted root " + entry.descriptor.name);
    auto permit = GPUDeviceContextPool::instance().retainExistingPreparedContext(state_.device_id, pma);
    auto sidecar = std::make_shared<const deepseek4::DeepSeekV4PreparedDrafter>(
        deepseek4::DeepSeekV4PreparedDrafter::materializeCUDA(model, cold->weights(), permit));
    auto &worker = permit.worker();
    auto *backend = getBackendFor(state_.device_id);
    if (!backend) throw std::logic_error("DeepSeek-V4 DSpark CUDA has no owning backend");
    void *const stream = worker->defaultStream();
    for (const auto &entry : cold->activationEntries()) materializeClearedRoot(entry.id, stream);
    dspark_cuda_sidecar_ = std::move(sidecar);
    graph->sealCUDAPrefillHCTape(dspark_cuda_sidecar_);
}

void DeviceGraphOrchestrator::retireDSparkCUDAProgram() noexcept
{
    if (!dspark_cuda_cold_) return;
    dspark_cuda_sidecar_.reset();
    if (auto *graph = dynamic_cast<DeepSeekV4Graph *>(graph_builder_.get())) graph->retireCPUPairedPrefill();
}
} // namespace llaminar2

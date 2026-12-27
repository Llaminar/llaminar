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
#include "models/deepseek4/DeepSeekV4DSparkCUDAGeneration.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4ServingRows.h"
#include "utils/PerfStatsCollector.h"

namespace llaminar2
{
namespace
{
/** Attention state in the arena. In a serving session it lies in the seats, but the stages still name these roots. */
constexpr std::array kStateBanks{BufferId::DSV4_RAW_RING, BufferId::DSV4_COMP_POOL, BufferId::DSV4_IDX_POOL, BufferId::DSV4_COMP_RING_KV,
    BufferId::DSV4_COMP_RING_SCORE, BufferId::DSV4_IDX_RING_KV, BufferId::DSV4_IDX_RING_SCORE};
/** The rows of a verifier and those of a session borrow them from ordinary decode. */
constexpr std::array kExpertRoots{BufferId::MOE_EXPERT_INDICES, BufferId::MOE_EXPERT_WEIGHTS, BufferId::MOE_COMBINED_OUTPUT, BufferId::MOE_SHARED_EXPERT_OUTPUT};
} // namespace

void DeviceGraphOrchestrator::materializeClearedRoot(BufferId id, void *stream)
{
    auto *const backend = getBackendFor(state_.device_id);
    auto *const root = arena_->allocateDeviceStorage(id, state_.device_id) ? dynamic_cast<TensorBase *>(arena_->getTensor(id)) : nullptr;
    if (!backend || !root || !root->gpu_data_ptr() || !backend->memset(root->gpu_data_ptr(), 0, root->size_bytes(), state_.device_id.ordinal, stream))
        throw std::runtime_error(std::string("An admitted root of the arena could not be prepared: ") + bufferIdName(id));
    TransferEngine::publishDeviceWrite(root, state_.device_id, stream);
}

void DeviceGraphOrchestrator::materializeDeepSeekV4ServingRoots(void *stream)
{
    const auto &rows = graph_builder_->config().deepseek_v4_serving_rows;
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
    const bool serving = static_cast<bool>(gpu_serving_);
    if (!cold || dspark_cuda_program_ || dspark_cuda_sidecar_ || !graph || !model || !frozen || !preparedWeightStore() || !pma ||
        (cold->members() == 1 && (!mpi_ctx_ || mpi_ctx_->world_size() != 1)) || !state_.isInitialized() || state_.batch_size != 1 ||
        !state_.device_id.is_gpu() || cold->participant() != PhysicalMemoryAllocatorIdentity{pma->worldRank(), state_.device_id} ||
        state_.max_seq_len != cold->contextLimit() ||
        state_.activation_seq_len < cold->verifierWorkspace().geometry().maxRows ||
        !arena_ || !arena_->usesPhysicalMemoryAuthority(*pma) || (!serving && !state_.kv_cache) || cold->serving() != serving ||
        forward_workspace_family_materialized_ || workspace_allocator_ || retainsMTPGraphCapacity(graph->config().mtp))
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA preparation requires the original cold CUDA continuation");
    const auto admitted = pma->admission();
    const auto *plan = admitted ? admitted->plan().find(cold->participant()) : nullptr;
    // A tensor-parallel member also keeps whole vocabulary tables under the same owner.
    const auto additional = plan ? plan->bytes(PhysicalMemoryOwner::AdditionalModelWeights) : 0;
    if (!plan || (cold->members() > 1 ? additional <= cold->weights().retainedBytes()
                                      : additional != cold->weights().retainedBytes()) ||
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
    if (serving)
    {
        for (const auto &entry : cold->activationEntries()) materializeClearedRoot(entry.id, stream);
        dspark_cuda_sidecar_ = std::move(sidecar);
        graph->sealCUDAPrefillHCTape(dspark_cuda_sidecar_);
        return;
    }
    // The exact verifier borrows the ordinary MoE scratch roots (serial family).
    for (const auto id : kExpertRoots)
        if (!arena_->allocateDeviceStorage(id, state_.device_id))
            throw std::runtime_error(std::string("DeepSeek-V4 DSpark CUDA could not materialize ordinary root ") + bufferIdName(id));
    dspark_cuda_program_ = std::make_unique<deepseek4::DeepSeekV4DSparkCUDAGeneration>(*cold, *graph,
        *state_.kv_cache, *frozen, std::move(sidecar),
        deepseek4::DSparkDraftHeadPolicy{.topK = cold->weights().manifest().block().vocab, .topP = 1.f, .temperature = 1.f}, pma);
    // Members are declared first so the serial workspace family covers them;
    // capture follows only after that family is sealed on the same stream.
    // Publish a defined initial image of every paired root on the original
    // stream: retained capture admits only globally valid input bytes.
    {
        for (const auto &entry : cold->activationEntries()) materializeClearedRoot(entry.id, stream);
        // The exact target leaves read the original cache banks before the first
        // request prefill writes them; publish their empty image the same way.
        std::vector<BufferId> borrowed(kStateBanks.begin(), kStateBanks.end());
        // Learned NextN has no residual tape of its own: its context stage reads the target's final trunk.
        if (cold->weights().manifest().method() == DrafterMethod::LearnedNextN) borrowed.push_back(BufferId::HIDDEN_STATE);
        for (const auto id : borrowed)
            if (arena_->isRegistered(id)) materializeClearedRoot(id, stream);
    }
    // The member graphs are declared with the ordinary serving graphs, after every overlay service is installed.
}

void DeviceGraphOrchestrator::captureDSparkCUDAProgram()
{
    if (!dspark_cuda_program_ || dspark_cuda_program_->captured()) return;
    if (!forward_workspace_family_materialized_ || !workspace_allocator_)
        throw std::logic_error("DeepSeek-V4 DSpark CUDA capture requires the sealed serial workspace family");
    auto permit = GPUDeviceContextPool::instance().retainExistingPreparedContext(state_.device_id, physical_memory_authority_);
    auto &worker = permit.worker();
    auto *backend = getBackendFor(state_.device_id);
    auto *context = getDeviceContext(state_.device_id);
    if (!backend || !context) throw std::logic_error("DeepSeek-V4 DSpark CUDA has no owning backend or context");
    if (dspark_cuda_cold_->members() > 1) dspark_cuda_target_host_ = makeDSparkCUDATargetHost();
    dspark_cuda_program_->prepare(executor_, *context, *worker, worker->defaultStream(), *backend, dspark_cuda_target_host_.get());
}

bool DeviceGraphOrchestrator::hasPreparedDSparkCUDAProgram() const noexcept
{
    return dspark_cuda_program_ && forward_workspace_family_materialized_ && dspark_cuda_program_->captured();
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
    auto &program = requireDSparkCUDAContinuation();
    auto permit = GPUDeviceContextPool::instance().retainExistingPreparedContext(state_.device_id, physical_memory_authority_);
    program.admit(std::move(request), *permit.worker());
}

deepseek4::DSparkCUDAWindowResult DeviceGraphOrchestrator::decodeDSparkCUDAWindow(DecodeStepBudget budget)
{
    auto &program = requireDSparkCUDAContinuation();
    auto *context = getDeviceContext(state_.device_id);
    if (!context) throw std::logic_error("DeepSeek-V4 DSpark CUDA decode lost the original execution context");
    // Every target forward acquires the expert placement itself, so the release of the forward before this window
    // must come first. Without one, for example after a complete prefix hit, there is nothing to join.
    if (moe_overlay_epoch_execution_binding_ && moe_overlay_epoch_lease_lifecycle_->load() != MoEOverlayEpochLeaseState::Idle)
    {
        auto *const worker = getWorkerGPUContext(state_.device_id);
        if (!worker || !prepareMoEOverlayEpochForInternalParent(worker->defaultStream(), "speculative_window"))
            throw std::runtime_error("DeepSeek-V4 speculative window could not join the previous expert placement release");
    }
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
    // The retained executables of the target widths borrow the program's graphs.
    dspark_cuda_target_host_.reset();
    dspark_cuda_program_.reset();
    dspark_cuda_sidecar_.reset();
    if (auto *graph = dynamic_cast<DeepSeekV4Graph *>(graph_builder_.get())) graph->retireCPUPairedPrefill();
}
} // namespace llaminar2

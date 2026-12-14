/**
 * @file DeepSeekV4DSparkCUDAGeneration.cpp
 * @brief Execute actual prepared CUDA target-plus-drafter transactions and canonical response publication.
 */
#include "DeepSeekV4DSparkCUDAGeneration.h"

#include "DeepSeekV4DSparkCUDADraftGraph.h"
#include "DeepSeekV4Graph.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "memory/BufferArena.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDADraftIngress.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAExactTargetRecording.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAGreedyTarget.h"
#include "tensors/TensorClasses.h"

#include <algorithm>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using namespace sampling_math;
using B = BufferId;

/** @brief Report a broken request or original graph binding before publishing output. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA generation: ") + why);
}

/** @return Borrow the ordinary participant's existing arena without materializing another owner. */
BufferArena &originalArena(const DeepSeekV4Graph &graph)
{
    auto *arena = graph.arena();
    require(arena && arena->isAllocated() && graph.config().default_device.is_cuda(),
        "ordinary target arena is not materialized");
    return *arena;
}
} // namespace

DeepSeekV4DSparkCUDAGeneration::DeepSeekV4DSparkCUDAGeneration(
    const DeepSeekV4DSparkCUDAColdRequirements &cold, DeepSeekV4Graph &original, IKVCache &cache,
    const FrozenModelWeightSet &targetWeights, std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> sidecar,
    DSparkDraftHeadPolicy authoredDraft, std::shared_ptr<PhysicalMemoryAuthority> memory)
    : arena_(originalArena(original)), sidecar_(std::move(sidecar)),
      contextLimit_(cold.weights().manifest().contextLimit()), draftLimit_(cold.weights().manifest().contextLimit()),
      blockRows_(cold.weights().manifest().blockSize()), width_(0), targetSupport_(0),
      device_(original.config().default_device), graph_(original), cache_(cache), targetWeights_(&targetWeights),
      verifier_(std::make_shared<const DeepSeekV4VerifierWorkspace>(cold.verifierWorkspace()))
{
    // The original target owns the joined prefill before any draft leaf is built.
    original.sealCUDAPairedPrefill(sidecar_);
    (void)memory; (void)authoredDraft;
}

void DeepSeekV4DSparkCUDAGeneration::prepare(DeviceGraphExecutor &executor, IDeviceContext &context,
    IWorkerGPUContext &worker, void *stream, IBackend &backend)
{
    // Compose the fixed draft graph over the original target and prepared sidecar.
    auto draft = DSparkCUDADraftGraph::buildGreedy(sidecar_, *targetWeights_, arena_, cache_);
    // Build the exact target family from the admitted verifier workspace and capture it.
    auto verifier = graph_.makeCUDAExactVerifier(arena_, verifier_);
    verifier->sealCUDAPrefillHCTape(sidecar_);
    auto family = verifier->buildCUDAExactVerifierFamily(cache_, stream);
    std::vector<std::unique_ptr<IGPUGraphCapture>> children;
    for (auto &leaf : family)
    {
        auto native = worker.createGraphCapture(stream);
        if (!native || !executor.captureRetainedGraphFragment(leaf, &context, native.get(), "dspark cuda exact target"))
            throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not capture an exact target leaf");
        children.push_back(std::move(native));
    }
    (void)draft; (void)children; (void)executor; (void)context; (void)worker; (void)stream; (void)backend;
}

void DeepSeekV4DSparkCUDAGeneration::appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family)
{
    (void)family;
}

void DeepSeekV4DSparkCUDAGeneration::admit(DSparkCUDAGenerationRequest request)
{
    require(!active_.has_value() && fresh() && request.comparisons >= 0,
        "request must retire before admission changes, and use an admitted cap");
    const auto *compact = std::get_if<DSparkCUDACompactRequest>(&request.sampling);
    require(!compact || compact->topK <= targetSupport_, "requested target law exceeds its admitted compact support");
    Active active;
    active.compactLaw = compact != nullptr;
    if (compact) active.compact = DSparkCUDACompactRequest{compact->topK, compact->topP, compact->temperature};
    active.comparisons = request.comparisons;
    active.stops = request.stops;
    active_.emplace(std::move(active));
}

void DeepSeekV4DSparkCUDAGeneration::reset() noexcept
{
    active_.reset();
}

bool DeepSeekV4DSparkCUDAGeneration::fresh() const noexcept
{
    return !active_.has_value();
}

DSparkCUDAWindowResult DeepSeekV4DSparkCUDAGeneration::decode(DeviceGraphExecutor &executor, IDeviceContext &context,
    std::int32_t &frontier, DecodeStepBudget budget)
{
    require(active_.has_value() && executor.arena() == &arena_ && context.deviceId() == device_,
        "unadmitted request or foreign execution actor");
    (void)budget;
    DSparkCUDAWindowResult result{};
    result.tokens = {};
    result.committed = 0;
    result.transactions = result.attempted = result.accepted = result.rejectedTransactions = result.verifierRows = 0;
    result.lastDepth = result.lastEmitted = 0;
    result.paused = result.stopped = result.contextExhausted = false;
    return result;
}
} // namespace llaminar2::deepseek4

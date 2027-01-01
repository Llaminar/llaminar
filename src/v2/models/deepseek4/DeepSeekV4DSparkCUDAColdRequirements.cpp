/**
 * @file DeepSeekV4DSparkCUDAColdRequirements.cpp
 * @brief Converge paired CUDA graph, runtime workspace and native weight requirements before rank admission.
 */
#include "DeepSeekV4DSparkCUDAColdRequirements.h"

#include "DeepSeekV4BufferLayout.h"
#include "DeepSeekV4Config.h"
#include "DeepSeekV4DSparkCUDACommittedContext.h"
#include "DeepSeekV4DSparkCUDADraftGraph.h"
#include "DeepSeekV4DSparkCUDADraftLayer.h"
#include "DeepSeekV4DrafterHalfLoad.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "DeepSeekV4DSparkCUDAQKVWave.h"
#include "DeepSeekV4DSparkCUDADraftPost.h"
#include "DeepSeekV4DSparkCUDAMarkovStage.h"
#include "DeepSeekV4Graph.h"
#include "DeepSeekV4TensorParallelGeometry.h"
#include "DeepSeekV4NextNCUDAGraph.h"
#include "kernels/cuda/gemm/CUDAFloatingPointGemmWorkspaceContract.h"
#include "kernels/common/EmbeddingWorkspaceContract.h"
#include "kernels/common/SamplingMath.h"
#include "kernels/common/ServingStepRules.h"
#include "execution/mtp/MTPGraphOwnerPlan.h"
#include "loaders/ModelLoader.h"
#include "planning/MemoryPlanner.h"
#include "planning/PlanningModelMetadata.h"

#include <algorithm>
#include <array>
#include <optional>
#include <tuple>

namespace llaminar2
{
namespace deepseek4
{
std::shared_ptr<const DeepSeekV4DSparkCUDAColdRequirements> DeepSeekV4DSparkCUDAColdRequirements::declare(
    ModelLoader &loader, const PlanningModelMetadata &target, PhysicalMemoryAllocatorIdentity participant,
    int contextLimit, int targetRows, DSparkCUDACompactEnvelope compact, DSparkVerificationDepthMode depth, int members,
    DeepSeekV4VerifierRows rows, int member)
{
    target.requireOriginalDrafterPair(loader);
    const DeepSeekV4Config model(loader.getModel());
    if (participant.world_rank < 0 || !participant.device.is_cuda() || target.mainLayerCount() != model.layers())
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA requires the original whole CUDA continuation and MPI rank");
    const auto &manifest = *loader.drafterManifest();
    if (contextLimit <= 0 || contextLimit > manifest.contextLimit() || targetRows <= 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA context or retained width exceeds the authenticated pair");

    const auto partition = DeepSeekV4TensorParallelGeometry::partition(DeepSeekV4MemoryGeometry::fromConfig(model), members);
    const int heads = partition.shard(0).head_count;
    for (int member = 1; member < members; ++member)
        if (partition.shard(member).head_count != heads)
            throw std::invalid_argument("DeepSeek-V4 speculation requires equal attention shards on every tensor-parallel member");

    std::vector<GraphArenaStorageEntry> activations;
    const auto append = [&](const auto &inventory) {
        for (const auto &entry : inventory)
            if (std::none_of(activations.begin(), activations.end(),
                    [&](const GraphArenaStorageEntry &other) { return other.id == entry.id; }))
                activations.push_back(entry);
    };
    const bool nextn = manifest.method() == DrafterMethod::LearnedNextN;
    std::optional<unsigned> half;
    bool splitLayer = false;
#ifdef HAVE_CUDA
    if (members == 2 && rows == DeepSeekV4VerifierRows::DecodeRows)
    {
        const auto &hardware = cudaHardwareMetadata().at(participant.device.ordinal);
        if (DSparkCUDADraftLayer::admits(manifest) && decode_flow::admitsDevice(hardware.sm_major, hardware.sm_minor, hardware.sm_count))
        {
            half = static_cast<unsigned>(member);
            splitLayer = true;
        }
        else if (!nextn && hasDrafterExpertHalves(manifest))
        {
            half = static_cast<unsigned>(member);
        }
    }
#endif
    // Exact target verification shares the original target geometry and retained width.
    const DeepSeekV4VerifierWorkspace verifier(
        deepSeekV4ArchiveGeometry(model, contextLimit),
        DeepSeekV4VerifierWorkspaceGeometry{participant.device, targetRows, heads, model.headDim(),
            model.indexerTopK(), rows == DeepSeekV4VerifierRows::DecodeRows});
    const int maxDraftRequests = (!nextn && (splitLayer || members == 1))
        ? std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(manifest.blockSize())))
        : 1;
    const int maxDraftProposals = std::clamp(targetRows - 1, 1, manifest.blockSize());
    // In paged GPU serving, DeepSeekV4ServingRows owns the decode verifier workspace & local logits,
    // GPUServingRegionBank owns per-seat drafter rings, and the serving window owns anchor/proposals.
    if (nextn)
    {
        append(std::array{DSparkCUDACommittedContext::declareRing(manifest, participant.device)});
        append(NextNCUDAGraph::declareActivations(manifest, participant.device, std::max(1, targetRows - 1)));
    }
    else
    {
        // Only the HC tape and transient draft-graph activations live on this arena.
        append(std::array{DeepSeekV4Graph::declareCUDAPrefillHCTape(manifest, participant.device)});
        append(DSparkCUDADraftGraph::declareActivations(manifest, participant.device, compact.proposalSupport, maxDraftRequests, splitLayer ? members : 1,
            splitLayer ? maxDraftProposals : manifest.blockSize()));
    }

    std::size_t activationBytes = 0;
    for (const auto &entry : activations) activationBytes += entry.descriptor.sizeBytes();

    // One serial workspace family covers the draft waves, context projection and Markov head.
    std::vector<WorkspaceRequirements> participants;
    for (std::size_t layer = 0; layer < manifest.stages(); ++layer)
    {
        if (splitLayer)
        {
            participants.push_back(DSparkCUDADraftLayer::quoteWorkspace(manifest, layer, maxDraftRequests));
            continue;
        }
        participants.push_back(DSparkCUDAQKVWave::quoteWorkspace(manifest, layer, maxDraftRequests));
        participants.push_back(DSparkCUDADraftPost::quoteWorkspace(manifest, layer, half.has_value(), maxDraftRequests));
    }
    participants.push_back(cuda::floating_gemm_workspace::projectionRequirements(manifest.blockSize() * maxDraftRequests, manifest.block().vocab));
    if (nextn)
    {
        participants.push_back(NextNCUDAGraph::quoteJointWorkspace(manifest, participant.device));
        participants.push_back(NextNCUDAGraph::quoteContextWorkspace(manifest, participant.device));
        if (splitLayer) participants.push_back(NextNCUDAGraph::quoteSplitHeadWorkspace(manifest, members));
        if (splitLayer) participants.push_back(NextNCUDAGraph::quoteStepEntryWorkspace(manifest, members));
    }
    else
    {
        participants.push_back(DSparkCUDAMarkovStage::quoteWorkspace(manifest, splitLayer ? members : 1, maxDraftRequests));
        if (!splitLayer && !half.has_value())
            participants.push_back(DSparkCUDADraftGraph::quoteMegaWorkspace(manifest, maxDraftRequests));
        participants.push_back(DSparkCUDACommittedContext::quoteWorkspace(manifest, participant.device, contextLimit));
    }
    participants.push_back(embedding_workspace::requirements({.graph_rows = manifest.blockSize() * maxDraftRequests}));
    const auto workspace = DeviceWorkspaceManager::planSerialFamily(participants);
    if (!workspace.valid())
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA workspace family: " + workspace.error);

    auto weights = DrafterPairedWeightRequirements::declare(loader, participant.device, half);
    return std::shared_ptr<const DeepSeekV4DSparkCUDAColdRequirements>(new DeepSeekV4DSparkCUDAColdRequirements(
        participant, std::move(weights), std::move(activations), activationBytes, std::move(workspace), std::move(verifier), contextLimit, depth, members));
}

DeepSeekV4DSparkCUDAColdRequirements::DeepSeekV4DSparkCUDAColdRequirements(
    PhysicalMemoryAllocatorIdentity participant, DrafterPairedWeightRequirements weights,
    std::vector<GraphArenaStorageEntry> activations, std::size_t activationBytes,
    llaminar2::SerialWorkspaceFamilyPlan workspace, DeepSeekV4VerifierWorkspace verifier, int contextLimit,
    DSparkVerificationDepthMode depth, int members)
    : participant_(participant), weights_(std::move(weights)), activations_(std::move(activations)),
      activation_bytes_(activationBytes), workspace_(std::move(workspace)), verifier_(std::move(verifier)),
      context_limit_(contextLimit), depth_(depth), members_(members)
{}

void DeepSeekV4DSparkCUDAColdRequirements::requireOriginal(const ModelMemoryProfile &profile,
    const DevicePlanConfig &input) const
{
    // One device owns its compact buffers per layer. A tensor-parallel shard has none, or one serial family beside CPU experts.
    using Lifetime = RoutedExpertCompactBufferLifetime;
    const auto lifetime = input.routed_expert_compact_buffer_lifetime;
    const bool originalLifetime = members_ == 1 ? lifetime == Lifetime::PerLayerGraphOwned
        : lifetime == Lifetime::NoCompactEndpoint || lifetime == Lifetime::SerialFamilyPerParticipant;
    if (participant_ != PhysicalMemoryAllocatorIdentity{input.world_rank, input.device} ||
        input.execution_role != DeviceExecutionMemoryRole::ContinuationGraph || input.first_layer != 0 ||
        (input.last_layer >= 0 && input.last_layer != profile.mainLayerCount() - 1) ||
        !input.owns_embedding || input.ordinary_terminal_projection.hasExplicitRows() ||
        input.batch_size != 1 || input.total_shards != members_ || input.concurrent_workspace_owners != 1 ||
        input.cpu_serial_expert_storage || input.weight_residency.selectsRoutedExperts() != (members_ > 1) ||
        !originalLifetime || (weights_.half() && static_cast<int>(*weights_.half()) != input.shard_index) ||
        input.mtp_enabled || !input.gpu_serving_request.has_value())
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA cold plan does not match the original continuation or its tensor-parallel share");
}

PhysicalMemoryPlanBuilder DeepSeekV4DSparkCUDAColdRequirements::extendColdPlan(
    const PhysicalMemoryPlan &admittedGraphBOM) const
{
    const auto *owner = admittedGraphBOM.find(participant_);
    if (!owner || owner->bytes(PhysicalMemoryOwner::ActivationArena) < activation_bytes_ ||
        owner->bytes(PhysicalMemoryOwner::ExecutionWorkspace) == 0)
        throw std::invalid_argument("DeepSeek-V4 DSpark CUDA graph contributions are missing from the rank BOM");
    const auto host = PhysicalMemoryAllocatorIdentity{participant_.world_rank, DeviceId::cpu()};
    PhysicalMemoryPlanBuilder builder = weights_.extendColdPlan(admittedGraphBOM, participant_, host,
        members_ > 1 ? DrafterVocabularyTables::MirroredBesideShard : DrafterVocabularyTables::TargetOwned);
    // In paged GPU serving, the main model and DSpark draft graphs share one serial DeviceWorkspaceManager family:
    // SerialGraphFamily buffers (planes, launch banks) add to the family, whereas ParticipantExecution transient
    // scratch overlays with the main model's transient execution workspace.
    std::size_t addedWorkspace = workspace_.totalPhysicalBytes();
    {
        std::size_t serialBytes = 0;
        for (const auto &placement : workspace_.placements)
        {
            if (placement.descriptor.content_lifetime == WorkspaceContentLifetime::SerialGraphFamily)
            {
                const std::size_t align = std::max<std::size_t>(256u, placement.descriptor.alignment);
                serialBytes += ((placement.descriptor.size_bytes + align - 1u) / align) * align;
            }
        }
        const std::size_t transientBytes = workspace_.totalPhysicalBytes() > serialBytes
            ? workspace_.totalPhysicalBytes() - serialBytes : 0u;
        if (owner->bytes(PhysicalMemoryOwner::ExecutionWorkspace) >= transientBytes * 2u)
            addedWorkspace = serialBytes;
    }
    builder.add(owner->resource(), PhysicalMemoryOwner::ExecutionWorkspace, addedWorkspace);
    return builder;
}
} // namespace deepseek4
} // namespace llaminar2

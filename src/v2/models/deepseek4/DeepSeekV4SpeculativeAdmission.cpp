/**
 * @file DeepSeekV4SpeculativeAdmission.cpp
 * @brief Backend selection of the drafter's cold memory declaration.
 */
#include "DeepSeekV4SpeculativeAdmission.h"

#include "DeepSeekV4DSparkCPUColdExecutionRequirements.h"
#include "DeepSeekV4DSparkCUDAColdRequirements.h"
#include "DeepSeekV4SpeculativePlan.h"
#include "loaders/ModelLoader.h"
#include "planning/MemoryPlanner.h"
#include "planning/PlanningModelMetadata.h"

#include <algorithm>
#include <stdexcept>

namespace llaminar2::deepseek4
{
void declareSpeculativeMemory(ModelLoader &loader, const PlanningModelMetadata &target, const SpeculativePlan &plan,
    int targetSupport, DevicePlanConfig &participant, int members)
{
    if (participant.dspark_cpu || participant.dspark_cuda)
        throw std::logic_error("DeepSeek-V4 speculation declared its memory twice");
    const int vocab = target.memoryProfile().vocab_size;
    const PhysicalMemoryAllocatorIdentity owner{participant.world_rank, participant.device};
    const int proposals = std::min(5, vocab), support = std::clamp(targetSupport, 1, vocab);
    if (members < 1 || (participant.device.is_cpu() && members != 1))
        throw std::invalid_argument("DeepSeek-V4 speculation is not tensor parallel on CPU");
    if (participant.device.is_cpu())
        participant.dspark_cpu = DSparkCPUColdExecutionRequirements::declare(loader, target, owner, plan.contextLimit(),
            plan.retainedRows(), {.proposalSupport = proposals, .targetSupport = support});
    else
        participant.dspark_cuda = DeepSeekV4DSparkCUDAColdRequirements::declare(loader, target, owner, plan.contextLimit(),
            plan.retainedRows(), {.proposalSupport = proposals, .targetSupport = support},
            plan.depthPolicy() == SpeculativeDepthPolicy::ConfidenceCost
                ? DSparkVerificationDepthMode::ConfidenceCost : DSparkVerificationDepthMode::Fixed, members,
            // In the arithmetic family of the decode dataflow the verifier rows are ordinary decode rows (DeepSeekV4VerifierUndo.h).
            requiresGroupedRoutedPrefillWorkspace(participant.deepseek_v4_resolved_routed_prefill_arithmetic)
                ? DeepSeekV4VerifierRows::DecodeRows : DeepSeekV4VerifierRows::TentativeBanks, participant.shard_index,
            participant.gpu_serving_request.has_value());
    if (members > 1)
    {
        // The drafter reads whole vocabulary tables. The mirrored head is already part of a GPU domain;
        // the whole embedding is loaded beside it for the drafter.
        using Set = AdditionalPersistentWeightSet;
        auto &sets = participant.additional_weight_sets;
        const auto has = [&](Set set) { return std::ranges::find(sets, set) != sets.end(); };
        if (!has(Set::ReplicatedDenseDecode))
        {
            if (!has(Set::MirroredMTPTerminalHead))
                throw std::invalid_argument("DeepSeek-V4 speculation requires the mirrored full-vocabulary head on every member");
            if (!has(Set::MirroredDecodeEmbedding)) sets.push_back(Set::MirroredDecodeEmbedding);
        }
    }
    participant.source_tensor_index = target.tensorIndex();
}
} // namespace llaminar2::deepseek4

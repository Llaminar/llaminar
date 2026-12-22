/**
 * @file DeepSeekV4DSparkCUDAParent.h
 * @brief Compose DSpark's participant-local transaction into one device-controlled CUDA executable.
 */
#pragma once

#include "backends/IGPUGraphCapture.h"
#include "kernels/common/DeviceGenerationControlLayout.h"
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace llaminar2::deepseek4
{
/** @brief Cold graph definitions and their stable device-owned iteration selectors. */
struct DSparkCUDALoopStages
{
    const IGPUGraphCapture &gateDraft;
    const IGPUGraphCapture &draft;
    const std::uint32_t *draftPredicate;
    const IGPUGraphCapture &selectWidth;
    std::span<const IGPUGraphCapture *const> targets; ///< Widths 1 through N in order; each includes sampling and decision.
    std::span<const std::uint32_t> widthPredicates; ///< Device memory; inspected only by graph condition nodes.
    const IGPUGraphCapture &acceptedBanks;
    const IGPUGraphCapture &acceptedDraftContext;
    const IGPUGraphCapture &advanceFrontier;
    const IGPUGraphCapture &publishResponse;
};

/**
 * @brief Record one native WHILE over the original controller and exact target children.
 * @param parent Cold CUDA graph owner.
 * @param stages Complete same-participant definitions, borrowed only during assembly.
 * @param controller Original device generation control row; storage outlives the executable.
 */
inline void buildDSparkCUDAGenerationParent(IGPUGraphCapture &parent, const DSparkCUDALoopStages &stages,
    const std::int32_t *controller)
{
    using namespace sampling_math;
    using Execution = DeviceControlledLoopFragmentExecution;
    if (!parent.supportsDeviceControlledWhileLoop() || !controller || !stages.draftPredicate || stages.targets.empty() ||
        stages.targets.size() != stages.widthPredicates.size())
        throw std::invalid_argument("DeepSeek-V4 DSpark requires a complete native graph family and device control");
    std::vector<DeviceControlledLoopFragment> iteration{
        {"dspark.gate_draft", &stages.gateDraft},
        {"dspark.propose", &stages.draft, Execution::IfDeviceWordNonZero, stages.draftPredicate},
        {"dspark.select_width", &stages.selectWidth}};
    // The selector admits exactly one width, or none when the window ends.
    for (std::size_t i = 0; i < stages.targets.size(); ++i)
        iteration.push_back({"dspark.exact_target", stages.targets[i], Execution::ExclusiveDeviceWordBranch, stages.widthPredicates.data() + i});
    iteration.insert(iteration.end(), {{"dspark.accepted_banks", &stages.acceptedBanks},
        {"dspark.accepted_draft_context", &stages.acceptedDraftContext}, {"dspark.advance_frontier", &stages.advanceFrontier},
        {"dspark.publish_response", &stages.publishResponse}});
    std::unordered_set<const IGPUGraphCapture *> definitions;
    std::unordered_set<const std::uint32_t *> predicates;
    for (const auto &step : iteration)
        if (!step.valid() || step.capture == &parent || !definitions.insert(step.capture).second ||
            (step.condition_word_device && !predicates.insert(step.condition_word_device).second))
            throw std::invalid_argument("DeepSeek-V4 DSpark has a missing or aliased native fragment");
    if (!parent.buildDeviceControlledWhileLoop(DeviceControlledLoopProgram{.entry = {}, .initialization = {},
            .iteration = iteration, .terminal = {}}, {controller, kDeviceGenerationControlCount, 1,
            kDeviceGenerationControlOk, kDeviceGenerationControlRequestComplete}))
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA generation parent composition failed");
}
} // namespace llaminar2::deepseek4

#pragma once

#include "backends/DeviceId.h"
#include "memory/BufferId.h"
#include "models/AttentionStateOwner.h"
#include "models/deepseek4/DeepSeekV4BufferId.h"

#include <stdexcept>

namespace llaminar2
{
/** @brief Model graph's required query and attention-output activation roots. */
struct CoreAttentionActivationLayout
{
    BufferId query;
    BufferId output;
};

/** @brief Select the exact root ABI shared by schema admission and runtime validation. */
[[nodiscard]] inline CoreAttentionActivationLayout coreAttentionActivationLayout(
    AttentionStateOwner owner, DeviceId device)
{
    switch (owner)
    {
    case AttentionStateOwner::KVCache:
        return {BufferId::Q_PROJ, BufferId::ATTN_OUTPUT};
    case AttentionStateOwner::ModelBanks:
        // DeepSeek-V4 is the original model-bank authority. Retain the
        // existing core declaration for the unqualified CPU/ROCm modes.
        if (device.is_cuda()) return {deepseek4::DSV4_Q, deepseek4::DSV4_ATTN};
        return {BufferId::Q_PROJ, BufferId::ATTN_OUTPUT};
    }
    throw std::invalid_argument("Unknown core attention activation ownership");
}

/** @return True only when the graph has its required roots and no retired duplicates. */
[[nodiscard]] inline bool hasExactCoreAttentionActivationRoots(
    CoreAttentionActivationLayout layout, const auto &has_root)
{
    if (layout.query == BufferId::Q_PROJ && layout.output == BufferId::ATTN_OUTPUT)
        return has_root(layout.query) && has_root(layout.output);
    if (layout.query == deepseek4::DSV4_Q && layout.output == deepseek4::DSV4_ATTN)
        return !has_root(BufferId::Q_PROJ) && !has_root(BufferId::ATTN_OUTPUT) &&
            has_root(layout.query) && has_root(layout.output);
    throw std::invalid_argument("Unknown core attention activation root pair");
}
}

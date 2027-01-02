/**
 * @file GraphTypes.cpp
 * @brief Model-neutral GraphConfig geometry and topology query methods.
 */
#include "GraphTypes.h"
#include "../config/PipelineConfig.h"
#include "deepseek4/DeepSeekV4Config.h"
#include "deepseek4/DeepSeekV4BufferLayout.h"
#include "nemochonk/NemoChonkConfig.h"
#include "qwen4exp/Qwen4ExpConfig.h"
#include "../planning/ModelMemoryProfile.h"
#include "deepseek41/DeepSeekV41Config.h"
#include "nemochonk/NemoChonkMemoryGeometry.h"
#include "qwen4exp/Qwen4ExpConfig.h"

#include <stdexcept>

namespace llaminar2
{
int GraphConfig::residualWidth() const
{
    if (deepseek_v41)
    {
        if (deepseek_v4 || flash_next || nemochonk || d_model != deepseek_v41->hidden)
            throw std::invalid_argument("DeepSeek-V4.1 graph compute width disagrees with its immutable metadata");
        return DeepSeekV41Config::kHCMult * d_model;
    }
    if (deepseek_v4)
    {
        if (flash_next || nemochonk || d_model != deepseek_v4->hidden())
            throw std::invalid_argument("DeepSeek-V4 graph compute width disagrees with its immutable metadata");
        return deepseek_v4->residualWidth();
    }
    if (nemochonk)
    {
        if (flash_next || d_model != static_cast<int>(nemochonk->activations().compute))
            throw std::invalid_argument("NemoChonk graph compute width disagrees with its immutable metadata");
        // NemoChonk keeps its 3-stream wide residual in BufferId::NEMOCHONK_STREAMS;
        // BufferId::HIDDEN_STATE and PREFIX_TERMINAL_HIDDEN hold the collapsed [M, d_model]
        // hc_head_read(streams) hidden state consumed by blk.40 MTP hnorm.
        return d_model;
    }
    if (!flash_next)
        return d_model;
    if (d_model != static_cast<int>(flash_next->activations().compute))
        throw std::invalid_argument("Flash Next graph compute width disagrees with its immutable metadata");
    return static_cast<int>(flash_next->activations().trunk);
}

int GraphConfig::terminalHeadWidth() const
{
    if (nemochonk)
    {
        (void)residualWidth();
        return static_cast<int>(nemochonk->activations().terminal_head);
    }
    if (!flash_next)
        return d_model;
    (void)residualWidth(); // One authentication for all role-specific geometry.
    return static_cast<int>(flash_next->activations().terminal_head);
}

bool GraphConfig::requiresEagerWorkspaceFamilyManifest() const noexcept
{
    const bool phase_split_dense_graphs =
        dense_tp_enabled &&
        (dense_tp_decode_replicated ||
         dense_tp_decode_mirrored_embedding);
    const bool tiered_overlay_graphs =
        moe.routed_expert_plan &&
        moe.routed_expert_plan->usesExpertOverlayAuthority();
    return retainsMTPGraphCapacity(mtp) || phase_split_dense_graphs ||
           tiered_overlay_graphs ||
           (ordinary_terminal_projection.hasExplicitRows() &&
            lm_head_column_parallel &&
            mtp.terminal_head_policy == MTPTerminalHeadPolicy::VocabularySharded &&
            hasNativeLocalVocabularyGather());
}

bool GraphConfig::hasUnifiedPP() const
{
    return pipeline_config != nullptr && pipeline_config->hasPP();
}

DeviceId GraphConfig::getDeviceForLayer(int layer_idx) const
{
    if (pipeline_config)
        return pipeline_config->getDeviceForLayer(layer_idx);
    return default_device;
}


std::optional<SparseServingState> GraphConfig::sparseServingState() const
{
    if (!flash_next) return std::nullopt;
    return Qwen4ExpMemoryGeometry::fromConfig(*flash_next).servingState(static_cast<int>(flash_next->mainLayers()));
}

std::optional<ModelServingState> GraphConfig::servingState() const
{
    if (deepseek_v4) return DeepSeekV4MemoryGeometry::fromConfig(*deepseek_v4).servingState();
    if (nemochonk) return NemoChonkMemoryGeometry::fromConfig(*nemochonk).servingState();
    return std::nullopt;
}
} // namespace llaminar2

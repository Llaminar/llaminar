/**
 * @file RetainedCUDAGroupedVerifierMTPInputMixStage.h
 * @brief Graph lowering pass collapsing QFN MTP predictor input mix
 *        (`norm_hidden`, `norm_embedding`, `concat`, `fc`) into ONE persistent
 *        cooperative CUDA megakernel for both Draft (M = 1) and ShiftedPrefill (M = 1..16).
 */
#pragma once

#include "execution/local_execution/graph/ComputeGraph.h"
#include "memory/BufferArena.h"
#include <string>

namespace llaminar2
{
    bool lowerRetainedCUDAGroupedVerifierMTPInputMix(
        ComputeGraph &graph,
        const std::string &prefix,
        BufferArena &arena);
} // namespace llaminar2

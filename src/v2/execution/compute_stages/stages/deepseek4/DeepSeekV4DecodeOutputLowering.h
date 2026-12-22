/**
 * @file DeepSeekV4DecodeOutputLowering.h
 * @brief Participant-local contraction of original retained decode output arithmetic.
 *
 * Complete the normal cold graph declaration first so that buffer contracts,
 * observable exports and bank/attention edges remain explicit. The native
 * lowerer retires only the closed local wo_a/wo_b/HC write region.
 */
#pragma once

#include "execution/compute_stages/stages/deepseek4/DeepSeekV4ExactDecodeRow.h"
#include "execution/local_execution/graph/GraphComposer.h"

namespace llaminar2::deepseek4
{
    /**
     * @brief Replace the original local output chain with its one-grid CUDA body.
     * @param graph Original participant-local attention graph.
     * @param row Original decode row proof, never a physical-one prefill guess.
     * @param grouped Original wo_a.
     * @param projection Original prepared wo_b.
     * @param trunk Original final hyper-connection write.
     * @throws std::invalid_argument If the original complete operands or closed region are not representable.
     */
    void lowerDecodeOutput(ComputeGraph &graph, ExactDecodeRow row,
        GraphNodeRef grouped, GraphNodeRef projection, GraphNodeRef trunk);
} // namespace llaminar2::deepseek4

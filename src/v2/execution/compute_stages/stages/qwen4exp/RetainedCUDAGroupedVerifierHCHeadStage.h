/**
 * @file RetainedCUDAGroupedVerifierHCHeadStage.h
 * @brief Graph lowering pass collapsing terminal HyperConnection read paths
 *        (`main hc_head` TwoTermQ8 and `mtp0_hc_head` SingleQ8, plus optional
 *        preceding `ResidualWrite`) into ONE persistent cooperative CUDA megakernel.
 */
#pragma once

#include "execution/local_execution/graph/ComputeGraph.h"
#include <string>

namespace llaminar2
{
    bool lowerRetainedCUDAGroupedVerifierHCHead(
        ComputeGraph &graph,
        const std::string &hcPrefix,
        const std::string &readNodeName,
        const std::string &previousInputBoundary);
} // namespace llaminar2

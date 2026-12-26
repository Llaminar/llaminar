/** @file DeepSeekV4SelectorKeyImageReplay.h
 * @brief Launch of the prefill shortlist replay.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include <cuda_runtime.h>

namespace llaminar2::test
{
/** @param image True for the production scorer over the key image in @p bank, false for the direct reads of the key records. */
cudaError_t runDeepSeekV4SelectorShortlist(bool image, const deepseek4::IndexerTopKArgs &args, std::uint8_t *bank, cudaStream_t stream);
}

/** @file DeepSeekV4InlineBankSumReplay.h
 * @brief Test-only launches of the two halves of an inline bank sum.
 */
#pragma once
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillOutputSplit.h"
#include <cuda_runtime.h>

namespace llaminar2::test
{
/** @brief Producer: the production Wo-b tiles over @p live rows. With an active sum they also go to the peer. */
[[nodiscard]] cudaError_t runInlineBankProducer(const deepseek4::cuda::split_output::Arguments &a,
    const deepseek4::cuda::split_output::Descriptors &maps, const int *live, cudaStream_t stream);
/** @brief Consumer: wait for the peer, add its partial result in place and close the exchange. */
[[nodiscard]] cudaError_t runInlineBankConsumer(std::uint16_t *own, const PeerPushBankBinding &sum, unsigned columns, const int *live,
    cudaStream_t stream);
/** @brief Hold the stream inside a captured graph for @p microseconds: a card that reads its bank late. */
[[nodiscard]] cudaError_t runInlineBankDelay(unsigned microseconds, cudaStream_t stream);
}

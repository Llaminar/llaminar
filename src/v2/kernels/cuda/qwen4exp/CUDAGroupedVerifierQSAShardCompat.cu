/**
 * @file CUDAGroupedVerifierQSAShardCompat.cu
 * @brief Guarded all-19-codebook compatibility shard for M = 1..16 CUDA Grouped Verifier QSA Pre & Post.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cuh"

namespace llaminar2::cuda::grouped_verifier_qsa::detail
{
    const void *lookupVerifierQSAPreShardCompatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPreKernel<VerifierQSACodebookMode::GeneralCompat>);
    }

    const void *lookupVerifierQSAPostShardCompatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPostKernel<VerifierQSACodebookMode::GeneralCompat>);
    }
} // namespace llaminar2::cuda::grouped_verifier_qsa::detail

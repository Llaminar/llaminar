/**
 * @file CUDAGroupedVerifierGDNShardCompat.cu
 * @brief Guarded all-19-codebook compatibility shard for M = 1..16 CUDA Grouped Verifier GDN.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.cuh"

namespace llaminar2::cuda::grouped_verifier_gdn::detail
{
    const void *lookupVerifierGDNShardCompatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::GeneralCompat>);
    }
} // namespace llaminar2::cuda::grouped_verifier_gdn::detail

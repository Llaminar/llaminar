/**
 * @file CUDAGroupedVerifierHCFFNShardCompat.cu
 * @brief Guarded GeneralCompat all-19-codebook shard for sm_86 Grouped Verifier HC+FFN.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.cuh"

namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
{
    const void *lookupVerifierHCFFNShardCompatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::GeneralCompat>);
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail

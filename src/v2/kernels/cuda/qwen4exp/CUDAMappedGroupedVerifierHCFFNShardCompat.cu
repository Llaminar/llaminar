/**
 * @file CUDAMappedGroupedVerifierHCFFNShardCompat.cu
 * @brief Guarded GeneralCompat all-19-codebook shard for sm_86 Mapped Grouped Verifier HC+FFN.
 */
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cuh"

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail
{
    const void *lookupMappedVerifierHCFFNShardCompatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaMappedGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::GeneralCompat>);
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::detail

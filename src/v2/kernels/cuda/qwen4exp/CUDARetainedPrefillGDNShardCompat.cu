/**
 * @file CUDARetainedPrefillGDNShardCompat.cu
 * @brief Guarded all-19-codebook compatibility shard for CUDA Prefill GDN.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh"

namespace llaminar2::cuda::retained_prefill_gdn::detail
{
    const void *lookupPrefillGDNShardCompatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::GeneralCompat>);
    }
} // namespace llaminar2::cuda::retained_prefill_gdn::detail

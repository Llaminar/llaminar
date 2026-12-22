/**
 * @file CUDARetainedPrefillGDNShardCompat.cu
 * @brief Guarded all-19-codebook compatibility shard for CUDA Prefill GDN.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh"

namespace llaminar2::cuda::retained_prefill_gdn::detail
{
    const void *lookupPrefillGDNShardCompatEntry(bool skip_hc) noexcept
    {
        return skip_hc
            ? reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::GeneralCompat, true>)
            : reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::GeneralCompat, false>);
    }
} // namespace llaminar2::cuda::retained_prefill_gdn::detail

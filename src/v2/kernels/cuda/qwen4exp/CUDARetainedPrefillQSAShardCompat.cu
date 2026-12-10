/**
 * @file CUDARetainedPrefillQSAShardCompat.cu
 * @brief Guarded all-19-codebook compatibility shard for CUDA Prefill QSA Pre & Post.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.cuh"

namespace llaminar2::cuda::retained_prefill_qsa::detail
{
    const void *lookupPrefillQSAPreShardCompatEntry(bool skip_hc) noexcept
    {
        return skip_hc
            ? reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreKernel<PrefillQSAPreCodebookMode::GeneralCompat, true>)
            : reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreKernel<PrefillQSAPreCodebookMode::GeneralCompat, false>);
    }

    const void *lookupPrefillQSAPostShardCompatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPostKernel<PrefillQSAPostCodebookMode::GeneralCompat>);
    }
} // namespace llaminar2::cuda::retained_prefill_qsa::detail

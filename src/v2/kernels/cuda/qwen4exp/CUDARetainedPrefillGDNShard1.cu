/**
 * @file CUDARetainedPrefillGDNShard1.cu
 * @brief Specialized sm_86 Tensor-Core Prefill GDN shard 1 (Q8Only, Q6_Q8, Q6_Q6, Q8_Q6, Q5_Q8, Q5_Q5).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh"

namespace llaminar2::cuda::retained_prefill_gdn::detail
{
    const void *lookupPrefillGDNShard1Entry(PrefillGDNCodebookMode mode, bool skip_hc) noexcept
    {
        switch (mode)
        {
        case PrefillGDNCodebookMode::Q8Only:
            return skip_hc
                ? reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q8Only, true>)
                : reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q8Only, false>);
        case PrefillGDNCodebookMode::Q6_Q8:
            return skip_hc
                ? reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q6_Q8, true>)
                : reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q6_Q8, false>);
        case PrefillGDNCodebookMode::Q6_Q6:
            return skip_hc
                ? reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q6_Q6, true>)
                : reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q6_Q6, false>);
        case PrefillGDNCodebookMode::Q8_Q6:
            return skip_hc
                ? reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q8_Q6, true>)
                : reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q8_Q6, false>);
        case PrefillGDNCodebookMode::Q5_Q8:
            return skip_hc
                ? reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q8, true>)
                : reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q8, false>);
        case PrefillGDNCodebookMode::Q5_Q5:
            return skip_hc
                ? reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q5, true>)
                : reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q5, false>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_gdn::detail

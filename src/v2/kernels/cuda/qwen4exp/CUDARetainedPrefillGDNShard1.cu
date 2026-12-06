/**
 * @file CUDARetainedPrefillGDNShard1.cu
 * @brief Specialized sm_86 Tensor-Core Prefill GDN shard 1 (Q8Only, Q6_Q8, Q6_Q6, Q8_Q6, Q5_Q8, Q5_Q5).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh"

namespace llaminar2::cuda::retained_prefill_gdn::detail
{
    const void *lookupPrefillGDNShard1Entry(PrefillGDNCodebookMode mode) noexcept
    {
        switch (mode)
        {
        case PrefillGDNCodebookMode::Q8Only:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q8Only>);
        case PrefillGDNCodebookMode::Q6_Q8:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q6_Q8>);
        case PrefillGDNCodebookMode::Q6_Q6:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q6_Q6>);
        case PrefillGDNCodebookMode::Q8_Q6:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q8_Q6>);
        case PrefillGDNCodebookMode::Q5_Q8:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q8>);
        case PrefillGDNCodebookMode::Q5_Q5:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q5>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_gdn::detail

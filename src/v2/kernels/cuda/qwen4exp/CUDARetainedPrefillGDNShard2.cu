/**
 * @file CUDARetainedPrefillGDNShard2.cu
 * @brief Specialized sm_86 Tensor-Core Prefill GDN shard 2 (Q6_Q5, Q4_Q8, Q4_Q4, Q5_Q6_Q8, Q5_Q6_Q5, Q5_Q6_Q6, Q8_Q6_Q8).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh"

namespace llaminar2::cuda::retained_prefill_gdn::detail
{
    const void *lookupPrefillGDNShard2Entry(PrefillGDNCodebookMode mode) noexcept
    {
        switch (mode)
        {
        case PrefillGDNCodebookMode::Q6_Q5:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q6_Q5>);
        case PrefillGDNCodebookMode::Q4_Q8:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q4_Q8>);
        case PrefillGDNCodebookMode::Q4_Q4:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q4_Q4>);
        case PrefillGDNCodebookMode::Q5_Q6_Q8:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q6_Q8>);
        case PrefillGDNCodebookMode::Q5_Q6_Q5:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q6_Q5>);
        case PrefillGDNCodebookMode::Q5_Q6_Q6:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q6_Q6>);
        case PrefillGDNCodebookMode::Q8_Q6_Q8:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q8_Q6_Q8>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_gdn::detail

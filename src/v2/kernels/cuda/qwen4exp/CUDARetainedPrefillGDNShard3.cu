/**
 * @file CUDARetainedPrefillGDNShard3.cu
 * @brief Specialized sm_86 Tensor-Core Prefill GDN shard 3 (Q5_Q5_HC6 for Q6_K HC-up mixes such as UD-IQ3_S).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.cuh"

namespace llaminar2::cuda::retained_prefill_gdn::detail
{
    const void *lookupPrefillGDNShard3Entry(PrefillGDNCodebookMode mode, bool skip_hc) noexcept
    {
        switch (mode)
        {
        case PrefillGDNCodebookMode::Q5_Q5_HC6:
            return skip_hc
                ? reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q5_HC6, true>)
                : reinterpret_cast<const void *>(&cudaRetainedPrefillGDNKernel<PrefillGDNCodebookMode::Q5_Q5_HC6, false>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_gdn::detail

/**
 * @file CUDARetainedPrefillQSAShard1.cu
 * @brief Specialized sm_86 Tensor-Core Prefill QSA Pre & Post shard (Q8Only, Q6Fast, Q5Fast, Q4Fast).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.cuh"

namespace llaminar2::cuda::retained_prefill_qsa::detail
{
    const void *lookupPrefillQSAPreShard1Entry(PrefillQSAPreCodebookMode mode) noexcept
    {
        switch (mode)
        {
        case PrefillQSAPreCodebookMode::Q8Only:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreKernel<PrefillQSAPreCodebookMode::Q8Only>);
        case PrefillQSAPreCodebookMode::Q6Fast:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreKernel<PrefillQSAPreCodebookMode::Q6Fast>);
        case PrefillQSAPreCodebookMode::Q5Fast:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreKernel<PrefillQSAPreCodebookMode::Q5Fast>);
        case PrefillQSAPreCodebookMode::Q4Fast:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreKernel<PrefillQSAPreCodebookMode::Q4Fast>);
        default:
            return nullptr;
        }
    }

    const void *lookupPrefillQSAPostShard1Entry(PrefillQSAPostCodebookMode mode) noexcept
    {
        switch (mode)
        {
        case PrefillQSAPostCodebookMode::Q8Only:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPostKernel<PrefillQSAPostCodebookMode::Q8Only>);
        case PrefillQSAPostCodebookMode::Q6Fast:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPostKernel<PrefillQSAPostCodebookMode::Q6Fast>);
        case PrefillQSAPostCodebookMode::Q5Fast:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPostKernel<PrefillQSAPostCodebookMode::Q5Fast>);
        case PrefillQSAPostCodebookMode::Q4Fast:
            return reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPostKernel<PrefillQSAPostCodebookMode::Q4Fast>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_qsa::detail

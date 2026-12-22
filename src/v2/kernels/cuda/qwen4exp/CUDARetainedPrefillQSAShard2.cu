/**
 * @file CUDARetainedPrefillQSAShard2.cu
 * @brief Specialized sm_86 Tensor-Core Prefill QSA Pre shard 2 (Q6Fast_HC6 for Q6_K HC-up mixes such as UD-IQ3_S).
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.cuh"

namespace llaminar2::cuda::retained_prefill_qsa::detail
{
    const void *lookupPrefillQSAPreShard2Entry(PrefillQSAPreCodebookMode mode, bool skip_hc) noexcept
    {
        switch (mode)
        {
        case PrefillQSAPreCodebookMode::Q6Fast_HC6:
            return skip_hc
                ? reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreKernel<PrefillQSAPreCodebookMode::Q6Fast_HC6, true>)
                : reinterpret_cast<const void *>(&cudaRetainedPrefillQSAPreKernel<PrefillQSAPreCodebookMode::Q6Fast_HC6, false>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::retained_prefill_qsa::detail

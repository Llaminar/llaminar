/**
 * @file CUDAGroupedVerifierQSAShard2.cu
 * @brief Specialized sm_86 M = 1..16 Grouped Verifier QSA Pre shard 2 (Q6Fast_HC6 for Q6_K HC-up mixes such as UD-IQ3_S).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cuh"

namespace llaminar2::cuda::grouped_verifier_qsa::detail
{
    const void *lookupVerifierQSAPreShard2Entry(VerifierQSACodebookMode mode) noexcept
    {
        switch (mode)
        {
        case VerifierQSACodebookMode::Q6Fast_HC6:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPreKernel<VerifierQSACodebookMode::Q6Fast_HC6>);
        case VerifierQSACodebookMode::Q4AllFast:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPreKernel<VerifierQSACodebookMode::Q4AllFast>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_qsa::detail

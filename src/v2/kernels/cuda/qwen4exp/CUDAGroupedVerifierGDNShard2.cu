/**
 * @file CUDAGroupedVerifierGDNShard2.cu
 * @brief Specialized sm_86 M = 1..16 Grouped Verifier GDN shard 2 (Q5_Q5_HC6 for Q6_K HC-up mixes such as UD-IQ3_S).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.cuh"

namespace llaminar2::cuda::grouped_verifier_gdn::detail
{
    const void *lookupVerifierGDNShard2Entry(VerifierGDNCodebookMode mode) noexcept
    {
        switch (mode)
        {
        case VerifierGDNCodebookMode::Q5_Q5_HC6:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q5_Q5_HC6>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_gdn::detail

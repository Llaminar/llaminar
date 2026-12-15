/**
 * @file CUDAGroupedVerifierGDNShard1.cu
 * @brief Specialized sm_86 M = 1..16 Grouped Verifier GDN shard (all Unsloth GDN codebook triples).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.cuh"

namespace llaminar2::cuda::grouped_verifier_gdn::detail
{
    const void *lookupVerifierGDNShard1Entry(VerifierGDNCodebookMode mode) noexcept
    {
        switch (mode)
        {
        case VerifierGDNCodebookMode::Q8Only:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q8Only>);
        case VerifierGDNCodebookMode::Q6_Q8:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q6_Q8>);
        case VerifierGDNCodebookMode::Q5_Q8:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q5_Q8>);
        case VerifierGDNCodebookMode::Q6_Q6:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q6_Q6>);
        case VerifierGDNCodebookMode::Q5_Q5:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q5_Q5>);
        case VerifierGDNCodebookMode::Q5_Q6_Q8:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q5_Q6_Q8>);
        case VerifierGDNCodebookMode::Q5_Q6_Q5:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q5_Q6_Q5>);
        case VerifierGDNCodebookMode::Q5_Q6_Q6:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q5_Q6_Q6>);
        case VerifierGDNCodebookMode::Q8_Q6:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q8_Q6>);
        case VerifierGDNCodebookMode::Q8_Q6_Q8:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNKernel<VerifierGDNCodebookMode::Q8_Q6_Q8>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_gdn::detail

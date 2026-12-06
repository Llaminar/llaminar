/**
 * @file CUDAGroupedVerifierQSAShard1.cu
 * @brief Specialized sm_86 M = 1..16 Grouped Verifier QSA Pre & Post shard (Q8Only, Q6Fast, Q5Fast, Q4Fast).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cuh"

namespace llaminar2::cuda::grouped_verifier_qsa::detail
{
    const void *lookupVerifierQSAPreShard1Entry(VerifierQSACodebookMode mode) noexcept
    {
        switch (mode)
        {
        case VerifierQSACodebookMode::Q8Only:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPreKernel<VerifierQSACodebookMode::Q8Only>);
        case VerifierQSACodebookMode::Q6Fast:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPreKernel<VerifierQSACodebookMode::Q6Fast>);
        case VerifierQSACodebookMode::Q5Fast:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPreKernel<VerifierQSACodebookMode::Q5Fast>);
        case VerifierQSACodebookMode::Q4Fast:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPreKernel<VerifierQSACodebookMode::Q4Fast>);
        default:
            return nullptr;
        }
    }

    const void *lookupVerifierQSAPostShard1Entry(VerifierQSACodebookMode mode) noexcept
    {
        switch (mode)
        {
        case VerifierQSACodebookMode::Q8Only:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPostKernel<VerifierQSACodebookMode::Q8Only>);
        case VerifierQSACodebookMode::Q6Fast:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPostKernel<VerifierQSACodebookMode::Q6Fast>);
        case VerifierQSACodebookMode::Q5Fast:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPostKernel<VerifierQSACodebookMode::Q5Fast>);
        case VerifierQSACodebookMode::Q4Fast:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPostKernel<VerifierQSACodebookMode::Q4Fast>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_qsa::detail

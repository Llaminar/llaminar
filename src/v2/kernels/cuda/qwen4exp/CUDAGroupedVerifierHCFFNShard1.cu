/**
 * @file CUDAGroupedVerifierHCFFNShard1.cu
 * @brief Specialized sm_86 Grouped Verifier HC+FFN shard 1 (ShardQ45a, ShardQ45b, ShardQ6).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNM1.cuh"

namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
{
    const void *lookupVerifierHCFFNShard1Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardQ45a:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ45a>);
        case PrefillHCFFNCodebookShard::ShardQ45b:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ45b>);
        case PrefillHCFFNCodebookShard::ShardQ6:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ6>);
        default:
            return nullptr;
        }
    }

    const void *lookupVerifierHCFFNM1Shard1Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardQ45a:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardQ45a>);
        case PrefillHCFFNCodebookShard::ShardQ45b:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardQ45b>);
        case PrefillHCFFNCodebookShard::ShardQ6:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardQ6>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail

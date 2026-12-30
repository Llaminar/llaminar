/**
 * @file CUDAGroupedVerifierHCFFNShard4.cu
 * @brief Specialized sm_86 Grouped Verifier HC+FFN shard 4 (ShardHomB1, ShardHomB2, ShardIQ1).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNM1.cuh"

namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
{
    const void *lookupVerifierHCFFNShard4Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardHomB1:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomB1>);
        case PrefillHCFFNCodebookShard::ShardHomB2:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardHomB2>);
        case PrefillHCFFNCodebookShard::ShardIQ1:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardIQ1>);
        case PrefillHCFFNCodebookShard::ShardQ4All:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNKernel<PrefillHCFFNCodebookShard::ShardQ4All>);
        default:
            return nullptr;
        }
    }

    const void *lookupVerifierHCFFNM1Shard4Entry(PrefillHCFFNCodebookShard shard) noexcept
    {
        switch (shard)
        {
        case PrefillHCFFNCodebookShard::ShardHomB1:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardHomB1>);
        case PrefillHCFFNCodebookShard::ShardHomB2:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardHomB2>);
        case PrefillHCFFNCodebookShard::ShardIQ1:
            return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNM1Kernel<PrefillHCFFNCodebookShard::ShardIQ1>);
        default:
            return nullptr;
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail

/**
 * @file CUDADeepSeekV4ServingPostAttention.h
 * @brief Sole single-GPU exact post-attention megakernel entry for serving & verifier verification.
 *
 * Retires the legacy single-GPU fallback into `nativePrefillPostAttentionKernel`: every valid single-GPU
 * reduced exact post-attention layer binds either a specialized zero-ABI multi-row kernel (IQ1_S/IQ1_S,
 * IQ1_S/Q2_K, MXFP4/MXFP4, Q8_0/Q8_0, Q4_K/Q4_K, Q4_K/Q6_K) or the slim-SMEM all-codebook generic serving
 * kernel, preserving 100% 0-ULP M=1 serial decode equivalence across all codebooks and shared formats.
 */
#pragma once

#include "CUDADeepSeekV4PrefillPostAttentionProgram.cuh"
#include <cstdint>
#include <optional>
#include <utility>

namespace llaminar2::deepseek4::cuda::post_attention
{
    /** @brief Selected single-GPU serving exact post-attention entry and its required dynamic SMEM bytes. */
    struct ServingExactPostSelection
    {
        const void *entry = nullptr;
        unsigned dynamicSharedBytes = 0u;
    };

    /**
     * @brief Select the single-GPU serving exact post-attention entry (specialized or all-codebook generic).
     * @throws std::invalid_argument if cold operands violate the single-GPU exact serving post contract.
     */
    [[nodiscard]] ServingExactPostSelection selectServingExactPostEntry(
        const NativePrefillPostAttention &a,
        std::optional<std::pair<std::uint8_t, std::uint8_t>> uniformRoutedCodebooks,
        std::uint32_t routedCodebookMask = 0u);

    /** @return Bounded useful CTA count for all single-GPU serving exact post-attention entries. */
    [[nodiscard]] __host__ __device__ unsigned servingExactPostBlocks(
        const NativePrefillPostArguments &a, unsigned rows, unsigned resident);

    /** @brief Selected slim-SMEM single-GPU counted prefill post-attention entry and its CUDA 13 grid selector. */
    struct CountedPrefillPostFastSelection
    {
        const void *entry = nullptr;
        const void *selector = nullptr;
    };

    /**
     * @brief Select the slim-SMEM Tensor-Core counted prefill post-attention entry when operands qualify.
     * @return Empty optional when operands fall outside the admitted single-GPU Q8 + IQ1_S/Q2_K counted prefill path.
     */
    [[nodiscard]] std::optional<CountedPrefillPostFastSelection> trySelectCountedPrefillPostFastEntry(
        const NativePrefillPostAttention &a,
        std::optional<std::pair<std::uint8_t, std::uint8_t>> uniformRoutedCodebooks);

    /** @return Bounded useful CTA count for the slim-SMEM Tensor-Core counted prefill post-attention entries. */
    [[nodiscard]] __host__ __device__ unsigned countedPrefillPostFastBlocks(
        const NativePrefillPostArguments &a, unsigned rows, unsigned resident);
} // namespace llaminar2::deepseek4::cuda::post_attention

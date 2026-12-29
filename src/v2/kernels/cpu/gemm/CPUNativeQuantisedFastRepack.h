/**
 * @file CPUNativeQuantisedFastRepack.h
 * @brief Direct raw-GGUF-to-interleaved fast repack across all 23 native quantised codebooks.
 */
#pragma once

#include "CPUNativeQuantisedPackedWeights.h"
#include "tensors/TensorType.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace llaminar2::cpu::native_quantised
{
    /**
     * @brief Directly repack contiguous raw GGUF weight bytes into a preallocated CPU interleaved slot.
     *
     * Covers all 23 cataloged native quantised source formats (`native_quantised_formats::kAllSourceFormats`)
     * without per-chunk TensorFactory wrapper construction, virtual `packVnniBlock()` dispatch, unused
     * FP16->FP32 conversions, scratch memsets, or byte-wise scatter, while producing bit-identical
     * (`memcmp == 0`) interleaved bytes to `appendNativeWeightGroups()`.
     *
     * Publication ownership stays with the caller (`CPUNativeQuantisedGemmKernel`): the caller opens
     * the rewrite generation (`beginRewrite()`), supplies @p dst_root, normalizes padding metadata,
     * and seals the publication.
     *
     * @param original_type    GGUF source TensorType.
     * @param n                Logical output rows (N).
     * @param k                Logical reduction width (K).
     * @param raw_native_bytes Contiguous raw GGUF bytes for the [N, K] matrix.
     * @param packed           Destination packed-weight geometry and metadata (read-only).
     * @param dst_root         Mutable destination interleaved bytes opened by the caller.
     * @param allow_omp        Whether to parallelize across 64-row chunks with OpenMP.
     * @return true if handled directly; false to fall back to canonical `appendNativeWeightGroups()`.
     */
    [[nodiscard]] bool tryFastRepackInPlaceFromRawNative(
        TensorType original_type,
        int n,
        int k,
        std::span<const std::byte> raw_native_bytes,
        const CPUNativeQuantisedPackedWeights &packed,
        std::span<std::uint8_t> dst_root,
        bool allow_omp);
} // namespace llaminar2::cpu::native_quantised

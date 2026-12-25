/**
 * @file CUDAGroupedVerifierCommon.h
 * @brief Pure-C++ host/device ABI shared by M = 1..16 CUDA Grouped Verifier megakernels.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"

#include <cstdint>

namespace llaminar2::cuda::grouped_verifier
{
    /** @brief Maximum speculative grouped verifier rows (`max_depth = 15` -> `M <= 16`). */
    inline constexpr int kMaxVerifierRows = 16;

    /**
     * @brief Compact parent-indexed prefix-tree metadata for unified chain/tree MTP verification.
     *
     * When `tree_meta == nullptr` on a grouped verifier invocation, kernels execute the
     * zero-overhead linear chain identity (`parent_row[r] = r - 1`, `logical_depth[r] = r`,
     * `ancestor_mask[r] = (1u << (r + 1)) - 1u`, `is_leaf_mask = 1u << (live_rows - 1)`).
     * When non-null, ShortConv1d, GDN recurrence (with byte-preserving leaf-store elimination),
     * QSA RoPE, and QSA speculative causal masks index parents/ancestors directly while
     * preserving 0-ULP serial equivalence along every root-to-node path.
     */
    struct VerifierTreeMeta
    {
        std::int8_t parent_row[kMaxVerifierRows];       ///< -1 for root (row 0), else parent row in [0, r-1].
        std::uint8_t logical_depth[kMaxVerifierRows];   ///< Logical position offset from base_pos (0 for root).
        std::uint16_t ancestor_mask[kMaxVerifierRows];  ///< Bitmask of visible ancestor rows (including self) in [0, M-1].
        std::uint16_t is_leaf_mask = 0u;                ///< Bit r set iff row r is a leaf (suppress dense GDN snapshot).
        std::uint16_t flags = 0u;                       ///< Reserved policy flags (0 = default).
    };
    static_assert(sizeof(VerifierTreeMeta) == 68u);

    /** @brief Canonical projection descriptor (NativeQuantised K-partition schedule OR FP16/BF16/FP32). */
    struct VerifierProjection
    {
        retained_prefill::WeightEncoding encoding = retained_prefill::WeightEncoding::NativeQuantised;
        DeviceNativeQuantisedMatrixDesc weights{};
        const void *floating_weights = nullptr; ///< Row-major [float_n, float_k] FP16/BF16/FP32 weights.
        int float_n = 0;                        ///< Output columns N when encoding is floating.
        int float_k = 0;                        ///< Reduction width K when encoding is floating.
        float *output = nullptr;                ///< [row_capacity, N] FP32 output.
        int k_partitions = 1;                   ///< Exact serial M=1 K-partition count (NativeQuantised).
        int blocks_per_partition = 1;           ///< ceil(blocks_per_row / k_partitions) (NativeQuantised).
        bool ordered_kpar = false;              ///< True when canonical M=1 uses ascending KPAR fold.

#ifdef __CUDACC__
#define LLAMINAR_GV_HD __host__ __device__
#else
#define LLAMINAR_GV_HD
#endif

        [[nodiscard]] LLAMINAR_GV_HD constexpr bool isFloating() const noexcept
        {
            return encoding == retained_prefill::WeightEncoding::FP16 ||
                   encoding == retained_prefill::WeightEncoding::BF16 ||
                   encoding == retained_prefill::WeightEncoding::FP32;
        }

        [[nodiscard]] LLAMINAR_GV_HD constexpr int colCount() const noexcept
        {
            return isFloating() ? float_n : weights.n;
        }

        [[nodiscard]] LLAMINAR_GV_HD constexpr int kCount() const noexcept
        {
            return isFloating() ? float_k : weights.k;
        }

        [[nodiscard]] constexpr bool validFor(int n, int k) const noexcept
        {
            if (isFloating())
                return floating_weights != nullptr && float_n == n && float_k == k;
            return encoding == retained_prefill::WeightEncoding::NativeQuantised &&
                   weights.valid() && weights.n == n && weights.k == k &&
                   k_partitions > 0 && blocks_per_partition > 0;
        }
#undef LLAMINAR_GV_HD
    };
} // namespace llaminar2::cuda::grouped_verifier

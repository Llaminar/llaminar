/**
 * @file CUDAGroupedVerifierHCHead.h
 * @brief Host admission and launch ABI for persistent cooperative CUDA terminal HC Head megakernel.
 *
 * Collapses the terminal HyperConnection read path (optional preceding `ResidualWrite`,
 * `BranchRMSNorm`, SingleQ8, `hc_head_read_down`, `/4-SiLU` activation, `SingleQ8` or `TwoTermQ8`
 * quantization, `hc_head_read_up`, and `ResidualRead` -> `mixed_out`) into ONE resident
 * cooperative CUDA launch across `M = 1..16` live rows, with complete 19-codebook support and
 * exact 0-ULP serial-row equivalence.
 */
#pragma once

#include "backends/DeviceId.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_hc_head
{
    using grouped_verifier::kMaxVerifierRows;
    using grouped_verifier::VerifierProjection;
    using retained_prefill::alignUp64;

    /** @brief Execution specialization for CUDA Grouped Verifier terminal HC Head. */
    enum class VerifierHCHeadMode : std::uint8_t
    {
        M1Q8SingleFast = 0,
        M1Q8TwoTermFast,
        GeneralQ8Fast,
        GeneralQ6Fast,
        GeneralQ5Fast,
        GeneralQ4Fast,
        GeneralQ8Q6Fast,
        FloatMixed,
        GeneralCompat,
    };

    [[nodiscard]] constexpr bool isVerifierHCHeadCompatMode(VerifierHCHeadMode mode) noexcept
    {
        return mode == VerifierHCHeadMode::GeneralCompat;
    }

    /** @brief Complete immutable CUDA terminal HC Head invocation sealed before graph capture. */
    struct GroupedVerifierHCHeadInvocation
    {
        int row_capacity = 0;                    ///< Token row capacity (1..16).
        const std::int32_t *live_rows = nullptr; ///< Device-owned live token row count (null => row_capacity).
        int hidden = 2560;                       ///< Branch hidden width H (multiple of 64).
        int low_rank = 320;                      ///< HC bottleneck rank R (multiple of 32).
        float hc_eps = 1e-6f;                    ///< BranchRMSNorm epsilon.
        bool two_term_up = false;                ///< true = TwoTermQ8 (main hc_head), false = SingleQ8 (mtp0_hc_head).

        bool has_previous_write = false;
        const float *prev_write_residual = nullptr; ///< [M, 4*H]
        const float *prev_write_block = nullptr;    ///< [M, H]
        const float *prev_write_gates = nullptr;    ///< [M, 4]
        float *trunk_out = nullptr;                 ///< [M, 4*H] (input when !has_previous_write)

        const float *norm_gain = nullptr;           ///< [4*H]
        float *normalized_out = nullptr;            ///< [M, 4*H]

        VerifierProjection hc_down{};               ///< [R, 4*H] output = raw_down_out [M, R]
        float *activated_down_out = nullptr;        ///< Optional [M, R]
        VerifierProjection hc_up{};                 ///< [4*H, R] output = read_logits_out [M, 4*H]
        float *mixed_out = nullptr;                 ///< [M, H]

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[7] = {};
    };

    /** @brief Compute 64B-aligned scratch offsets for CUDA terminal HC Head. */
    [[nodiscard]] inline std::size_t populateCUDAGroupedVerifierHCHeadScratchOffsets(
        int row_capacity, int hidden, int low_rank, std::size_t (&off)[7]) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        const std::size_t max_down_parts = (4u * H) / 32u;
        std::size_t cur = 0u;
        auto alloc = [&](int idx, std::size_t bytes) {
            off[idx] = cur;
            cur = alignUp64(cur + bytes);
        };
        alloc(0, M * (4u * H) * sizeof(std::int8_t));         // norm_codes
        alloc(1, M * (4u * H / 32u) * sizeof(float));         // norm_scales
        alloc(2, M * R * sizeof(std::int8_t));                // down_p_codes
        alloc(3, M * (R / 32u) * sizeof(float));              // down_p_scales
        alloc(4, M * R * sizeof(std::int8_t));                // down_r_codes
        alloc(5, M * (R / 32u) * sizeof(float));              // down_r_scales
        alloc(6, max_down_parts * R * sizeof(float));         // M=1 down_partials [kb, R]
        return cur;
    }

    [[nodiscard]] inline std::size_t groupedVerifierHCHeadScratchBytes(
        int row_capacity, int hidden, int low_rank) noexcept
    {
        std::size_t off[7]{};
        return populateCUDAGroupedVerifierHCHeadScratchOffsets(row_capacity, hidden, low_rank, off);
    }

    struct GroupedVerifierHCHeadAdmission
    {
        GroupedVerifierHCHeadInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        VerifierHCHeadMode mode = VerifierHCHeadMode::GeneralCompat;
    };

    [[nodiscard]] GroupedVerifierHCHeadAdmission prepareCUDAGroupedVerifierHCHead(
        DeviceId device,
        GroupedVerifierHCHeadInvocation invocation,
        std::uint64_t workspace_generation);

    void launchCUDAGroupedVerifierHCHead(
        const GroupedVerifierHCHeadAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation);
} // namespace llaminar2::cuda::grouped_verifier_hc_head

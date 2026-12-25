/**
 * @file CUDAGroupedVerifierMTPInputMix.h
 * @brief Host admission and launch ABI for persistent cooperative CUDA MTP InputMix megakernel.
 *
 * Collapses the QFN MTP predictor input mix (`norm_hidden` 4-branch RMSNorm,
 * `norm_embedding` exact `rmsnorm_fp32_kernel`-equivalent RMSNorm, `concat`,
 * blockwise SingleQ8 quantization, and `fc` `[H, 2*H]` across `4 * live` rows)
 * into ONE resident cooperative CUDA launch for both Draft (`M = 1`) and
 * ShiftedPrefill (`M = 1..16`), with complete 19-codebook support and exact
 * 0-ULP serial-row equivalence.
 */
#pragma once

#include "backends/DeviceId.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_mtp_input_mix
{
    using grouped_verifier::kMaxVerifierRows;
    using grouped_verifier::VerifierProjection;
    using retained_prefill::alignUp64;

    /** @brief Execution specialization for CUDA Grouped Verifier MTP InputMix. */
    enum class VerifierMTPInputMixMode : std::uint8_t
    {
        M1Q8Fast = 0,
        MultiRowQ8Fast,
        MultiRowQ6Fast,
        MultiRowQ5Fast,
        MultiRowQ4Fast,
        FloatFast,
        GeneralCompat,
    };

    [[nodiscard]] constexpr bool isVerifierMTPInputMixCompatMode(VerifierMTPInputMixMode mode) noexcept
    {
        return mode == VerifierMTPInputMixMode::GeneralCompat;
    }

    /** @brief Complete immutable CUDA MTP InputMix invocation sealed before graph capture. */
    struct GroupedVerifierMTPInputMixInvocation
    {
        int row_capacity = 0;                    ///< Token row capacity (1..16).
        const std::int32_t *live_rows = nullptr; ///< Device-owned live token row count (null => row_capacity).
        int hidden = 2560;                       ///< Branch hidden width H (multiple of 64).
        float eps = 1e-6f;                       ///< RMSNorm epsilon shared by hidden and embedding norms.

        const float *hidden_in = nullptr;         ///< [M, 4*H] terminal trunk hidden input.
        const float *hidden_norm_gamma = nullptr; ///< [4*H] branch-specific RMSNorm gain.
        float *norm_hidden_out = nullptr;         ///< [M, 4*H] normalized hidden branches.

        const float *embedding_in = nullptr;         ///< [M, H] token embedding input.
        const float *embedding_norm_gamma = nullptr; ///< [H] embedding RMSNorm gain.
        float *norm_embedding_out = nullptr;         ///< [M, H] normalized token embedding.

        float *concat_out = nullptr;    ///< Optional [4*M, 2*H] materialized concat buffer.
        VerifierProjection fc{};        ///< [H, 2*H] NativeQuantised projection (output = [4*M, H]).

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[2] = {}; ///< [0] = compact Q8 codes [5*M, H], [1] = compact Q8 scales [5*M, H/32].
    };

    /** @brief Compute 64B-aligned compact Q8 scratch layout (slot 0 = emb, slots 1..4 = hidden branches per row). */
    [[nodiscard]] inline std::size_t populateCUDAGroupedVerifierMTPInputMixScratchOffsets(
        int row_capacity, int hidden, std::size_t (&off)[2]) noexcept
    {
        const std::size_t slots = static_cast<std::size_t>(row_capacity) * 5u;
        const std::size_t H = static_cast<std::size_t>(hidden);
        std::size_t cur = 0u;
        off[0] = cur;
        cur = alignUp64(cur + slots * H * sizeof(std::int8_t));
        off[1] = cur;
        cur = alignUp64(cur + slots * (H / 32u) * sizeof(float));
        return cur;
    }

    [[nodiscard]] inline std::size_t groupedVerifierMTPInputMixScratchBytes(
        int row_capacity, int hidden) noexcept
    {
        std::size_t off[2]{};
        return populateCUDAGroupedVerifierMTPInputMixScratchOffsets(row_capacity, hidden, off);
    }

    struct GroupedVerifierMTPInputMixAdmission
    {
        GroupedVerifierMTPInputMixInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        VerifierMTPInputMixMode mode = VerifierMTPInputMixMode::GeneralCompat;
    };

    [[nodiscard]] GroupedVerifierMTPInputMixAdmission prepareCUDAGroupedVerifierMTPInputMix(
        DeviceId device,
        GroupedVerifierMTPInputMixInvocation invocation,
        std::uint64_t workspace_generation);

    void launchCUDAGroupedVerifierMTPInputMix(
        const GroupedVerifierMTPInputMixAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation);
} // namespace llaminar2::cuda::grouped_verifier_mtp_input_mix

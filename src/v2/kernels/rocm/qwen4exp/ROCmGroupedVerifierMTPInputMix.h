/**
 * @file ROCmGroupedVerifierMTPInputMix.h
 * @brief Persistent cooperative 60x1024 ROCm megakernel fusing MTP predictor input mix:
 *        `norm_hidden` (4-branch RMSNorm) + `norm_embedding` (exact `rocm_rmsnorm_fp32_kernel`
 *        0-ULP RMSNorm) + `concat` (`[norm_embedding[row], norm_hidden[row*4+branch]]`) +
 *        `fc` (`[H, 2*H]` across `M_eff = 4 * live` rows) for both Draft (`M=1`) and
 *        ShiftedPrefill (`M=1..15`), with complete 19-codebook support.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierCommon.cuh"

#include <hip/hip_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_mtp_input_mix
{
    using grouped_verifier::VerifierMatrixOperand;
    using grouped_verifier::WeightEncoding;

    struct GroupedVerifierMTPInputMixInvocation
    {
        int row_capacity = 0;               ///< Token rows capacity (1..16)
        const std::int32_t *live_rows = nullptr; ///< Device-owned live token row count (null => row_capacity)
        int hidden = 2560;
        float eps = 1e-6f;

        const float *hidden_in = nullptr;         ///< [M, 4*H]
        const float *hidden_norm_gamma = nullptr; ///< [4*H]
        float *norm_hidden_out = nullptr;         ///< [M, 4*H]

        const float *embedding_in = nullptr;         ///< [M, H]
        const float *embedding_norm_gamma = nullptr; ///< [H]
        float *norm_embedding_out = nullptr;         ///< [M, H]

        float *concat_out = nullptr;    ///< Optional [4*M, 2*H]
        VerifierMatrixOperand fc{};     ///< [H, 2*H] NativeQuantised
        float *projected_out = nullptr; ///< [4*M, H]

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        NativeEmbeddingIQTables iq_tables{};
    };

    struct GroupedVerifierMTPInputMixAdmission
    {
        GroupedVerifierMTPInputMixInvocation invocation{};
        const void *function = nullptr;
        unsigned grid_dim = 0;
        unsigned block_dim = 0;
    };

    std::size_t groupedVerifierMTPInputMixScratchBytes(int row_capacity, int hidden) noexcept;

    hipError_t prepareROCmGroupedVerifierMTPInputMix(
        const GroupedVerifierMTPInputMixInvocation &invocation,
        int device_ordinal,
        GroupedVerifierMTPInputMixAdmission &admission) noexcept;

    hipError_t launchROCmGroupedVerifierMTPInputMix(
        const GroupedVerifierMTPInputMixAdmission &admission,
        hipStream_t stream) noexcept;
} // namespace llaminar2::rocm::grouped_verifier_mtp_input_mix

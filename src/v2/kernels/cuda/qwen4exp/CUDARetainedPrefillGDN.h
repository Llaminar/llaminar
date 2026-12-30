/**
 * @file CUDARetainedPrefillGDN.h
 * @brief Host admission and launch ABI for persistent cooperative CUDA Pre-Attention Full GDN Prefill.
 */
#pragma once

#include "kernels/common/GDNRecurrenceStateLayout.h"
#include "kernels/common/GatedNormActivation.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"
#include "backends/DeviceId.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill_gdn
{
    using retained_prefill::alignUp64;
    using retained_prefill::PrefillMatrixOperand;
    using retained_prefill::WeightEncoding;

    /** @brief Compile-time codebook specialization for CUDA persistent prefill GDN megakernels. */
    enum class PrefillGDNCodebookMode : std::uint8_t
    {
        Q8Only = 0,
        Q6_Q8,
        Q6_Q6,
        Q8_Q6,
        Q5_Q8,
        Q5_Q5,
        Q6_Q5,
        Q4_Q8,
        Q4_Q4,
        Q5_Q6_Q8,
        Q5_Q6_Q5,
        Q5_Q6_Q6,
        Q8_Q6_Q8,
        Q5_Q5_HC6,
        FloatMixed,
        GeneralCompat,
    };

    /** @brief Classify (hc_down, hc_up, w_qkv, w_z, ssm_out) codebooks into a specialized or compat mode. */
    [[nodiscard]] constexpr PrefillGDNCodebookMode selectPrefillGDNCodebookMode(
        std::uint8_t hc_down_cb,
        std::uint8_t hc_up_cb,
        std::uint8_t qkv_cb,
        std::uint8_t z_cb,
        std::uint8_t ssm_out_cb,
        bool common_fast_ok = true) noexcept
    {
        if (!common_fast_ok || hc_down_cb != 19u)
            return PrefillGDNCodebookMode::GeneralCompat;
        if (hc_up_cb == 8u)
        {
            if (qkv_cb == 7u && z_cb == 7u && ssm_out_cb == 7u)
                return PrefillGDNCodebookMode::Q5_Q5_HC6;
            return PrefillGDNCodebookMode::GeneralCompat;
        }
        if (hc_up_cb != 19u)
            return PrefillGDNCodebookMode::GeneralCompat;
        if (qkv_cb == 7u && z_cb == 8u)
        {
            if (ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q5_Q6_Q8;
            if (ssm_out_cb == 7u)  return PrefillGDNCodebookMode::Q5_Q6_Q5;
            if (ssm_out_cb == 8u)  return PrefillGDNCodebookMode::Q5_Q6_Q6;
            return PrefillGDNCodebookMode::GeneralCompat;
        }
        if (qkv_cb == 19u && z_cb == 8u && ssm_out_cb == 19u)
            return PrefillGDNCodebookMode::Q8_Q6_Q8;
        if (qkv_cb != z_cb)
            return PrefillGDNCodebookMode::GeneralCompat;
        if (qkv_cb == 19u && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q8Only;
        if (qkv_cb == 8u  && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q6_Q8;
        if (qkv_cb == 8u  && ssm_out_cb == 8u)  return PrefillGDNCodebookMode::Q6_Q6;
        if (qkv_cb == 19u && ssm_out_cb == 8u)  return PrefillGDNCodebookMode::Q8_Q6;
        if (qkv_cb == 7u  && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q5_Q8;
        if (qkv_cb == 7u  && ssm_out_cb == 7u)  return PrefillGDNCodebookMode::Q5_Q5;
        if (qkv_cb == 8u  && ssm_out_cb == 7u)  return PrefillGDNCodebookMode::Q6_Q5;
        if (qkv_cb == 5u  && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q4_Q8;
        if (qkv_cb == 5u  && ssm_out_cb == 5u)  return PrefillGDNCodebookMode::Q4_Q4;
        return PrefillGDNCodebookMode::GeneralCompat;
    }

    /** @brief Return whether @p mode uses the explicit guarded all-19 compatibility layer. */
    [[nodiscard]] constexpr bool isPrefillGDNCompatCodebookMode(PrefillGDNCodebookMode mode) noexcept
    {
        return mode == PrefillGDNCodebookMode::GeneralCompat;
    }

    /** @brief Complete immutable participant-local CUDA prefill GDN invocation sealed before capture. */
    struct PrefillGDNInvocation
    {
        int row_capacity = 0;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int low_rank = 320;
        float hc_eps = 1e-6f;

        bool has_previous_write = false;
        ///< Sequence-parallel HC mode: skip Phases 1..3b and quantize pre-mixed `mixed_out` directly.
        bool skip_hc_prefix = false;
        const float *prev_write_residual = nullptr;
        const float *prev_write_block = nullptr;
        const float *prev_write_gates = nullptr;
        float *trunk_out = nullptr;
        const float *norm_gain = nullptr;
        float *normalized_out = nullptr;
        PrefillMatrixOperand injection{};
        float *injection_out = nullptr;

        PrefillMatrixOperand hc_down{};
        float *raw_down_out = nullptr;
        float *activated_down_out = nullptr;
        PrefillMatrixOperand hc_up{};
        float *read_logits_out = nullptr;
        float *mixed_out = nullptr;

        PrefillMatrixOperand w_qkv{};
        PrefillMatrixOperand w_z{};
        PrefillMatrixOperand w_a{};
        PrefillMatrixOperand w_b{};
        float *qkv_out = nullptr;
        float *z_out = nullptr;
        float *a_out = nullptr;
        float *b_out = nullptr;

        const float *conv_weight = nullptr;
        const float *conv_bias = nullptr;
        float *conv_state = nullptr;
        float *gdn_recurrence_in = nullptr;
        const float *A_log = nullptr;
        const float *dt_bias = nullptr;
        float *recurrence_state = nullptr;
        const std::uint32_t *serving_seats = nullptr;
        std::size_t conv_seat_stride = 0;
        std::size_t rec_seat_stride = 0;
        GDNRecurrenceStateLayout state_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous;
#if defined(__CUDACC__)
        __device__ __forceinline__ float *convStatePtr() const noexcept
        {
            return serving_seats ? conv_state + static_cast<std::size_t>(serving_seats[0]) * conv_seat_stride : conv_state;
        }
        __device__ __forceinline__ float *recurrenceStatePtr() const noexcept
        {
            return serving_seats ? recurrence_state + static_cast<std::size_t>(serving_seats[0]) * rec_seat_stride : recurrence_state;
        }
#endif
        float *attn_output = nullptr;
        const float *ssm_norm_gamma = nullptr;
        float ssm_norm_eps = 1e-6f;
        bool ssm_norm_subtract_one = false;
        GatedNormActivation ssm_norm_activation = GatedNormActivation::SiLU;
        int n_k_heads = 0;
        int n_v_heads = 0;
        int global_v_offset = 0;
        bool use_qk_l2norm = true;

        PrefillMatrixOperand ssm_out{};
        float *attn_proj_out = nullptr;

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[16] = {};
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Compute exact overlaid scratch offsets and total byte size for CUDA Prefill GDN. */
    [[nodiscard]] inline std::size_t populateCUDAPrefillGDNScratchOffsets(
        int row_capacity,
        int hidden,
        int low_rank,
        int n_k_heads,
        int n_v_heads,
        std::size_t (&off)[16]) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        const std::size_t nk = static_cast<std::size_t>(n_k_heads);
        const std::size_t nv = static_cast<std::size_t>(n_v_heads);
        const std::size_t nz = nv * 128u;
        const std::size_t max_q8_dim = (H > nz) ? H : nz;
        const std::size_t nchunks = (M + 63u) / 64u;

        std::size_t cur = 0u;
        auto alloc = [&](int idx, std::size_t bytes) {
            off[idx] = cur;
            cur = alignUp64(cur + bytes);
        };
        // Region A1 (Phases 3b..4 & 6d..7 Q8 staging): strictly dead during Phases 5..6b (WY recurrence)!
        alloc(7, M * max_q8_dim * sizeof(std::int8_t));
        alloc(8, M * (max_q8_dim / 32u) * sizeof(float));
        alloc(9, M * (max_q8_dim / 32u) * 4u * sizeof(std::int16_t));
        const std::size_t q8_end = cur;

        // Region A2 (Phases 1..3a HC Write/Norm/Down/Up — disjoint from Region A1 during Phase 3a, dead after Phase 3b):
        alloc(0, M * (4u * H) * sizeof(std::int8_t));
        alloc(1, M * (4u * H / 32u) * sizeof(float));
        alloc(2, M * (4u * H / 32u) * 4u * sizeof(std::int16_t));
        alloc(3, M * R * sizeof(std::int8_t));
        alloc(4, M * (R / 32u) * sizeof(float));
        alloc(5, M * R * sizeof(std::int8_t));
        alloc(6, M * (R / 32u) * sizeof(float));
        const std::size_t region_a_end = cur;

        // Region B (Phases 5..6b GDN WY recurrence): strictly disjoint from BOTH Region A1 (7..9) AND Region A2 (0..6)!
        // In Phase 7, ssm_out Split-K partials start at `off[0]` (= `q8_end`, strictly disjoint from `7..9`)!
        cur = 0u;
        alloc(10, M * nk * 128u * sizeof(float));
        alloc(11, M * nk * 128u * sizeof(float));
        alloc(12, nv * nchunks * 64u * sizeof(float));
        alloc(13, nv * M * 128u * sizeof(float));
        alloc(14, nv * M * 128u * sizeof(float));
        alloc(15, nv * nchunks * 64u * 64u * sizeof(float));
        (void)q8_end;
        return (cur > region_a_end) ? cur : region_a_end;
    }

    /** @brief Required overlaid scratch bytes for CUDA Prefill GDN. */
    [[nodiscard]] inline std::size_t retainedCUDAPrefillGDNScratchBytes(
        int row_capacity, int hidden, int low_rank, int n_k_heads, int n_v_heads) noexcept
    {
        std::size_t off[16]{};
        return populateCUDAPrefillGDNScratchOffsets(row_capacity, hidden, low_rank, n_k_heads, n_v_heads, off);
    }

    /** @brief Authenticated cooperative admission for CUDA Prefill GDN. */
    struct PrefillGDNAdmission
    {
        PrefillGDNInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        PrefillGDNCodebookMode mode = PrefillGDNCodebookMode::GeneralCompat;
    };

    /** @brief Validate, select shard, verify 0B spills, and bind cooperative admission. */
    [[nodiscard]] PrefillGDNAdmission prepareCUDARetainedPrefillGDN(
        DeviceId device,
        PrefillGDNInvocation invocation,
        std::uint64_t workspace_generation);

    /** @brief Enqueue admitted cooperative CUDA Prefill GDN megakernel on an exact non-null stream. */
    void launchCUDARetainedPrefillGDN(
        const PrefillGDNAdmission &admission,
        void *stream,
        std::uint64_t workspace_generation);
} // namespace llaminar2::cuda::retained_prefill_gdn

/**
 * @file CUDARetainedPrefillQSA.h
 * @brief Host admission and launch ABI for persistent cooperative CUDA QSA Pre & Post Prefill.
 */
#pragma once

#include "kernels/attention/AttentionDeviceParams.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "backends/DeviceId.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill_qsa
{
    using retained_prefill::alignUp64;
    using retained_prefill::PrefillMatrixOperand;
    using retained_prefill::WeightEncoding;

    /** @brief Compile-time codebook specialization for CUDA persistent prefill QSA Pre-Attention. */
    enum class PrefillQSAPreCodebookMode : std::uint8_t
    {
        Q8Only = 0,
        Q6Fast,
        Q5Fast,
        Q4Fast,
        Q6Fast_HC6,
        FloatMixed,
        GeneralCompat,
    };

    /** @brief Classify (hc_down, hc_up, wq, wk, wv) codebooks into a specialized or compat QSA Pre mode. */
    [[nodiscard]] constexpr PrefillQSAPreCodebookMode selectPrefillQSAPreCodebookMode(
        std::uint8_t hc_down_cb,
        std::uint8_t hc_up_cb,
        std::uint8_t wq_cb,
        std::uint8_t wk_cb,
        std::uint8_t wv_cb,
        bool key_fast_ok = true,
        bool query_fast_ok = true,
        bool inj_fast_ok = true) noexcept
    {
        if (!inj_fast_ok || !key_fast_ok || !query_fast_ok || hc_down_cb != 19u)
            return PrefillQSAPreCodebookMode::GeneralCompat;
        if (hc_up_cb == 8u)
            return (wq_cb == 8u && wk_cb == 8u && wv_cb == 8u) ? PrefillQSAPreCodebookMode::Q6Fast_HC6 : PrefillQSAPreCodebookMode::GeneralCompat;
        if (hc_up_cb != 19u)
            return PrefillQSAPreCodebookMode::GeneralCompat;
        if (wq_cb == 8u && (wk_cb == 8u || wk_cb == 19u) && (wv_cb == 8u || wv_cb == 19u))
            return PrefillQSAPreCodebookMode::Q6Fast;
        if (wq_cb != wk_cb || wq_cb != wv_cb)
            return PrefillQSAPreCodebookMode::GeneralCompat;
        if (wq_cb == 19u) return PrefillQSAPreCodebookMode::Q8Only;
        if (wq_cb == 7u)  return PrefillQSAPreCodebookMode::Q5Fast;
        if (wq_cb == 5u)  return PrefillQSAPreCodebookMode::Q4Fast;
        return PrefillQSAPreCodebookMode::GeneralCompat;
    }

    /** @brief Return whether @p mode uses the explicit guarded all-19 compatibility layer. */
    [[nodiscard]] constexpr bool isPrefillQSAPreCompatCodebookMode(PrefillQSAPreCodebookMode mode) noexcept
    {
        return mode == PrefillQSAPreCodebookMode::GeneralCompat;
    }

    /** @brief Compile-time codebook specialization for CUDA persistent prefill QSA Post-Attention (Wo). */
    enum class PrefillQSAPostCodebookMode : std::uint8_t
    {
        Q8Only = 0,
        Q6Fast,
        Q5Fast,
        Q4Fast,
        FloatMixed,
        GeneralCompat,
    };

    /** @brief Classify Wo codebook into a specialized or compat prefill QSA Post mode. */
    [[nodiscard]] constexpr PrefillQSAPostCodebookMode selectPrefillQSAPostCodebookMode(std::uint8_t wo_cb) noexcept
    {
        if (wo_cb == 19u) return PrefillQSAPostCodebookMode::Q8Only;
        if (wo_cb == 8u)  return PrefillQSAPostCodebookMode::Q6Fast;
        if (wo_cb == 7u)  return PrefillQSAPostCodebookMode::Q5Fast;
        if (wo_cb == 5u)  return PrefillQSAPostCodebookMode::Q4Fast;
        return PrefillQSAPostCodebookMode::GeneralCompat;
    }

    /** @brief Return whether @p mode uses the explicit guarded all-19 compatibility layer. */
    [[nodiscard]] constexpr bool isPrefillQSAPostCompatCodebookMode(PrefillQSAPostCodebookMode mode) noexcept
    {
        return mode == PrefillQSAPostCodebookMode::GeneralCompat;
    }

    /** @brief Complete QSA Pre-Attention prefill invocation sealed before CUDA graph capture. */
    struct PrefillQSAPreInvocation
    {
        int row_capacity = 0;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int low_rank = 320;
        float hc_eps = 1e-6f;

        bool has_previous_write = false;
        ///< Sequence-parallel HC mode: skip Phases 1..3b (preserving Phase 0 replay!) and quantize pre-mixed `mixed_out`.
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

        PrefillMatrixOperand wq{};
        PrefillMatrixOperand wk{};
        PrefillMatrixOperand wv{};
        PrefillMatrixOperand qsa_key{};
        PrefillMatrixOperand qsa_query{};
        bool qsa_query_ranking_only = false;

        float *Q = nullptr;
        float *fa_gate = nullptr;
        float *K = nullptr;
        float *V = nullptr;
        float *qsa_key_out = nullptr;
        float *qsa_query_out = nullptr;

        const float *q_norm_gamma = nullptr;
        const float *k_norm_gamma = nullptr;
        float qk_norm_eps = 1e-6f;
        int local_q_heads = 0;
        int local_kv_heads = 0;
        int rotary_dim = 64;
        float rope_neg_log_theta = 0.0f;
        bool skip_k_rope = false;

        const std::int32_t *position_ids_device = nullptr;
        int first_position = 0;
        int *d_ring_head = nullptr;
        int *d_cached_tokens = nullptr;
        int kv_token_capacity = 0;

        void *kv_keys_data = nullptr;
        void *kv_values_data = nullptr;
        std::size_t kv_token_stride_bytes = 0;
        std::size_t kv_head_stride_bytes = 0;
        bool kv_is_q8_1 = false; ///< True when appending canonical Hadamard Q8_1Block rows instead of FP16.
        llaminar2::kv_hadamard::KVHadamardBasis kv_k_hadamard_basis =
            llaminar2::kv_hadamard::KVHadamardBasis::None; ///< Canonical Hadamard basis for Q8_1 key bank.
        llaminar2::kv_hadamard::KVHadamardBasis kv_v_hadamard_basis =
            llaminar2::kv_hadamard::KVHadamardBasis::None; ///< Canonical Hadamard basis for Q8_1 value bank.

        llaminar2::qwen4exp::QwenSparseReplay *replay_out = nullptr;
        llaminar2::attention::AttentionDeviceParams *row_params_out = nullptr;
        bool terminal_row_only = false;

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[10] = {};
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Complete QSA Post-Attention prefill invocation sealed before CUDA graph capture. */
    struct PrefillQSAPostInvocation
    {
        int row_capacity = 0;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int feature_dim = 1536;

        float *attn_in_out = nullptr;
        const float *fa_gate = nullptr;
        PrefillMatrixOperand wo{};
        float *wo_out = nullptr;
        bool terminal_row_only = false;

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[3] = {};
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Populate overlaid scratch offsets and return total bytes for QSA Pre-Attention prefill. */
    [[nodiscard]] inline std::size_t populateCUDAPrefillQSAPreScratchOffsets(
        int row_capacity, int hidden, int low_rank, std::size_t (&off)[10]) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        std::size_t cur = 0u;
        auto alloc = [&](int idx, std::size_t bytes) { off[idx] = cur; cur = alignUp64(cur + bytes); };
        alloc(0, M * (4u * H) * sizeof(std::int8_t));
        alloc(1, M * (4u * H / 32u) * sizeof(float));
        alloc(2, M * (4u * H / 32u) * 4u * sizeof(std::int16_t));
        alloc(3, M * R * sizeof(std::int8_t));
        alloc(4, M * (R / 32u) * sizeof(float));
        alloc(5, M * R * sizeof(std::int8_t));
        alloc(6, M * (R / 32u) * sizeof(float));
        alloc(7, M * H * sizeof(std::int8_t));
        alloc(8, M * (H / 32u) * sizeof(float));
        alloc(9, M * (H / 32u) * 4u * sizeof(std::int16_t));
        return cur;
    }

    /** @brief Populate overlaid scratch offsets and return total bytes for QSA Post-Attention prefill. */
    [[nodiscard]] inline std::size_t populateCUDAPrefillQSAPostScratchOffsets(
        int row_capacity, int feature_dim, std::size_t (&off)[3], int hidden = 0) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t F = static_cast<std::size_t>(feature_dim);
        std::size_t cur = 0u;
        off[0] = cur; cur = alignUp64(cur + M * F * sizeof(std::int8_t));
        off[1] = cur; cur = alignUp64(cur + M * (F / 32u) * sizeof(float));
        const std::size_t sums_bytes = M * (F / 32u) * 4u * sizeof(std::int16_t);
        const std::size_t sk_slots = (M <= 128u) ? 4u : 2u;
        const std::size_t partials_bytes = (hidden > 0)
            ? (sk_slots * M * static_cast<std::size_t>(hidden) * sizeof(float))
            : 0u;
        off[2] = cur; cur = alignUp64(cur + ((partials_bytes > sums_bytes) ? partials_bytes : sums_bytes));
        return cur;
    }

    [[nodiscard]] inline std::size_t retainedCUDAPrefillQSAPreScratchBytes(
        int row_capacity, int hidden, int low_rank) noexcept
    {
        std::size_t off[10]{};
        return populateCUDAPrefillQSAPreScratchOffsets(row_capacity, hidden, low_rank, off);
    }

    [[nodiscard]] inline std::size_t retainedCUDAPrefillQSAPostScratchBytes(
        int row_capacity, int feature_dim, int hidden = 0) noexcept
    {
        std::size_t off[3]{};
        return populateCUDAPrefillQSAPostScratchOffsets(row_capacity, feature_dim, off, hidden);
    }

    struct PrefillQSAPreAdmission
    {
        PrefillQSAPreInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        PrefillQSAPreCodebookMode mode = PrefillQSAPreCodebookMode::GeneralCompat;
    };

    struct PrefillQSAPostAdmission
    {
        PrefillQSAPostInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        PrefillQSAPostCodebookMode mode = PrefillQSAPostCodebookMode::GeneralCompat;
    };

    [[nodiscard]] PrefillQSAPreAdmission prepareCUDARetainedPrefillQSAPre(
        DeviceId device, PrefillQSAPreInvocation invocation, std::uint64_t workspace_generation);

    void launchCUDARetainedPrefillQSAPre(
        const PrefillQSAPreAdmission &admission, void *stream, std::uint64_t workspace_generation);

    [[nodiscard]] PrefillQSAPostAdmission prepareCUDARetainedPrefillQSAPost(
        DeviceId device, PrefillQSAPostInvocation invocation, std::uint64_t workspace_generation);

    void launchCUDARetainedPrefillQSAPost(
        const PrefillQSAPostAdmission &admission, void *stream, std::uint64_t workspace_generation);
} // namespace llaminar2::cuda::retained_prefill_qsa

/**
 * @file CUDAGroupedVerifierQSA.h
 * @brief Host admission and launch ABI for persistent cooperative CUDA M = 1..16 Grouped Verifier QSA.
 */
#pragma once

#include "kernels/attention/AttentionDeviceParams.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "backends/DeviceId.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_qsa
{
    using grouped_verifier::kMaxVerifierRows;
    using grouped_verifier::VerifierProjection;
    using retained_prefill::alignUp64;
    using retained_prefill::PrefillMatrixOperand;
    using retained_prefill::WeightEncoding;

    /** @brief Compile-time codebook specialization for M=1..16 Grouped Verifier QSA megakernels. */
    enum class VerifierQSACodebookMode : std::uint8_t
    {
        Q8Only = 0,
        Q6Fast,
        Q5Fast,
        Q4Fast,
        Q6Fast_HC6,
        Q4AllFast,
        FloatMixed,
        GeneralCompat,
    };

    [[nodiscard]] constexpr VerifierQSACodebookMode selectVerifierQSAPreCodebookMode(
        std::uint8_t hc_down_cb,
        std::uint8_t hc_up_cb,
        std::uint8_t wq_cb,
        std::uint8_t wk_cb,
        std::uint8_t wv_cb,
        bool key_fast_ok = true,
        bool query_fast_ok = true,
        bool inj_fast_ok = true) noexcept
    {
        if (!inj_fast_ok || !key_fast_ok || !query_fast_ok)
            return VerifierQSACodebookMode::GeneralCompat;
        if (hc_down_cb == 5u && hc_up_cb == 5u && wq_cb == 5u && wk_cb == 5u && wv_cb == 5u)
            return VerifierQSACodebookMode::Q4AllFast;
        if (hc_down_cb != 19u)
            return VerifierQSACodebookMode::GeneralCompat;
        if (hc_up_cb == 8u)
            return (wq_cb == 8u && wk_cb == 8u && wv_cb == 8u) ? VerifierQSACodebookMode::Q6Fast_HC6 : VerifierQSACodebookMode::GeneralCompat;
        if (hc_up_cb != 19u)
            return VerifierQSACodebookMode::GeneralCompat;
        if (wq_cb == 8u && (wk_cb == 8u || wk_cb == 19u) && (wv_cb == 8u || wv_cb == 19u))
            return VerifierQSACodebookMode::Q6Fast;
        if (wq_cb != wk_cb || wq_cb != wv_cb)
            return VerifierQSACodebookMode::GeneralCompat;
        if (wq_cb == 19u) return VerifierQSACodebookMode::Q8Only;
        if (wq_cb == 7u)  return VerifierQSACodebookMode::Q5Fast;
        if (wq_cb == 5u)  return VerifierQSACodebookMode::Q4Fast;
        return VerifierQSACodebookMode::GeneralCompat;
    }

    [[nodiscard]] constexpr VerifierQSACodebookMode selectVerifierQSAPostCodebookMode(std::uint8_t wo_cb) noexcept
    {
        if (wo_cb == 19u) return VerifierQSACodebookMode::Q8Only;
        if (wo_cb == 8u)  return VerifierQSACodebookMode::Q6Fast;
        if (wo_cb == 7u)  return VerifierQSACodebookMode::Q5Fast;
        if (wo_cb == 5u)  return VerifierQSACodebookMode::Q4Fast;
        return VerifierQSACodebookMode::GeneralCompat;
    }

    [[nodiscard]] constexpr bool isVerifierQSACompatCodebookMode(VerifierQSACodebookMode mode) noexcept
    {
        return mode == VerifierQSACodebookMode::GeneralCompat;
    }

    /** @brief Complete immutable M = 1..16 QSA Pre-Attention Verifier invocation. */
    struct GroupedVerifierQSAPreInvocation
    {
        int row_capacity = 16;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int low_rank = 320;
        float hc_eps = 1e-6f;

        bool has_previous_write = false;
        const float *prev_write_residual = nullptr;
        const float *prev_write_block = nullptr;
        const float *prev_write_gates = nullptr;
        float *trunk_out = nullptr;
        const float *norm_gain = nullptr;
        float *normalized_out = nullptr;
        PrefillMatrixOperand hc_injection{};
        VerifierProjection hc_injection_quant{};
        float *injection_out = nullptr;
        VerifierProjection hc_down{};
        float *activated_down_out = nullptr;
        DeviceNativeQuantisedMatrixDesc hc_up_weights{};
        PrefillMatrixOperand hc_up_float{}; ///< Non-Absent when hc_up is FP16/BF16/FP32.
        float *read_logits_out = nullptr;
        float *mixed_out = nullptr;

        VerifierProjection wq{};
        VerifierProjection wk{};
        VerifierProjection wv{};
        PrefillMatrixOperand qsa_key_float{};
        VerifierProjection qsa_key_quant{};
        float *qsa_key_out = nullptr;
        PrefillMatrixOperand qsa_query_float{};
        VerifierProjection qsa_query_quant{};
        float *qsa_query_out = nullptr;
        bool qsa_query_ranking_only = false;

        float *Q = nullptr;
        float *fa_gate = nullptr;
        const float *q_norm_gamma = nullptr;
        const float *k_norm_gamma = nullptr;
        float qk_norm_eps = 1e-6f;
        int local_q_heads = 0;
        int local_kv_heads = 0;
        int rotary_dim = 64;
        float rope_neg_log_theta = 0.0f;
        bool skip_k_rope = false;

        const std::int32_t *position_ids_device = nullptr;
        int *d_ring_head = nullptr;
        int *d_cached_tokens = nullptr;
        int kv_token_capacity = 0;

        void *kv_keys_data = nullptr;
        void *kv_values_data = nullptr;
        std::size_t kv_token_stride_bytes = 0;
        std::size_t kv_head_stride_bytes = 0;
        bool kv_is_q8_1 = false;
        llaminar2::kv_hadamard::KVHadamardBasis kv_k_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::None;
        llaminar2::kv_hadamard::KVHadamardBasis kv_v_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::None;

        llaminar2::qwen4exp::QwenSparseReplay *replay_out = nullptr;
        llaminar2::attention::AttentionDeviceParams *row_params_out = nullptr;

        const float *accepted_partial_in = nullptr;
        llaminar2::qwen4exp::QwenSparseTransactionPrior *transaction_prior_out = nullptr;
        llaminar2::qwen4exp::QwenSparsePriorTraffic *prior_traffic_out = nullptr;
        llaminar2::qwen4exp::QwenSparseWorkCounterRow prior_work_counters{};

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[9] = {};

        /// Optional device-resident prefix-tree metadata (nullptr = zero-overhead linear chain).
        const grouped_verifier::VerifierTreeMeta *tree_meta = nullptr;
    };

    /** @brief Complete immutable M = 1..16 QSA / DenseFA Post-Attention Verifier invocation.
     *  When `gpu_partials == nullptr` (`attention_parts == 0`), reads `attn_output` directly (DenseFA mode). */
    struct GroupedVerifierQSAPostInvocation
    {
        int row_capacity = 16;
        const std::int32_t *live_rows = nullptr;
        int local_q_heads = 0;
        int hidden = 2560;
        int attention_parts = 33;
        llaminar2::kv_hadamard::KVHadamardBasis v_hadamard_basis = llaminar2::kv_hadamard::KVHadamardBasis::None;

        const llaminar2::qwen4exp::QwenSparseAttentionPartial *gpu_partials = nullptr;
        const std::int32_t *selected_count = nullptr;
        llaminar2::qwen4exp::QwenSparseAttentionObservation *observations = nullptr;
        const float *fa_gate = nullptr;
        float *attn_output = nullptr;
        VerifierProjection wo{};

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[2] = {};
    };

    [[nodiscard]] inline std::size_t populateCUDAGroupedVerifierQSAPreScratchOffsets(
        int row_capacity, int hidden, int low_rank, std::size_t (&off)[9]) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        std::size_t cur = 0u;
        auto alloc = [&](int idx, std::size_t bytes) { off[idx] = cur; cur = alignUp64(cur + bytes); };
        alloc(0, M * (4u * H) * sizeof(std::int8_t));
        alloc(1, M * (4u * H / 32u) * sizeof(float));
        alloc(2, M * R * sizeof(std::int8_t));
        alloc(3, M * (R / 32u) * sizeof(float));
        alloc(4, M * R * sizeof(std::int8_t));
        alloc(5, M * (R / 32u) * sizeof(float));
        alloc(6, M * H * sizeof(std::int8_t));
        alloc(7, M * (H / 32u) * sizeof(float));
        const std::size_t m1_flat_floats = (row_capacity == 1)
            ? std::max<std::size_t>((4u * H / 32u) * R, (H / 32u) * 10240u)
            : 0u;
        alloc(8, m1_flat_floats * sizeof(float));
        return cur;
    }

    [[nodiscard]] inline std::size_t populateCUDAGroupedVerifierQSAPostScratchOffsets(
        int row_capacity, int local_q_heads, std::size_t (&off)[2]) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t F = static_cast<std::size_t>(local_q_heads) * 256u;
        std::size_t cur = 0u;
        off[0] = cur; cur = alignUp64(cur + M * F * sizeof(std::int8_t));
        off[1] = cur; cur = alignUp64(cur + M * (F / 32u) * sizeof(float));
        return cur;
    }

    [[nodiscard]] inline std::size_t groupedVerifierQSAPreScratchBytes(
        int row_capacity, int hidden, int low_rank) noexcept
    {
        std::size_t off[9]{};
        return populateCUDAGroupedVerifierQSAPreScratchOffsets(row_capacity, hidden, low_rank, off);
    }

    [[nodiscard]] inline std::size_t groupedVerifierQSAPostScratchBytes(
        int row_capacity, int local_q_heads) noexcept
    {
        std::size_t off[2]{};
        return populateCUDAGroupedVerifierQSAPostScratchOffsets(row_capacity, local_q_heads, off);
    }

    struct GroupedVerifierQSAPreAdmission
    {
        GroupedVerifierQSAPreInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        VerifierQSACodebookMode mode = VerifierQSACodebookMode::GeneralCompat;
    };

    struct GroupedVerifierQSAPostAdmission
    {
        GroupedVerifierQSAPostInvocation invocation{};
        NativeCooperativeKernelAdmission native;
        unsigned grid = 0u;
        VerifierQSACodebookMode mode = VerifierQSACodebookMode::GeneralCompat;
    };

    [[nodiscard]] GroupedVerifierQSAPreAdmission prepareCUDAGroupedVerifierQSAPre(
        DeviceId device, GroupedVerifierQSAPreInvocation invocation, std::uint64_t workspace_generation);

    void launchCUDAGroupedVerifierQSAPre(
        const GroupedVerifierQSAPreAdmission &admission, void *stream, std::uint64_t workspace_generation);

    [[nodiscard]] GroupedVerifierQSAPostAdmission prepareCUDAGroupedVerifierQSAPost(
        DeviceId device, GroupedVerifierQSAPostInvocation invocation, std::uint64_t workspace_generation);

    void launchCUDAGroupedVerifierQSAPost(
        const GroupedVerifierQSAPostAdmission &admission, void *stream, std::uint64_t workspace_generation);
} // namespace llaminar2::cuda::grouped_verifier_qsa

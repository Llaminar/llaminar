/**
 * @file ROCmRetainedQSA.h
 * @brief Resident ROCm cooperative QSA Pre-Attention and Post-Attention megakernel ABI.
 *
 * Mirrors CUDARetainedQSA.h for full backend symmetry across all ROCm topologies
 * (4xROCm TP4, 2xROCm+2xCPU TP2, etc.) and all 18 NativeQuantised codebooks plus
 * BF16/FP16/FP32 indexer weights with zero VGPR/SGPR spills.
 */
#pragma once

#include "kernels/attention/AttentionDeviceParams.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "kernels/rocm/gemm/ROCmFullNativeHCFFN.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::retained_qsa
{
    inline constexpr unsigned kMaxROCmRetainedQSAQHeads = 24u;
    inline constexpr unsigned kMaxROCmRetainedQSAKVHeads = 2u;

    /**
     * @brief Compile-time codebook specialization for QSA Pre-Attention.
     *
     * Covers every quantized Unsloth QFN QSA pre-attention mix (`Q8_0` and `Q6_K`);
     * `GeneralAll19` is an explicit slow compatibility layer only.
     */
    enum class QSACodebookMode : std::uint8_t
    {
        AllQ8 = 0,
        AllQ6K,
        GeneralAll19
    };

    /**
     * @brief Compile-time codebook specialization for QSA Post-Attention Wo.
     *
     * Covers every quantized Unsloth QFN QSA output-projection mix (`Q8_0`, `Q6_K`, `Q5_K`);
     * `GeneralAll19` is an explicit slow compatibility layer only.
     */
    enum class QSAPostCodebookMode : std::uint8_t
    {
        Q8 = 0,
        Q6K,
        Q5K,
        GeneralAll19
    };

    /** @brief Classify (wq, wk, wv) codebook IDs into a specialized or compat QSA Pre mode. */
    constexpr QSACodebookMode selectQSAPreCodebookMode(
        std::uint8_t wq_cb, std::uint8_t wk_cb, std::uint8_t wv_cb,
        bool idx_q8_ok = true, bool idx_q6k_ok = true) noexcept
    {
        if (wq_cb == 19u && wk_cb == 19u && wv_cb == 19u && idx_q8_ok)
            return QSACodebookMode::AllQ8;
        if (wq_cb == 8u && wk_cb == 8u && wv_cb == 8u && idx_q6k_ok)
            return QSACodebookMode::AllQ6K;
        return QSACodebookMode::GeneralAll19;
    }

    /** @brief Classify Wo codebook ID into a specialized or compat QSA Post mode. */
    constexpr QSAPostCodebookMode selectQSAPostCodebookMode(std::uint8_t wo_cb) noexcept
    {
        if (wo_cb == 19u) return QSAPostCodebookMode::Q8;
        if (wo_cb == 8u)  return QSAPostCodebookMode::Q6K;
        if (wo_cb == 7u)  return QSAPostCodebookMode::Q5K;
        return QSAPostCodebookMode::GeneralAll19;
    }

    constexpr bool isQSAPreCompatCodebookMode(QSACodebookMode mode) noexcept
    {
        return mode == QSACodebookMode::GeneralAll19;
    }

    constexpr bool isQSAPostCompatCodebookMode(QSAPostCodebookMode mode) noexcept
    {
        return mode == QSAPostCodebookMode::GeneralAll19;
    }

    /** @brief Prepared NativeQuantised projection and its canonical ROCm M1 K-partition count. */
    struct ROCmRetainedQSAProjection
    {
        DeviceNativeQuantisedMatrixDesc weights; ///< Prepared native weight descriptor (any of 18 codebooks).
        float *output = nullptr;                 ///< Public FP32 destination [1, N] (unused for split Wq).
        int k_partitions = 16;                   ///< Exact ROCm serial M1 K-partition count (1..32).
    };

    /** @brief Weight encoding of an indexer key/query projection absorbed into Pre-Attention. */
    enum class ROCmRetainedQSAIndexerFormat : std::uint8_t
    {
        Absent = 0,
        NativeQuantised,
        FP32,
        FP16,
        BF16
    };

    /** @brief Optional indexer projection (qsa_key [128, 2560] or qsa_query [512, 2560]). */
    struct ROCmRetainedQSAIndexerProj
    {
        ROCmRetainedQSAIndexerFormat format = ROCmRetainedQSAIndexerFormat::Absent;
        ROCmRetainedQSAProjection quantised{};
        const void *floating_weights = nullptr;
        float *floating_output = nullptr;
        int n = 0;
        bool ranking_only_guard = false;
    };

    /** @brief Complete Pre-Attention invocation sealed before HIP graph capture. */
    struct ROCmRetainedQSAPreInvocation
    {
        FullNativeHCFFNPrefixArgs prefix;
        ROCmRetainedQSAProjection wq;
        ROCmRetainedQSAProjection wk;
        ROCmRetainedQSAProjection wv;
        ROCmRetainedQSAIndexerProj qsa_key;
        ROCmRetainedQSAIndexerProj qsa_query;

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
        llaminar2::qwen4exp::QwenSparseIndexer indexer{};
        bool has_no_ranking_indexer = false;

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        bool has_previous_write = true;
        bool reserve_coresidency = true;
    };

    /** @brief Complete Post-Attention invocation sealed before HIP graph capture. */
    struct ROCmRetainedQSAPostInvocation
    {
        llaminar2::qwen4exp::QwenSparseAttention attention;
        llaminar2::qwen4exp::QwenSparsePartialCommit commit;
        bool has_commit = false;
        const float *fa_gate = nullptr;
        ROCmRetainedQSAProjection wo;
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        bool reserve_coresidency = true;
    };

    /** @brief Admitted ROCm QSA Pre-Attention megakernel ready for HIP graph capture. */
    struct ROCmRetainedQSAPreAdmission
    {
        ROCmRetainedQSAPreInvocation invocation;
        const void *function = nullptr;
        int device = -1;
        unsigned grid = 0;
        unsigned dynamic_shared_bytes = 0;
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Admitted ROCm QSA Post-Attention megakernel ready for HIP graph capture. */
    struct ROCmRetainedQSAPostAdmission
    {
        ROCmRetainedQSAPostInvocation invocation;
        const void *function = nullptr;
        int device = -1;
        unsigned grid = 0;
        unsigned dynamic_shared_bytes = 0;
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @return Exact scratch byte size required in workspace bank for ROCm QSA megakernels. */
    [[nodiscard]] std::size_t retainedROCmQSAScratchBytes() noexcept;

    /** @brief Validate and admit the spill-free ROCm QSA Pre-Attention kernel. */
    hipError_t prepareROCmRetainedQSAPreAttention(
        const ROCmRetainedQSAPreInvocation &invocation,
        int device,
        ROCmRetainedQSAPreAdmission &admission);

    /** @brief Enqueue the admitted ROCm QSA Pre-Attention megakernel on an exact non-null stream. */
    hipError_t launchROCmRetainedQSAPreAttention(
        const ROCmRetainedQSAPreAdmission &admission,
        hipStream_t stream) noexcept;

    /** @brief Validate and admit the spill-free ROCm QSA Post-Attention kernel. */
    hipError_t prepareROCmRetainedQSAPostAttention(
        const ROCmRetainedQSAPostInvocation &invocation,
        int device,
        ROCmRetainedQSAPostAdmission &admission);

    /** @brief Enqueue the admitted ROCm QSA Post-Attention megakernel on an exact non-null stream. */
    hipError_t launchROCmRetainedQSAPostAttention(
        const ROCmRetainedQSAPostAdmission &admission,
        hipStream_t stream) noexcept;
} // namespace llaminar2::rocm::retained_qsa

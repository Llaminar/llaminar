/**
 * @file ROCmRetainedPrefillQSA.h
 * @brief Resident ROCm cooperative per-layer QSA Pre-Attention & Post-Attention Prefill megakernel ABI.
 *
 * Mirrors ROCmRetainedPrefillGDN.h and ROCmRetainedPrefillHCFFN.h for full
 * persistent megakernel-per-layer coverage across ALL 48 layers of Qwen4Exp
 * (36 GDN + 12 QSA + 48 HC+FFN) on every ROCm topology (4xMI50 TP4, 2xROCm+2xCPU,
 * singleton, etc.).
 *
 * Pre-Attention (`ROCmRetainedPrefillQSAPre`) collapses 15 stages per QSA layer
 * into ONE resident cooperative megakernel (`3 CTAs/CU = 180 CTAs` on MI50):
 *   - Phase 0: qsa_prepare_replay (replay + row_params_out[0..M-1])
 *   - Phase 1: Optional previous HC ResidualWrite + BranchRMSNorm + SingleQ8(norm) + HC Injection
 *   - Phase 2: HC Down (64x64 Q8_0 or all-18-codebook general) + Split-K Reduce + /4-SiLU + 2-term Q8
 *   - Phase 3: HC Up Two-Term (32x64 double-buffered Q8_0 or general) + ResidualRead + SingleQ8(mixed)
 *   - Phase 4: Barrier-free Wq (direct split-to-Q & fa_gate epilogue!) + Wk + Wv (all 18 codebooks)
 *              + qsa_key_proj + optional qsa_query_proj (all 18 codebooks + BF16/FP16/FP32)
 *   - Phase 5: Fused 1-wave64-per-(row, head) Q/K RMSNorm + 64-dim RoPE + FP16 / Hadamard Q8_1 KV ring append
 *              + canonical device ring_head / cached_tokens advance
 *
 * Post-Attention (`ROCmRetainedPrefillQSAPost`) collapses attn_output_gate + SingleQ8
 * + Wo projection (+ Split-K reduce on small chunks) into ONE resident cooperative
 * megakernel supporting all 18 NativeQuantised codebooks with 0B GPU spills.
 */
#pragma once

#include "kernels/attention/AttentionDeviceParams.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/KVHadamardQ81Contract.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::retained_prefill_qsa
{
    /** @brief Weight encoding accepted for prefill QSA projections. */
    enum class WeightEncoding : std::uint8_t
    {
        Absent = 0,
        NativeQuantised = 1,
        FP16 = 2,
        BF16 = 3,
        FP32 = 4,
    };

    /**
     * @brief Compile-time codebook specialization for ROCm persistent prefill QSA Pre-Attention.
     *
     * Covers every quantized Unsloth QFN QSA Pre codebook (Q8_0, Q6_K) plus Q5_K/Q4_K
     * with dedicated 3-CTA/CU zero-spill specializations; `GeneralCompat` is an explicit
     * slow compatibility layer only.
     */
    enum class PrefillQSAPreCodebookMode : std::uint8_t
    {
        Q8Only = 0,
        Q6Fast,
        Q5Fast,
        Q4Fast,
        MixQ4568,
        FloatMix,
        GeneralCompat,
    };

    /** @brief Classify (hc_down, hc_up, wq, wk, wv) codebooks into a specialized or compat prefill QSA Pre mode. */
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
        if (!inj_fast_ok || !key_fast_ok || !query_fast_ok)
            return PrefillQSAPreCodebookMode::GeneralCompat;
        if (hc_down_cb == 19u && hc_up_cb == 19u && wq_cb == wk_cb && wq_cb == wv_cb)
        {
            if (wq_cb == 19u) return PrefillQSAPreCodebookMode::Q8Only;
            if (wq_cb == 8u)  return PrefillQSAPreCodebookMode::Q6Fast;
            if (wq_cb == 7u)  return PrefillQSAPreCodebookMode::Q5Fast;
            if (wq_cb == 5u)  return PrefillQSAPreCodebookMode::Q4Fast;
        }
        const auto isQ4568 = [](std::uint8_t cb) noexcept {
            return cb == 5u || cb == 7u || cb == 8u || cb == 19u;
        };
        if (isQ4568(hc_down_cb) && isQ4568(hc_up_cb) &&
            isQ4568(wq_cb) && isQ4568(wk_cb) && isQ4568(wv_cb))
            return PrefillQSAPreCodebookMode::MixQ4568;
        return PrefillQSAPreCodebookMode::GeneralCompat;
    }

    /** @brief Return whether @p mode uses the explicit slow all-19 compatibility layer. */
    [[nodiscard]] constexpr bool isPrefillQSAPreCompatCodebookMode(PrefillQSAPreCodebookMode mode) noexcept
    {
        return mode == PrefillQSAPreCodebookMode::GeneralCompat;
    }

    /**
     * @brief Compile-time codebook specialization for ROCm persistent prefill QSA Post-Attention (Wo).
     *
     * Covers every quantized Unsloth QFN Wo codebook (Q8_0, Q6_K, Q5_K in UD-IQ1_S) plus Q4_K.
     */
    enum class PrefillQSAPostCodebookMode : std::uint8_t
    {
        Q8Only = 0,
        Q6Fast,
        Q5Fast,
        Q4Fast,
        FloatMix,
        GeneralCompat,
    };

    /** @brief Classify Wo codebook into a specialized or compat prefill QSA Post mode. */
    [[nodiscard]] constexpr PrefillQSAPostCodebookMode selectPrefillQSAPostCodebookMode(
        std::uint8_t wo_cb) noexcept
    {
        if (wo_cb == 19u) return PrefillQSAPostCodebookMode::Q8Only;
        if (wo_cb == 8u)  return PrefillQSAPostCodebookMode::Q6Fast;
        if (wo_cb == 7u)  return PrefillQSAPostCodebookMode::Q5Fast;
        if (wo_cb == 5u)  return PrefillQSAPostCodebookMode::Q4Fast;
        return PrefillQSAPostCodebookMode::GeneralCompat;
    }

    /** @brief Return whether @p mode uses the explicit slow all-19 compatibility layer. */
    [[nodiscard]] constexpr bool isPrefillQSAPostCompatCodebookMode(PrefillQSAPostCodebookMode mode) noexcept
    {
        return mode == PrefillQSAPostCodebookMode::GeneralCompat;
    }

    /** @brief Immutable weight matrix operand (all 18 NativeQuantised codebooks or FP16/BF16/FP32). */
    struct MatrixOperand
    {
        WeightEncoding encoding = WeightEncoding::Absent;
        DeviceNativeQuantisedMatrixDesc quantised{};
        const void *floating_weights = nullptr;
        int n = 0;
        int k = 0;
    };

    /** @brief Complete QSA Pre-Attention prefill invocation sealed before HIP graph capture. */
    struct PrefillQSAPreInvocation
    {
        int row_capacity = 0;                       ///< Captured bucket capacity M (> 1).
        const std::int32_t *live_rows = nullptr;    ///< Device scalar live row count (nullptr => row_capacity).
        int hidden = 2560;                          ///< Model hidden width H (multiple of 64).
        int low_rank = 320;                         ///< HC low-rank width R (multiple of 32).
        float hc_eps = 1e-6f;                       ///< BranchRMSNorm epsilon.

        // Phase 1: Optional previous HC write + BranchRMSNorm + HC Injection
        bool has_previous_write = false;
        ///< Sequence-parallel HC mode: skip Phases 1..3b (preserving Phase 0 replay!) and quantize pre-mixed `mixed_out`.
        bool skip_hc_prefix = false;
        const float *prev_write_residual = nullptr; ///< [M, 4H] FP32 prior trunk.
        const float *prev_write_block = nullptr;    ///< [M, H] FP32 prior block output.
        const float *prev_write_gates = nullptr;    ///< [M, 4] FP32 prior injection gates.
        float *trunk_out = nullptr;                 ///< [M, 4H] FP32 updated trunk (or published input).
        const float *norm_gain = nullptr;           ///< [4H] FP32 BranchRMSNorm gain.
        float *normalized_out = nullptr;            ///< [M, 4H] FP32 normalized output (optional store).
        MatrixOperand injection{};                  ///< [4, 4H] optional HC injection projection.
        float *injection_out = nullptr;             ///< [M, 4] FP32 injection gates output.

        // Phase 2-3: HC Down, HC Up (2-term Q8), ResidualRead
        MatrixOperand hc_down{};                    ///< [R, 4H] NativeQuantised (all 18 codebooks).
        float *raw_down_out = nullptr;              ///< [M, R] FP32 raw down output.
        float *activated_down_out = nullptr;        ///< [M, R] FP32 /4-SiLU down output.
        MatrixOperand hc_up{};                      ///< [4H, R] NativeQuantised (all 18 codebooks) or FP16/BF16/FP32.
        bool hc_up_two_term = true;                 ///< True for TwoTermQ8 quantised hc_up; false for SingleQ8 / FloatingNative.
        float *read_logits_out = nullptr;           ///< [M, 4H] FP32 HC up logits.
        float *mixed_out = nullptr;                 ///< [M, H] FP32 branch-mixed attention input.

        // Phase 4: QKV (all 18 codebooks) + Indexer key/query (all 18 codebooks or BF16/FP16/FP32)
        MatrixOperand wq{};                         ///< [2 * local_q_heads * 256, H] NativeQuantised.
        MatrixOperand wk{};                         ///< [local_kv_heads * 256, H] NativeQuantised.
        MatrixOperand wv{};                         ///< [local_kv_heads * 256, H] NativeQuantised.
        MatrixOperand qsa_key{};                    ///< [128, H] NativeQuantised or BF16/FP16/FP32.
        MatrixOperand qsa_query{};                  ///< [512, H] optional NativeQuantised or BF16/FP16/FP32.
        bool qsa_query_ranking_only = false;        ///< Skip qsa_query when prefix + live_rows <= FirstRankingRow.
        /**
         * @brief Exact 4-token linear commutation pre-pooling for floating `qsa_key`.
         *
         * When true, Phase 4 averages complete 4-token blocks of `mixed_out` on the fly
         * before projecting `W_{k,idx}` (4x reduction in `W_{k,idx}` FLOPs and weight traffic),
         * placing unpooled lead rows at `[0..lead-1]`, pre-pooled complete blocks at
         * `[lead..lead+full_blocks-1]`, and unpooled tail rows at `[live_rows-tail..live_rows-1]`.
         */
        bool prepool_qsa_keys = false;
        /**
         * @brief Track 31B terminal-layer continuation lightcone (`594/595` = `99.83%`).
         *
         * When true (Layer-last ordinary prefill without `compute_all_positions` or MTP
         * prefill hidden consumers), Phases 0-3, `Wk`, `Wv`, `K` norm/RoPE/KV-append, and
         * `qsa_key_proj` still run on ALL `live_rows` to populate KV and indexer caches,
         * while `Wq`, `qsa_query_proj` (retaining exact `qry_sk(live_rows)`), and `Q`
         * norm/RoPE run ONLY on `row = live_rows - 1` (0 differing FP32 bits!).
         */
        bool terminal_row_only = false;

        float *Q = nullptr;                         ///< [M, local_q_heads * 256] FP32 prepared Q.
        float *fa_gate = nullptr;                   ///< [M, local_q_heads * 256] FP32 attention gate.
        float *K = nullptr;                         ///< [M, local_kv_heads * 256] FP32 prepared K.
        float *V = nullptr;                         ///< [M, local_kv_heads * 256] FP32 V.
        float *qsa_key_out = nullptr;               ///< [M, 128] FP32 raw indexer key.
        float *qsa_query_out = nullptr;             ///< [M, 512] FP32 optional raw indexer query.

        // Phase 5: Q/K RMSNorm + RoPE + FP16 KV Ring Append + Replay publication
        const float *q_norm_gamma = nullptr;        ///< [256] optional FP32 Q RMSNorm gain.
        const float *k_norm_gamma = nullptr;        ///< [256] optional FP32 K RMSNorm gain.
        float qk_norm_eps = 1e-6f;
        int local_q_heads = 0;
        int local_kv_heads = 0;
        int rotary_dim = 64;
        float rope_neg_log_theta = 0.0f;
        bool skip_k_rope = false;
        /**
         * @brief Direct-to-FP16 / Hadamard-Q8_1 KV staging contract (`K4a`: 36 GiB -> 6 GiB, -83.33% traffic).
         *
         * When true (no external consumer of intermediate FP32 `K`/`V`), Phase 4 fuses
         * `Wk -> per-head RMSNorm -> RoPE -> direct NT FP16/Q8_1 ring store` and `Wv -> direct
         * NT FP16/Q8_1 ring store`, while Phase 5 normalizes/rotates only Q heads and advances
         * `d_ring_head` / `d_cached_tokens`. `K` and `V` pointers may be null when true.
         */
        bool direct_fp16_kv_only = false;
        bool kv_is_q8_1 = false;                           ///< True when writing canonical Hadamard Q8_1Block rows.
        llaminar2::kv_hadamard::KVHadamardBasis kv_k_hadamard_basis =
            llaminar2::kv_hadamard::KVHadamardBasis::None; ///< Canonical Hadamard basis for Q8_1 key bank.
        llaminar2::kv_hadamard::KVHadamardBasis kv_v_hadamard_basis =
            llaminar2::kv_hadamard::KVHadamardBasis::None; ///< Canonical Hadamard basis for Q8_1 value bank.

        const std::int32_t *position_ids_device = nullptr; ///< [M] device positions (nullptr => first_position + row).
        int first_position = 0;                            ///< Contiguous start position when position_ids_device == nullptr.
        int *d_ring_head = nullptr;                        ///< Canonical device ring_head cursor.
        int *d_cached_tokens = nullptr;                    ///< Canonical device cached_tokens count.
        int kv_token_capacity = 0;                         ///< Ring capacity (max_seq_len).

        void *kv_keys_data = nullptr;                      ///< Native FP16 or Q8_1 KV key bank base pointer.
        void *kv_values_data = nullptr;                    ///< Native FP16 or Q8_1 KV value bank base pointer.
        std::size_t kv_token_stride_bytes = 0;             ///< Byte stride between consecutive KV tokens.
        std::size_t kv_head_stride_bytes = 0;              ///< Byte stride between consecutive KV heads.

        llaminar2::qwen4exp::QwenSparseReplay *replay_out = nullptr;
        llaminar2::attention::AttentionDeviceParams *row_params_out = nullptr;

        // Serial-graph-family overlaid scratch bank
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::uint32_t scratch_off[11] = {};                ///< Pre-baked 64B-aligned byte offsets (filled by prepare).
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Complete QSA Post-Attention prefill invocation sealed before HIP graph capture. */
    struct PrefillQSAPostInvocation
    {
        int row_capacity = 0;                       ///< Captured bucket capacity M (> 1).
        const std::int32_t *live_rows = nullptr;    ///< Device scalar live row count (nullptr => row_capacity).
        int hidden = 2560;                          ///< Output hidden width H (multiple of 64).
        int feature_dim = 1536;                     ///< Input width local_q_heads * 256 (multiple of 64).

        float *attn_in_out = nullptr;               ///< [M, feature_dim] FP32 attention output (gated in-place).
        const float *fa_gate = nullptr;             ///< [M, feature_dim] FP32 sigmoid gate logits.
        MatrixOperand wo{};                         ///< [H, feature_dim] NativeQuantised (all 18 codebooks).
        float *wo_out = nullptr;                    ///< [M, H] FP32 Wo projection output.
        /**
         * @brief Track 31B terminal-layer continuation lightcone (`594/595`).
         *
         * When true, gates/quantizes ONLY `row = live_rows - 1`, runs `Wo` with `M=1`
         * preserving the exact `selectWoSplitK(live_rows, ...)` K-reduction schedule,
         * and writes the terminal row directly into `wo_out[0 .. H-1]` (row 0).
         */
        bool terminal_row_only = false;

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::uint32_t scratch_off[4] = {};          ///< Pre-baked 64B-aligned byte offsets (filled by prepare).
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Admitted ROCm QSA Pre-Attention prefill megakernel ready for HIP graph capture. */
    struct PrefillQSAPreAdmission
    {
        PrefillQSAPreInvocation invocation{};
        const void *function = nullptr;
        int device = -1;
        unsigned grid = 0;
        bool general_codebooks = false;
    };

    /** @brief Admitted ROCm QSA Post-Attention prefill megakernel ready for HIP graph capture. */
    struct PrefillQSAPostAdmission
    {
        PrefillQSAPostInvocation invocation{};
        const void *function = nullptr;
        int device = -1;
        unsigned grid = 0;
        bool general_codebooks = false;
    };

    /** @brief Compute exact overlaid scratch byte requirement for Pre-Attention prefill. */
    [[nodiscard]] std::size_t retainedROCmPrefillQSAPreScratchBytes(
        int row_capacity,
        int hidden,
        int low_rank) noexcept;

    /** @brief Compute exact overlaid scratch byte requirement for Post-Attention prefill. */
    [[nodiscard]] std::size_t retainedROCmPrefillQSAPostScratchBytes(
        int row_capacity,
        int hidden,
        int feature_dim) noexcept;

    /** @brief Validate geometry/codebooks, query resident occupancy, and seal Pre-Attention admission. */
    hipError_t prepareROCmRetainedPrefillQSAPre(
        const PrefillQSAPreInvocation &invocation,
        int device,
        PrefillQSAPreAdmission &admission);

    /** @brief Enqueue the admitted persistent Pre-Attention prefill megakernel on an exact non-null stream. */
    hipError_t launchROCmRetainedPrefillQSAPre(
        const PrefillQSAPreAdmission &admission,
        hipStream_t stream) noexcept;

    /** @brief Validate geometry/codebooks, query resident occupancy, and seal Post-Attention admission. */
    hipError_t prepareROCmRetainedPrefillQSAPost(
        const PrefillQSAPostInvocation &invocation,
        int device,
        PrefillQSAPostAdmission &admission);

    /** @brief Enqueue the admitted persistent Post-Attention prefill megakernel on an exact non-null stream. */
    hipError_t launchROCmRetainedPrefillQSAPost(
        const PrefillQSAPostAdmission &admission,
        hipStream_t stream) noexcept;

    /**
     * @brief Complete Layer-1 PLE prefill invocation sealed before HIP graph capture.
     *
     * Collapses 7 per-layer embedding stages (key proj, value proj, key_norm, query_norm,
     * gate, conv_norm, convolution) into ONE persistent cooperative megakernel with:
     *   - Exact live-row trimming (`0..live_rows-1` only, eliminating padded bucket rows),
     *   - Exact 16-tuple n-gram deduplication (`U <= live_rows` unique key/value projections
     *     and key normalizations with 0 differing FP32 bits),
     *   - Single-Q8 embedding quantization shared across `W_key` and `W_value`, and
     *   - Complete codebook coverage (fast `Q8_0` shard + universal all-19 & floating shard).
     */
    struct PrefillPLEInvocation
    {
        int row_capacity = 0;                       ///< Captured bucket capacity M (> 1).
        const std::int32_t *live_rows = nullptr;    ///< Device scalar live row count (nullptr => row_capacity).
        int hidden = 2560;                          ///< Model hidden width H (multiple of 64).
        float eps = 1e-6f;                          ///< BranchRMSNorm epsilon.

        const std::int64_t *ngram_ids = nullptr;    ///< [M, 16] optional n-gram IDs for exact 16-tuple dedup.
        const float *embedding = nullptr;           ///< [M, H] FP32 lexical lookup embedding.
        MatrixOperand w_key{};                      ///< [4H, H] NativeQuantised or FP16/BF16/FP32.
        MatrixOperand w_value{};                    ///< [H, H] NativeQuantised or FP16/BF16/FP32.
        int key_bpp = 0;                            ///< Exact serial-M1 K32 blocks/partition for w_key (0 => single partition).
        int value_bpp = 0;                          ///< Exact serial-M1 K32 blocks/partition for w_value (0 => single partition).

        const float *key_norm_gain = nullptr;       ///< [4H] FP32 key BranchRMSNorm gain.
        const float *query_norm_gain = nullptr;     ///< [4H] FP32 query BranchRMSNorm gain.
        const float *conv_norm_gain = nullptr;      ///< [4H] FP32 conv BranchRMSNorm gain.
        const float *conv_weights = nullptr;        ///< [4H, 4] FP32 dilated conv1d weights.
        const float *prior_conv_history = nullptr;  ///< [9, 4H] FP32 accepted prior conv history.

        float *key_buf = nullptr;                   ///< [M, 4H] FP32 scratch/out (stores U unique normalized keys).
        float *value_buf = nullptr;                 ///< [M, H] FP32 scratch/out (stores U unique values).
        float *gated_buf = nullptr;                 ///< [M, 4H] FP32 scratch/out (stores live gated values).
        float *normalized_out = nullptr;            ///< [M, 4H] FP32 normalized output consumed by conv commit.
        float *trunk_in_out = nullptr;              ///< [M, 4H] FP32 residual trunk updated in place.

        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::uint32_t scratch_off[6] = {};          ///< Pre-baked 64B-aligned byte offsets (filled by prepare).
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Admitted ROCm persistent Layer-1 PLE prefill megakernel ready for HIP graph capture. */
    struct PrefillPLEAdmission
    {
        PrefillPLEInvocation invocation{};
        const void *function = nullptr;
        int device = -1;
        unsigned grid = 0;
        bool general_codebooks = false;
    };

    /** @brief Compute exact overlaid scratch byte requirement for persistent Layer-1 PLE prefill. */
    [[nodiscard]] std::size_t retainedROCmPrefillPLEScratchBytes(
        int row_capacity,
        int hidden) noexcept;

    /** @brief Validate geometry/codebooks, query resident occupancy, and seal PLE admission. */
    hipError_t prepareROCmRetainedPrefillPLE(
        const PrefillPLEInvocation &invocation,
        int device,
        PrefillPLEAdmission &admission);

    /** @brief Enqueue the admitted persistent Layer-1 PLE prefill megakernel on an exact non-null stream. */
    hipError_t launchROCmRetainedPrefillPLE(
        const PrefillPLEAdmission &admission,
        hipStream_t stream) noexcept;
} // namespace llaminar2::rocm::retained_prefill_qsa

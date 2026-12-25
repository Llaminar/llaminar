/**
 * @file ROCmRetainedPrefillGDN.h
 * @brief Persistent cooperative per-layer ROCm Pre-Attention Full GDN Prefill megakernel ABI.
 *
 * Replaces an entire participant-local GDN prefill pre-attention chain
 * (previous HC residual write, branch RMSNorm, injection projection, HC down/up
 * two-term Q8 projections, residual read, GDN QKV/Z/alpha/beta projections,
 * causal ShortConv1d + SiLU + compact Q/K L2-norm, GDN recurrence [chunkwise WY
 * for live_rows >= 192 and exact serial per-head recurrence for live_rows < 192],
 * GatedRMSNorm + SingleQ8, and ssm_out projection) with ONE resident cooperative
 * kernel launch per GDN layer.
 *
 * Supports ALL 18 NativeQuantised codebooks via the general codebook entry point
 * plus a zero-spill 3-CTA/CU Q8_0 fast entry point, as well as FP16/BF16/FP32
 * alpha/beta and FP32 injection weights across arbitrary TP topologies.
 */
#pragma once

#include "kernels/common/GatedNormActivation.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::retained_prefill_gdn
{
    /** @brief Encoding of a scalar/floating or NativeQuantised projection weight matrix. */
    enum class WeightEncoding : std::uint8_t
    {
        Absent = 0,
        NativeQuantised,
        FP16,
        BF16,
        FP32
    };

    /**
     * @brief Compile-time codebook specialization for ROCm persistent prefill GDN megakernels.
     *
     * Covers every quantized Unsloth QFN (w_qkv/w_z, ssm_out) codebook combination plus
     * Q4_K dense pairs with dedicated 3-CTA/CU zero-spill specializations; `GeneralCompat`
     * is an explicit slow compatibility layer only.
     */
    enum class PrefillGDNCodebookMode : std::uint8_t
    {
        Q8Only = 0,
        Q6_Q8,
        Q6_Q6,
        Q8_Q6,
        Q5_Q8,
        Q5_Q5,
        Q6_Q5,
        Q5Q6_Q8,
        Q5Q6_Q5,
        Q8Q6_Q8,
        Q4_Q8,
        Q4_Q4,
        MixQ4568,
        FloatMix,
        GeneralCompat,
    };

    /** @brief Classify (hc_down, hc_up, w_qkv, w_z, ssm_out) codebooks into a specialized or compat prefill GDN mode. */
    [[nodiscard]] constexpr PrefillGDNCodebookMode selectPrefillGDNCodebookMode(
        std::uint8_t hc_down_cb,
        std::uint8_t hc_up_cb,
        std::uint8_t qkv_cb,
        std::uint8_t z_cb,
        std::uint8_t ssm_out_cb,
        bool common_fast_ok = true) noexcept
    {
        if (!common_fast_ok)
            return PrefillGDNCodebookMode::GeneralCompat;
        if (hc_down_cb == 19u && hc_up_cb == 19u)
        {
            if (qkv_cb == 7u && z_cb == 8u && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q5Q6_Q8;
            if (qkv_cb == 7u && z_cb == 8u && ssm_out_cb == 7u)  return PrefillGDNCodebookMode::Q5Q6_Q5;
            if (qkv_cb == 19u && z_cb == 8u && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q8Q6_Q8;
            if (qkv_cb == z_cb)
            {
                if (qkv_cb == 19u && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q8Only;
                if (qkv_cb == 8u  && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q6_Q8;
                if (qkv_cb == 8u  && ssm_out_cb == 8u)  return PrefillGDNCodebookMode::Q6_Q6;
                if (qkv_cb == 19u && ssm_out_cb == 8u)  return PrefillGDNCodebookMode::Q8_Q6;
                if (qkv_cb == 7u  && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q5_Q8;
                if (qkv_cb == 7u  && ssm_out_cb == 7u)  return PrefillGDNCodebookMode::Q5_Q5;
                if (qkv_cb == 8u  && ssm_out_cb == 7u)  return PrefillGDNCodebookMode::Q6_Q5;
                if (qkv_cb == 5u  && ssm_out_cb == 19u) return PrefillGDNCodebookMode::Q4_Q8;
                if (qkv_cb == 5u  && ssm_out_cb == 5u)  return PrefillGDNCodebookMode::Q4_Q4;
            }
        }
        const auto isQ4568 = [](std::uint8_t cb) noexcept {
            return cb == 5u || cb == 7u || cb == 8u || cb == 19u;
        };
        if (isQ4568(hc_down_cb) && isQ4568(hc_up_cb) &&
            isQ4568(qkv_cb) && isQ4568(z_cb) && isQ4568(ssm_out_cb))
            return PrefillGDNCodebookMode::MixQ4568;
        return PrefillGDNCodebookMode::GeneralCompat;
    }

    /** @brief Return whether @p mode uses the explicit slow all-19 compatibility layer. */
    [[nodiscard]] constexpr bool isPrefillGDNCompatCodebookMode(PrefillGDNCodebookMode mode) noexcept
    {
        return mode == PrefillGDNCodebookMode::GeneralCompat;
    }

    /** @brief Immutable prepared projection operand borrowed for one prefill megakernel phase. */
    struct PrefillProjectionOperand
    {
        WeightEncoding encoding = WeightEncoding::Absent;
        DeviceNativeQuantisedMatrixDesc quantised{}; ///< Valid when encoding == NativeQuantised (any of 18 codebooks).
        const void *floating_weights = nullptr;      ///< Valid when encoding == FP16/BF16/FP32, row-major [N, K].
        int n = 0;                                   ///< Output columns.
        int k = 0;                                   ///< Input features.
    };

    /**
     * @brief Complete immutable participant-local prefill GDN invocation sealed before capture.
     *
     * Passed by value to the persistent cooperative kernel so AMDGPU loads each
     * phase's pointers on demand from constant kernarg memory instead of holding
     * all phase pointers live across grid barriers (guaranteeing 0B spills).
     */
    struct PrefillGDNInvocation
    {
        // Active geometry & live row count authority
        int row_capacity = 0;             ///< Captured prefill bucket capacity (e.g. 512 or 128).
        const std::int32_t *live_rows = nullptr; ///< Device-owned live token count; null => row_capacity.
        int hidden = 2560;                ///< Model hidden width H (branch width).
        int low_rank = 320;               ///< Hyperconnection bottleneck width R.
        float hc_eps = 1e-6f;             ///< Hyperconnection BranchRMSNorm epsilon.

        // Phase 1: Optional previous HC write + BranchRMSNorm + Injection
        bool has_previous_write = false;
        ///< Sequence-parallel HC mode: skip Phases 1..3b and quantize pre-mixed `mixed_out` directly.
        bool skip_hc_prefix = false;
        const float *prev_write_residual = nullptr; ///< [M, 4H] FP32 retained residual.
        const float *prev_write_block = nullptr;    ///< [M, H] FP32 previous block output.
        const float *prev_write_gates = nullptr;    ///< [M, 4] FP32 previous injection logits.
        float *trunk_out = nullptr;                 ///< [M, 4H] FP32 trunk (input when !has_previous_write, output when has_previous_write).
        const float *norm_gain = nullptr;           ///< [4H] FP32 BranchRMSNorm gain.
        float *normalized_out = nullptr;            ///< [M, 4H] FP32 normalized branches.
        PrefillProjectionOperand injection{};       ///< Optional [4, 4H] injection projection (FP32 or NativeQuantised).
        float *injection_out = nullptr;             ///< [M, 4] FP32 exported injection logits.

        // Phase 2-3: HC Down (/4-SiLU + 2-term Q8) + HC Up + ResidualRead
        PrefillProjectionOperand hc_down{};         ///< [R, 4H] NativeQuantised (all 18 codebooks).
        float *raw_down_out = nullptr;              ///< [M, R] FP32 raw down projection output.
        float *activated_down_out = nullptr;        ///< [M, R] FP32 /4-SiLU activated down output (may alias raw_down_out).
        PrefillProjectionOperand hc_up{};           ///< [4H, R] NativeQuantised (all 18 codebooks) or FP16/BF16/FP32.
        bool hc_up_two_term = true;                 ///< True for TwoTermQ8 quantised hc_up; false for SingleQ8 / FloatingNative.
        float *read_logits_out = nullptr;           ///< [M, 4H] FP32 HC up logits.
        float *mixed_out = nullptr;                 ///< [M, H] FP32 branch-mixed hidden output.

        // Phase 4: GDN Projections (QKV + Z + alpha + beta)
        PrefillProjectionOperand w_qkv{};           ///< [N_qkv, H] NativeQuantised (all 18 codebooks).
        PrefillProjectionOperand w_z{};             ///< [N_z, H] NativeQuantised (all 18 codebooks).
        PrefillProjectionOperand w_a{};             ///< [n_v_heads, H] FP16/BF16/FP32/NativeQuantised.
        PrefillProjectionOperand w_b{};             ///< [n_v_heads, H] FP16/BF16/FP32/NativeQuantised.
        float *qkv_out = nullptr;                   ///< [M, N_qkv] FP32 raw QKV projection.
        float *z_out = nullptr;                     ///< [M, N_z] FP32 Z gate projection.
        float *a_out = nullptr;                     ///< [M, n_v_heads] FP32 raw alpha projection.
        float *b_out = nullptr;                     ///< [M, n_v_heads] FP32 raw beta projection.

        // Phase 5-6: ShortConv1d (k=4) + SiLU + Compact Q/K L2Norm + GDN Recurrence + GatedRMSNorm
        const float *conv_weight = nullptr;         ///< [N_qkv, 4] FP32 causal conv weights.
        const float *conv_bias = nullptr;           ///< Optional [N_qkv] FP32 conv bias.
        float *conv_state = nullptr;                ///< Cache-owned [N_qkv, 3] FP32 conv state (updated in-place).
        float *gdn_recurrence_in = nullptr;         ///< [M, N_qkv] FP32 post-conv SiLU output.
        const float *A_log = nullptr;               ///< [n_v_heads] FP32 pre-negated log decay.
        const float *dt_bias = nullptr;             ///< [n_v_heads] FP32 gate bias.
        float *recurrence_state = nullptr;          ///< Cache-owned [n_v_heads, 128, 128] ValueMajor state (updated in-place).
        float *attn_output = nullptr;               ///< [M, N_z] FP32 gated-normed recurrence output.
        const float *ssm_norm_gamma = nullptr;      ///< [128] FP32 per-head RMSNorm gain.
        float ssm_norm_eps = 1e-6f;
        bool ssm_norm_subtract_one = false;
        GatedNormActivation ssm_norm_activation = GatedNormActivation::SiLU;
        int n_k_heads = 0;                          ///< Local key/query heads (e.g. 4 on TP4).
        int n_v_heads = 0;                          ///< Local value heads (e.g. 12 on TP4).
        int global_v_offset = 0;                    ///< Global head offset for modular Q/K mapping (0 on packed TP).
        bool use_qk_l2norm = true;
        ///< Internal optimization: skip unread attn_output FP32 HBM stores when fused WY 6c+6d writes gdn_out_q8 directly.
        bool skip_attn_output_store = false;

        // Phase 7: GDN ssm_out projection
        PrefillProjectionOperand ssm_out{};         ///< [H, N_z] NativeQuantised (all 18 codebooks).
        float *attn_proj_out = nullptr;             ///< [M, H] FP32 output ready for TP AllReduce.

        // Shared serial-graph-family scratch workspace (overlaid across sequential phases)
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[20]{}; ///< Pre-baked byte offsets populated by prepareROCmRetainedPrefillGDN.

        // IQ lookup tables for IQ1/IQ2/IQ3/IQ4 codebooks in the general entry point
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Admitted ROCm prefill GDN persistent megakernel sealed before HIP graph capture. */
    struct PrefillGDNAdmission
    {
        PrefillGDNInvocation invocation{};
        const void *function = nullptr;
        int device = -1;
        unsigned grid = 0;
        bool general_codebooks = false;
    };

    /**
     * @brief Compute exact overlaid scratch byte size needed in the serial-family workspace bank.
     * @param row_capacity Maximum captured prefill bucket rows (e.g. 512).
     * @param hidden Branch hidden width H (e.g. 2560).
     * @param low_rank HC bottleneck width R (e.g. 320).
     * @param n_k_heads Local GDN key/query head count.
     * @param n_v_heads Local GDN value head count.
     * @return Total 64-byte-aligned scratch byte requirement.
     */
    [[nodiscard]] std::size_t retainedROCmPrefillGDNScratchBytes(
        int row_capacity,
        int hidden,
        int low_rank,
        int n_k_heads,
        int n_v_heads) noexcept;

    /**
     * @brief Validate geometry/codebooks, resolve resident occupancy, and admit the spill-free kernel.
     * @param invocation Complete immutable invocation binding.
     * @param device ROCm device ordinal.
     * @param admission Out parameter populated with exact kernel pointer and resident grid size.
     * @return hipSuccess on valid admission, error status otherwise.
     */
    hipError_t prepareROCmRetainedPrefillGDN(
        const PrefillGDNInvocation &invocation,
        int device,
        PrefillGDNAdmission &admission);

    /**
     * @brief Enqueue the admitted persistent prefill GDN megakernel on an exact non-null stream.
     * @param admission Sealed admission from @ref prepareROCmRetainedPrefillGDN.
     * @param stream Exact non-null HIP stream (capture-safe, zero allocations/syncs).
     * @return HIP launch error status.
     */
    hipError_t launchROCmRetainedPrefillGDN(
        const PrefillGDNAdmission &admission,
        hipStream_t stream) noexcept;
} // namespace llaminar2::rocm::retained_prefill_gdn

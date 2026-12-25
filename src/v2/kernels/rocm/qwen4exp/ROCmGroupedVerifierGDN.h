/**
 * @file ROCmGroupedVerifierGDN.h
 * @brief Persistent cooperative per-layer ROCm Grouped MTP Verifier GDN megakernel ABI.
 *
 * Collapses an entire participant-local GDN verifier layer (optional previous HC
 * residual write, BranchRMSNorm, injection, HC down/up TwoTermQ8, residual read,
 * GDN QKV/Z/alpha/beta projections, causal ShortConv1d with speculative snapshot
 * capture, ValueMajor GDN recurrence with ExactCorrections compact retention,
 * GatedRMSNorm + SingleQ8, and ssm_out projection) into ONE resident cooperative
 * kernel launch with 0-ULP serial-M1 equivalence across all 19 NativeQuantised
 * codebooks and FP16/BF16/FP32 floating operands.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierCommon.cuh"
#include "kernels/common/GatedNormActivation.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/gdn/GDNDenseCompactSnapshots.h"

#include <hip/hip_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_gdn
{
    using grouped_verifier::VerifierHCPrefixArgs;
    using grouped_verifier::VerifierMatrixOperand;
    using grouped_verifier::WeightEncoding;

    /** @brief Complete immutable grouped verifier GDN invocation sealed before capture. */
    struct GroupedVerifierGDNInvocation
    {
        // Active geometry & live row count authority
        int row_capacity = 0; ///< Captured verifier row capacity (2..16).
        const std::int32_t *live_rows = nullptr; ///< Device-owned live row count (0..row_capacity).
        const grouped_verifier::VerifierPrefixTreeMetadata *tree_metadata = nullptr; ///< Optional device-owned tree topology (null => chain).

        // Phases 1-3: HC Prefix
        VerifierHCPrefixArgs hc{};

        // Phase 4: GDN Projections (QKV + Z + alpha + beta)
        VerifierMatrixOperand w_qkv{};
        VerifierMatrixOperand w_z{};
        VerifierMatrixOperand w_a{};
        VerifierMatrixOperand w_b{};
        float *qkv_out = nullptr; ///< [M, N_qkv]
        float *z_out = nullptr;   ///< [M, N_z]
        float *a_out = nullptr;   ///< [M, n_v_heads]
        float *b_out = nullptr;   ///< [M, n_v_heads]

        // Phase 5: Causal ShortConv1d (k=4) with read-only live conv_state + per-row snapshot capture
        const float *conv_weight = nullptr;      ///< [N_qkv, 4]
        const float *conv_bias = nullptr;        ///< Optional [N_qkv]
        const float *conv_state = nullptr;       ///< Live [N_qkv, 3] (read-only when conv_snapshots != nullptr)
        float *conv_state_mut = nullptr;         ///< In-place live [N_qkv, 3] update when conv_snapshots == nullptr
        float *conv_snapshots = nullptr;         ///< [M, conv_snapshot_stride] per-row post-conv history (null => in-place)
        int conv_snapshot_stride = 0;            ///< Stride in floats (>= N_qkv * 3)
        float *gdn_recurrence_in = nullptr;      ///< [M, N_qkv]

        // Phase 6: ValueMajor GDN Recurrence + ExactCorrections compact retention (or in-place when storage == nullptr) + GatedRMSNorm
        const float *A_log = nullptr;            ///< [n_v_heads]
        const float *dt_bias = nullptr;          ///< [n_v_heads]
        float *rec_state_mut = nullptr;          ///< In-place live [n_v_heads, 128, 128] update when compact_transaction.storage == nullptr
        gdn::GDNDenseCompactTransaction compact_transaction{
            .geometry = gdn::GDNDenseCompactGeometry(1, 128, 128, 1, 1),
            .initial_state = nullptr,
            .storage = nullptr,
            .storage_floats = 0u,
            .generation = 0u,
            .layout = GDNRecurrenceStateLayout::ValueMajorKeyContiguous,
            .arithmetic = gdn::GDNDenseCompactArithmetic::ROCmFourPartFusedUpdateV1,
            .encoding = gdn::GDNDenseCompactEncoding::ExactCorrectionsV1}; ///< Pre-validated ExactCorrections bank
        float *attn_output = nullptr;            ///< [M, N_z]
        const float *ssm_norm_gamma = nullptr;   ///< [128]
        float ssm_norm_eps = 1e-6f;
        bool ssm_norm_subtract_one = false;
        GatedNormActivation ssm_norm_activation = GatedNormActivation::SiLU;
        int n_k_heads = 0;
        int n_v_heads = 0;
        int global_v_offset = 0;
        bool use_qk_l2norm = true;

        // Phase 7: ssm_out [H, N_z] -> attn_proj [M, H]
        VerifierMatrixOperand w_out{};
        float *attn_proj_out = nullptr; ///< [M, H]
        bool inline_out_peer_push_enabled = false; ///< Fused Mode-1 P==4 inline PeerPush AR on attn_proj_out (last-CTA epilogue).
        PeerPushBinding inline_out_peer_push{};

        // Workspace scratch & IQ tables
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        NativeEmbeddingIQTables iq_tables{};
    };

    /** @brief Frozen launch plan admitted once before HIP graph capture. */
    struct GroupedVerifierGDNAdmission
    {
        GroupedVerifierGDNInvocation invocation{};
        const void *function = nullptr;
        unsigned grid_blocks = 0;
        unsigned block_threads = 256;
        int device_ordinal = -1;
    };

    /** @brief Compute required SerialGraphFamily scratch bytes for one verifier GDN layer. */
    [[nodiscard]] std::size_t groupedVerifierGDNScratchBytes(
        int row_capacity, int hidden, int low_rank, int n_v_heads) noexcept;

    /** @brief Resolve exact launch geometry and bind IQ tables before capture. */
    [[nodiscard]] hipError_t prepareROCmGroupedVerifierGDN(
        const GroupedVerifierGDNInvocation &invocation,
        int device_ordinal,
        GroupedVerifierGDNAdmission &admission) noexcept;

    /** @brief Launch the admitted persistent cooperative GDN verifier megakernel on an exact stream. */
    [[nodiscard]] hipError_t launchROCmGroupedVerifierGDN(
        const GroupedVerifierGDNAdmission &admission,
        hipStream_t stream) noexcept;

} // namespace llaminar2::rocm::grouped_verifier_gdn

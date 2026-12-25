/**
 * @file ROCmRetainedPrefillSPHC.h
 * @brief Persistent cooperative ROCm Row-Local Sequence-Parallel HyperConnections megakernel ABI (0-ULP, 0B spills).
 *
 * Executes one participant's contiguous row slice `[r_start, r_end)` (`r_count <= ceil(M/P)`)
 * of HyperConnections (`ResidualWrite + BranchRMSNorm + Injection + HCDown + /4-SiLU +
 * TwoTermQ8 + HCUp + ResidualRead -> local_mixed_out`) between `PeerPushReduceScatterRows`
 * and `PeerPushAllGatherRowsFP32`, matching the exact floating-point quantization, Split-K,
 * and reduction trees of `ROCmRetainedPrefill{GDN,QSA,HCFFN}` (`0-ULP`) across all 19
 * NativeQuantised codebooks with zero register spills on `gfx906` and `gfx1100`.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/NativeEmbeddingIQTables.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::retained_prefill_sp_hc
{
    /** @brief Encoding of an HC weight matrix operand. */
    enum class WeightEncoding : std::uint8_t
    {
        Absent = 0,
        NativeQuantised,
        FP16,
        BF16,
        FP32
    };

    /** @brief Downstream site kind governing exact 0-ULP quantization and Split-K parity. */
    enum class SPHCSiteKind : std::uint8_t
    {
        GDN = 0,   ///< Matches ROCmRetainedPrefillGDN (canonical FP16 Q8 scales, down_sk=6, 32x32K4 short).
        QSA = 1,   ///< Matches ROCmRetainedPrefillQSA (FP32 Q8 scales, down_sk=(L<=128?12:6), 32x64K2 short).
        HCFFN = 2  ///< Matches ROCmRetainedPrefillHCFFN (canonical FP16 Q8 scales, down_sk=6, 32x32K4 short, opt IQ4_NL).
    };

    /** @brief Immutable prepared weight matrix operand. */
    struct MatrixOperand
    {
        WeightEncoding encoding = WeightEncoding::Absent;
        DeviceNativeQuantisedMatrixDesc quantised{};
        const void *floating_weights = nullptr;
        int n = 0;
        int k = 0;
    };

    /** @brief Immutable per-site ROCm Sequence-Parallel HC invocation sealed before capture. */
    struct PrefillSPHCInvocation
    {
        int row_capacity = 0;                     ///< Global prefill bucket capacity M.
        int local_row_capacity = 0;               ///< ceil(M / P).
        int rank = 0;                             ///< TP rank r in [0, P).
        int participants = 1;                     ///< TP degree P >= 2.
        const std::int32_t *live_rows = nullptr;  ///< Device-owned global live row count L; null => row_capacity.
        int hidden = 2560;                        ///< Model hidden width H.
        int low_rank = 320;                       ///< HC bottleneck width R.
        float hc_eps = 1e-6f;
        SPHCSiteKind site_kind = SPHCSiteKind::GDN;
        bool write_only = false;                  ///< Terminal L47 FFN write-only mode before final 4H trunk AllGather.
        bool read_global_trunk_offset = false;    ///< sp_first entry: read prev_write_residual + r_start * 4H into trunk_out.
        bool read_global_block_offset = false;    ///< Already-reduced global [M, H] block (e.g. ExpertOverlay RFG): read prev_write_block + r_start * H.
        bool iq4nl_hc_fast = false;               ///< True when HCFFN baseline uses ShardIQd fast IQ4_NL HC arithmetic.

        // Phase 1: Optional HC write + BranchRMSNorm + Injection
        bool has_previous_write = false;
        const float *prev_write_residual = nullptr; ///< [local_cap, 4H] (or [M, 4H] when read_global_trunk_offset).
        const float *prev_write_block = nullptr;    ///< [local_cap, H] reduced local block from PeerPushReduceScatter.
        const float *prev_write_gates = nullptr;    ///< [local_cap, 4] previous site's local write gates.
        float *trunk_out = nullptr;                 ///< [local_cap, 4H] local trunk shard.
        const float *hc_norm_gain = nullptr;        ///< [4H] FP32 branch norm gain.
        float *hc_normalized_out = nullptr;         ///< Optional [local_cap, 4H] compat normalized scratch.
        MatrixOperand hc_injection{};               ///< Optional [4, 4H] injection projection.
        float *hc_injection_out = nullptr;          ///< [local_cap, 4] exported local write gates.

        // Phase 2-3: HC Down + /4-SiLU + TwoTermQ8 + HC Up + ResidualRead -> local_mixed_out
        MatrixOperand hc_down{};                    ///< [R, 4H] NativeQuantised (all 19 codebooks).
        float *hc_raw_down_out = nullptr;           ///< Optional [local_cap, R] scratch.
        float *hc_activated_down_out = nullptr;     ///< Optional [local_cap, R] scratch.
        MatrixOperand hc_up{};                      ///< [4H, R] NativeQuantised (all 19 codebooks) or FP16/BF16/FP32.
        bool hc_up_two_term = true;                 ///< True for TwoTermQ8 quantised hc_up; false for SingleQ8 / FloatingNative.
        float *hc_read_logits_out = nullptr;        ///< Optional [local_cap, 4H] compat logits scratch.
        float *local_mixed_out = nullptr;           ///< [local_cap, H] FP32 output for PeerPushAllGatherRowsFP32.

        // Overlaid scratch bank sized for local_row_capacity (first 1024 B reserved for persistent barriers)
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[10] = {};

        // IQ lookup tables for universal all-19-codebook shard
        NativeEmbeddingIQTables iq_tables{};

        // Optional fused row-sharded Mode-3 PeerPush Phase 0 (ReduceScatter) & Phase 4 (AllGather)
        PeerPushBinding peer_push{};
        const float *peer_rs_input = nullptr;     ///< Optional [M, H] input to fuse ReduceScatter -> prev_write_block.
        bool peer_rs_via_fp16 = false;            ///< True => FP32->FP16->FP32 rank-ordered ReduceScatter.
        bool dense_pub_fp16 = false;              ///< True => FP16 mapped dense publication payload.
        const MoENodeLocalDensePublicationControl *dense_pub_control = nullptr;
        MoENodeLocalDensePublicationPeer *dense_pub_local_peer = nullptr;
        const float *dense_pub_payload = nullptr; ///< Optional mapped dense broadcast payload (replaces PeerReceiveCombined in place!).
        float *peer_ag_output = nullptr;          ///< Optional [M, peer_ag_columns] output to fuse AllGather from local output.
        std::size_t peer_ag_columns = 0u;         ///< H (full SP-HC) or 4H (write_only terminal trunk exit).
    };

    /** @brief Sealed launch plan cached before HIP graph capture. */
    struct PrefillSPHCAdmission
    {
        PrefillSPHCInvocation invocation{};
        const void *function = nullptr;
        int device = -1;
        unsigned grid = 0u;
        bool general_codebooks = false;

        [[nodiscard]] bool valid() const noexcept
        {
            return function != nullptr && grid > 0u && device >= 0;
        }
    };

    /** @brief Compute required overlaid scratch bytes for local_row_capacity = ceil(M/P). */
    [[nodiscard]] std::size_t retainedROCmPrefillSPHCScratchBytes(
        int local_row_capacity, int hidden, int low_rank) noexcept;

    /** @brief Validate geometry, seal scratch offsets, and resolve compiled kernel + cooperative grid. */
    [[nodiscard]] hipError_t prepareROCmRetainedPrefillSPHC(
        const PrefillSPHCInvocation &invocation,
        int device,
        PrefillSPHCAdmission &admission,
        bool reserve_coresidency = false);

    /** @brief Launch the persistent cooperative ROCm SP-HC megakernel on an exact non-null stream. */
    [[nodiscard]] hipError_t launchROCmRetainedPrefillSPHC(
        const PrefillSPHCAdmission &admission,
        hipStream_t stream) noexcept;
} // namespace llaminar2::rocm::retained_prefill_sp_hc

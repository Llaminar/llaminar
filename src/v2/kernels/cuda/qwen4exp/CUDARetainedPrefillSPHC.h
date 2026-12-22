/**
 * @file CUDARetainedPrefillSPHC.h
 * @brief Persistent cooperative CUDA Row-Local Sequence-Parallel HyperConnections megakernel ABI (0-ULP, 0B spills).
 *
 * Executes one participant's contiguous row slice `[r_start, r_end)` (`r_count <= ceil(M/P)`)
 * of HyperConnections (`ResidualWrite + BranchRMSNorm + Injection + HCDown + /4-SiLU +
 * TwoTermQ8 + HCUp + ResidualRead -> local_mixed_out`) between PeerPushReduceScatterRows
 * and PeerPushAllGatherRowsFP32, preserving exact Split-K reduction trees (`sk_ref_m = global_live`)
 * for strict 0-ULP bit-identity across all supported NativeQuantised codebooks.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill_sp_hc
{
    using WeightEncoding = retained_prefill::WeightEncoding;
    using MatrixOperand = retained_prefill::PrefillMatrixOperand;

    /** @brief Immutable per-site Sequence-Parallel HC invocation sealed before capture. */
    struct PrefillSPHCInvocation
    {
        int row_capacity = 0;                     ///< Global prefill bucket capacity M.
        int local_row_capacity = 0;               ///< ceil(M / P).
        int rank = 0;                             ///< TP rank r in [0, P).
        int participants = 1;                     ///< TP degree P >= 2.
        const std::int32_t *live_rows = nullptr;  ///< Device-owned global live row count L; null => row_capacity.
        int hidden = 2560;                        ///< H.
        int low_rank = 320;                       ///< R.
        float hc_eps = 1e-6f;
        bool write_only = false;                  ///< Terminal L47 FFN write-only mode before final 4H trunk AllGather.
        bool read_global_trunk_offset = false;    ///< sp_first entry: read prev_write_residual + r_start * 4H into trunk_out.
        bool read_global_block_offset = false;    ///< Already-reduced global [M, H] block: read prev_write_block + r_start * H.
        bool iq4nl_hc_fast = false;               ///< Match ShardIQd IQ4_NL Split-K HCDown path on HCFFN sites.
        int ref_hc_down_ctas = 0;                 ///< Reference fast-shard CTA count for Split-K parity.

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
        MatrixOperand hc_down{};                    ///< [R, 4H] NativeQuantised (all 23 codebooks).
        float *hc_raw_down_out = nullptr;           ///< [local_cap, R] scratch.
        float *hc_activated_down_out = nullptr;     ///< [local_cap, R] scratch.
        MatrixOperand hc_up{};                      ///< [4H, R] NativeQuantised (all 23 codebooks).
        float *hc_read_logits_out = nullptr;        ///< [local_cap, 4H] scratch (Split-K partials / compat logits).
        float *local_mixed_out = nullptr;           ///< [local_cap, H] FP32 output for PeerPushAllGatherRowsFP32.

        // Overlaid scratch bank sized for local_row_capacity
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::uint32_t scratch_off[12] = {};

        // Optional fused row-sharded Bulk128 PeerPush Phase 0 (ReduceScatter) & Phase 4 (AllGather)
        PeerPushBinding peer_push{};
        const float *peer_rs_input = nullptr;     ///< Optional [M, H] input to fuse ReduceScatter -> prev_write_block.
        bool peer_rs_via_fp16 = false;            ///< True => FP32->FP16->FP32 rank-ordered ReduceScatter.
        float *peer_ag_output = nullptr;          ///< Optional [M, peer_ag_columns] output to fuse AllGather from local output.
        std::size_t peer_ag_columns = 0u;         ///< H (full SP-HC) or 4H (write_only terminal trunk exit).
    };

    /** @brief Compute required overlaid scratch bytes for local_row_capacity = ceil(M/P). */
    [[nodiscard]] std::size_t prefillSPHCScratchBytes(int local_row_capacity, int hidden, int low_rank) noexcept;

    /** @brief Seal scratch offsets and validate geometry before graph capture. */
    [[nodiscard]] bool preparePrefillSPHCInvocation(PrefillSPHCInvocation &invocation) noexcept;

    /** @brief Initialize device IQ tables, seal invocation, and precompute cooperative grid before graph capture. */
    [[nodiscard]] bool prepareCUDARetainedPrefillSPHC(
        int device_ordinal,
        PrefillSPHCInvocation &invocation,
        int &out_grid);

    /** @brief Launch the persistent cooperative CUDA SP-HC megakernel on an exact non-null stream. */
    [[nodiscard]] bool launchCUDARetainedPrefillSPHC(
        const PrefillSPHCInvocation &invocation,
        int device_ordinal,
        cudaStream_t stream,
        int precomputed_grid = 0);
} // namespace llaminar2::cuda::retained_prefill_sp_hc

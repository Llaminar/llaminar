/**
 * @file CUDARetainedPrefillHCFFN.cuh
 * @brief Persistent cooperative per-layer CUDA Post-Attention HC+Router+Shared+Routed MoE Prefill megakernel.
 *
 * Mirrors ROCmRetainedPrefillHCFFN.h for full backend symmetry on sm_86+:
 * collapses the entire participant-local post-attention FFN prefill region
 * (HC attention residual write, BranchRMSNorm, injection, HC Down /4-SiLU + Two-Term Q8,
 * HC Up, fused ResidualRead + FFN RMSNorm + SingleQ8 + SharedGateDot, Router + Top-K Softmax
 * + compact active-expert directory, token scatter + Shared Expert FFN, dynamic-claimed
 * Routed MoE Gate/Up [supporting mixed gate_cb != up_cb such as UD-IQ1_S L18] + SwiGLU-Q8 +
 * Routed Down, and deterministic RouteFold + SharedGateAdd) into ONE resident cooperative
 * sm_86 Tensor-Core (`mma.sync.m16n8k32` + `cp.async`) megakernel launch!
 *
 * Covers all 14 Unsloth QFN mixes + all 19 homogeneous codebooks across 13 specialized
 * zero-spill shards plus a guarded `GeneralCompat` all-19-codebook shard.
 */
#pragma once

#include "execution/moe/MoERuntimeTable.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill_hc_ffn
{
    using retained_prefill::PrefillImmaShared;
    using retained_prefill::PrefillMatrixOperand;
    using retained_prefill::PrefillTwoTermImmaShared;
    using retained_prefill::WeightEncoding;

    /** @brief Compiled kernel shard selected for one CUDA prefill HC+FFN layer. */
    enum class PrefillHCFFNCodebookShard : std::uint8_t
    {
        ShardQ45a = 0,     ///< (Q4_K, Q5_K/Q8_0), hc=Q8_0, sh=Q8_0
        ShardQ45b,         ///< (Q5_K, Q5_K/Q8_0) or (Q8_0, Q8_0), hc=Q8_0, sh=Q8_0
        ShardIQa,          ///< (IQ3_XXS, Q5_0/IQ4_NL), hc=Q8_0, sh_gu in {Q8_0,Q6_K}, sh_dn=Q8_0
        ShardIQb,          ///< (IQ4_XS, Q5_0/IQ4_NL), hc=Q8_0, sh_gu in {Q8_0,Q6_K}, sh_dn=Q8_0
        ShardIQc,          ///< (IQ2_S, Q2_0/IQ4_NL), hc=Q8_0, sh_gu in {Q8_0,Q6_K}, sh_dn=Q8_0
        ShardQ6,           ///< (Q6_K, Q8_0/Q6_K) or (Q4_K/Q5_K, Q6_K), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardIQd,          ///< (IQ2_S, Q5_0), (IQ3_XXS, Q2_0), or (IQ4_NL, IQ4_NL) [hc in {Q8_0,IQ4_NL}], sh in {Q8_0,Q6_K,IQ4_NL}
        ShardIQ2,          ///< (IQ2_XXS, Q2_0/IQ4_NL), (IQ2_XS, Q2_0), or mixed ({IQ2_S,IQ2_XXS}, Q2_0), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardHomA1,        ///< Homogeneous (Q4_0, Q4_0), (Q4_K, Q4_K), (Q5_0, Q5_0), hc=Q8_0, sh in {Q8_0,Q6_K,Q5_K,Q4_K}
        ShardHomA2,        ///< Homogeneous (IQ4_XS, IQ4_XS), (MXFP4, MXFP4), (Q2_0, Q2_0), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardHomB1,        ///< Homogeneous (Q3_K, Q3_K), (IQ3_S, IQ3_S), (IQ3_XXS, IQ3_XXS), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardHomB2,        ///< Homogeneous (IQ2_S, IQ2_S), (IQ2_XS, IQ2_XS), (IQ2_XXS, IQ2_XXS), hc=Q8_0, sh in {Q8_0,Q6_K}
        ShardIQ1,          ///< Homogeneous (Q2_K, Q2_K), (IQ1_S, IQ1_S), (IQ1_M, IQ1_M), hc=Q8_0, sh in {Q8_0,Q6_K}
        GeneralCompat,     ///< Guarded all-19-codebook compatibility shard
    };

    /** @brief Pure codebook-shard selector matching ROCmRetainedPrefillHCFFN.h across all 14 Unsloth mixes. */
    [[nodiscard]] constexpr PrefillHCFFNCodebookShard selectPrefillHCFFNCodebookShard(
        int hc_down_cb,
        int hc_up_cb,
        int shared_gate_cb,
        int shared_up_cb,
        int shared_down_cb,
        std::uint64_t routed_gate_up_mask,
        std::uint64_t routed_down_mask,
        bool hc_injection_quantised = false,
        bool router_quantised = false,
        int router_cb = 19) noexcept
    {
        if (hc_injection_quantised || (router_quantised && router_cb != 19))
            return PrefillHCFFNCodebookShard::GeneralCompat;

        const bool hc_q8 = (hc_down_cb == 19 && hc_up_cb == 19);
        const bool hc_iq4nl_ok = (hc_down_cb == 19 || hc_down_cb == 4) && (hc_up_cb == 19 || hc_up_cb == 4);
        const bool sh_q8_only = (shared_gate_cb == 19 && shared_up_cb == 19 && shared_down_cb == 19);
        const bool sh_gu_q86_dn_q8 =
            (shared_gate_cb == 19 || shared_gate_cb == 8) &&
            (shared_up_cb == 19 || shared_up_cb == 8) &&
            shared_down_cb == 19;
        const bool sh_q86 =
            (shared_gate_cb == 19 || shared_gate_cb == 8) &&
            (shared_up_cb == 19 || shared_up_cb == 8) &&
            (shared_down_cb == 19 || shared_down_cb == 8);
        const auto isQ8645 = [](int cb) noexcept { return cb == 19 || cb == 8 || cb == 7 || cb == 5; };
        const bool sh_q8645 = isQ8645(shared_gate_cb) && isQ8645(shared_up_cb) && isQ8645(shared_down_cb);
        const auto isQ864 = [](int cb) noexcept { return cb == 19 || cb == 8 || cb == 4; };
        const bool sh_q864 = isQ864(shared_gate_cb) && isQ864(shared_up_cb) && isQ864(shared_down_cb);

        constexpr auto bit = [](int cb) noexcept -> std::uint64_t { return std::uint64_t{1} << cb; };
        const std::uint64_t gu = routed_gate_up_mask;
        const std::uint64_t dn = routed_down_mask;

        if (hc_q8 && sh_q8_only)
        {
            if (gu == bit(5) && (dn == bit(7) || dn == bit(19)))
                return PrefillHCFFNCodebookShard::ShardQ45a;
            if ((gu == bit(7) && (dn == bit(7) || dn == bit(19))) || (gu == bit(19) && dn == bit(19)))
                return PrefillHCFFNCodebookShard::ShardQ45b;
        }
        if (hc_q8 && sh_gu_q86_dn_q8)
        {
            if (gu == bit(12) && (dn == bit(6) || dn == bit(4))) return PrefillHCFFNCodebookShard::ShardIQa;
            if (gu == bit(24) && (dn == bit(6) || dn == bit(4))) return PrefillHCFFNCodebookShard::ShardIQb;
            if (gu == bit(13) && (dn == bit(26) || dn == bit(4))) return PrefillHCFFNCodebookShard::ShardIQc;
        }
        if (hc_q8 && sh_q86)
        {
            if ((gu == bit(8) && (dn == bit(19) || dn == bit(8))) ||
                ((gu == bit(5) || gu == bit(7)) && dn == bit(8)))
                return PrefillHCFFNCodebookShard::ShardQ6;
            if ((gu == bit(13) && dn == bit(6)) || (gu == bit(12) && dn == bit(26)))
                return PrefillHCFFNCodebookShard::ShardIQd;
            if ((gu == bit(15) && (dn == bit(26) || dn == bit(4))) ||
                (gu == bit(14) && dn == bit(26)) ||
                (gu == (bit(13) | bit(15)) && dn == bit(26)))
                return PrefillHCFFNCodebookShard::ShardIQ2;
        }
        if (hc_iq4nl_ok && sh_q864 && gu == bit(4) && dn == bit(4))
            return PrefillHCFFNCodebookShard::ShardIQd;
        if (hc_q8 && sh_q8645 &&
            ((gu == bit(0) && dn == bit(0)) || (gu == bit(5) && dn == bit(5)) || (gu == bit(6) && dn == bit(6))))
            return PrefillHCFFNCodebookShard::ShardHomA1;
        if (hc_q8 && sh_q86)
        {
            if ((gu == bit(24) && dn == bit(24)) || (gu == bit(25) && dn == bit(25)) || (gu == bit(26) && dn == bit(26)))
                return PrefillHCFFNCodebookShard::ShardHomA2;
            if ((gu == bit(9) && dn == bit(9)) || (gu == bit(11) && dn == bit(11)) || (gu == bit(12) && dn == bit(12)))
                return PrefillHCFFNCodebookShard::ShardHomB1;
            if ((gu == bit(13) && dn == bit(13)) || (gu == bit(14) && dn == bit(14)) || (gu == bit(15) && dn == bit(15)))
                return PrefillHCFFNCodebookShard::ShardHomB2;
            if ((gu == bit(10) && dn == bit(10)) || (gu == bit(16) && dn == bit(16)) || (gu == bit(17) && dn == bit(17)))
                return PrefillHCFFNCodebookShard::ShardIQ1;
        }
        return PrefillHCFFNCodebookShard::GeneralCompat;
    }

    /** @brief Complete immutable participant-local CUDA prefill HC+FFN invocation sealed before capture. */
    struct PrefillHCFFNInvocation
    {
        int row_capacity = 0;
        const std::int32_t *live_rows = nullptr;
        int hidden = 2560;
        int low_rank = 320;
        int num_experts = 512;
        int top_k = 10;
        int routed_intermediate = 160;
        int shared_intermediate = 256;
        float hc_eps = 1e-6f;
        float ffn_eps = 1e-6f;
        bool norm_topk_prob = true;
        bool ffn_norm_subtract_one = false;

        // Phase 1: Optional HC attention write + HC FFN BranchRMSNorm + Injection
        bool has_previous_write = false;
        const float *prev_write_residual = nullptr;
        const float *prev_write_block = nullptr;
        const float *prev_write_gates = nullptr;
        float *trunk_out = nullptr;
        const float *hc_norm_gain = nullptr;
        float *hc_normalized_out = nullptr;
        PrefillMatrixOperand hc_injection{};
        float *hc_injection_out = nullptr;

        // Phase 2-3: HC Down + HC Up + Fused ResidualRead + FFN RMSNorm + SingleQ8 + SharedGateDot
        PrefillMatrixOperand hc_down{};
        float *hc_raw_down_out = nullptr;
        float *hc_activated_down_out = nullptr;
        PrefillMatrixOperand hc_up{};
        float *hc_read_logits_out = nullptr;
        float *hc_mixed_out = nullptr;
        const float *ffn_norm_gain = nullptr;
        float *ffn_normalized_out = nullptr;

        // Phase 4: Router [E, H] -> Top-K + Compact Active-Expert Directory
        PrefillMatrixOperand router_weights{};
        float *routing_indices_out = nullptr;
        float *routing_weights_out = nullptr;

        // Phase 5: Shared Expert FFN + Shared Gate
        PrefillMatrixOperand shared_gate{};
        PrefillMatrixOperand shared_up{};
        PrefillMatrixOperand shared_down{};
        const float *shared_gate_inp = nullptr;
        float *shared_output = nullptr;

        // Phase 6-8: Routed MoE Experts (DeviceMoELayerRuntime or direct descriptor tables)
        DeviceMoELayerRuntime *runtime_layer = nullptr;
        bool record_prefill_demand = false;
        const DeviceNativeQuantisedMatrixDesc *direct_gate_descs = nullptr;
        const DeviceNativeQuantisedMatrixDesc *direct_up_descs = nullptr;
        const DeviceNativeQuantisedMatrixDesc *direct_down_descs = nullptr;
        const std::uint8_t *direct_local_mask = nullptr; ///< Optional [E] mask; null => all local.
        std::uint64_t routed_gate_up_codebook_mask = 0;
        std::uint64_t routed_down_codebook_mask = 0;

        // Outputs
        float *route_partials = nullptr; ///< [M, top_k, H] FP32
        float *routed_out = nullptr;     ///< [M, H] FP32 (optional)
        float *combined_out = nullptr;   ///< [M, H] FP32

        // Serial-graph-family overlaid scratch bank
        void *scratch = nullptr;
        std::size_t scratch_bytes = 0;
        std::size_t scratch_off[24] = {};
        NativeEmbeddingIQTables iq_tables{};
    };

    /**
     * @brief Compute exact 64B-aligned scratch offsets & total bytes for CUDA Prefill HC+FFN.
     */
    [[nodiscard]] inline std::size_t populateCUDAPrefillHCFFNScratchOffsets(
        int row_capacity,
        int hidden,
        int low_rank,
        int num_experts,
        int top_k,
        int routed_intermediate,
        int shared_intermediate,
        std::size_t (&off)[24]) noexcept
    {
        using retained_prefill::alignUp64;
        const std::size_t M = static_cast<std::size_t>(row_capacity);
        const std::size_t H = static_cast<std::size_t>(hidden);
        const std::size_t R = static_cast<std::size_t>(low_rank);
        const std::size_t E = static_cast<std::size_t>(num_experts);
        const std::size_t K = static_cast<std::size_t>(top_k);
        const std::size_t Fr = static_cast<std::size_t>(routed_intermediate);
        const std::size_t Fs = static_cast<std::size_t>(shared_intermediate);
        const std::size_t MK = M * K;

        std::size_t cur = 0u;
        auto alloc = [&](int idx, std::size_t bytes) {
            off[idx] = cur;
            cur = alignUp64(cur + bytes);
        };
        alloc(0,  M * (4u * H) * sizeof(int8_t));               // norm_q8_codes
        alloc(1,  M * (4u * H / 32u) * sizeof(float));          // norm_q8_scales
        alloc(2,  M * (4u * H / 32u) * 4u * sizeof(int16_t));   // norm_q8_sums
        alloc(3,  M * R * sizeof(int8_t));                      // down_prim_codes
        alloc(4,  M * (R / 32u) * sizeof(float));               // down_prim_scales
        alloc(5,  M * R * sizeof(int8_t));                      // down_res_codes
        alloc(6,  M * (R / 32u) * sizeof(float));               // down_res_scales
        alloc(7,  M * H * sizeof(int8_t));                      // ffn_q8_codes
        alloc(8,  M * (H / 32u) * sizeof(float));               // ffn_q8_scales
        alloc(9,  M * (H / 32u) * 4u * sizeof(int16_t));        // ffn_q8_sums
        alloc(10, M * sizeof(float));                           // shared_gate_factor
        alloc(11, M * E * sizeof(float));                       // router_logits
        alloc(12, E * sizeof(std::uint32_t));                   // expert_counts
        alloc(13, (E + 1u) * sizeof(std::uint32_t));            // expert_offsets
        alloc(14, E * sizeof(std::int32_t));                    // active_expert_ids
        alloc(15, (2u * (E + 1u) + 8u) * sizeof(std::uint32_t));// [0..7]=counters, [8..]=gu_tile_off[E+1], dn_tile_off[E+1]
        alloc(16, MK * sizeof(std::int32_t));                   // scattered_src_row (packed (row << 8) | slot)
        alloc(17, MK * H * sizeof(int8_t));                     // scattered_q8_codes
        alloc(18, MK * (H / 32u) * sizeof(float));              // scattered_q8_scales
        alloc(19, MK * (H / 32u) * 4u * sizeof(int16_t));       // scattered_q8_sums
        alloc(20, max(M * Fs, MK * Fr) * sizeof(float));        // gate_act_buf
        alloc(21, max(M * Fs, MK * Fr) * sizeof(float));        // up_act_buf
        alloc(22, max(M * Fs, MK * Fr) * sizeof(int8_t));       // swiglu_q8_codes
        alloc(23, max(M * (Fs / 32u), MK * (Fr / 32u)) * (sizeof(float) + 4u * sizeof(int16_t))); // swiglu_q8_scales+sums
        return cur;
    }

    namespace detail
    {
        union PrefillHCFFNShared
        {
            float norm_256[256];
            PrefillImmaShared imma;
            PrefillTwoTermImmaShared two_term;
            struct
            {
                float top_val[16];
                int32_t top_idx[16];
                float warp_max[8];
                int32_t warp_idx[8];
            } router;
        };
        static_assert(sizeof(PrefillHCFFNShared) <= 25600u);

        /** @brief Shard-specialized IMMA GEMM dispatch staging args ONCE in SMEM (1-reg ABI, 0B spills). */
        template <PrefillHCFFNCodebookShard Shard, class Epilogue>
        __device__ __forceinline__ void dispatchShardImmaGemm(
            PrefillImmaShared &sh,
            const int8_t *__restrict__ A_codes,
            const float *__restrict__ A_scales,
            const int16_t *__restrict__ A_sums,
            const DeviceNativeQuantisedMatrixDesc &w,
            int M,
            int tile_start,
            int tile_stride,
            const Epilogue &epilogue)
        {
            using retained_prefill::persistentImmaGemmBody;
            constexpr retained_prefill::PrefillEpilogueKind kEp = Epilogue::kKind;
            if constexpr (Shard == PrefillHCFFNCodebookShard::GeneralCompat)
            {
                retained_prefill::dispatchImmaGemmAll19(sh, A_codes, A_scales, A_sums, w, M, tile_start, tile_stride, epilogue);
                return;
            }
            if (threadIdx.x == 0u)
            {
                sh.args.A_codes = A_codes;
                sh.args.A_scales = A_scales;
                sh.args.A_sub_sums = A_sums;
                sh.args.setWeight(w);
                sh.args.M = M;
                sh.args.tile_start = tile_start;
                sh.args.tile_stride = tile_stride;
                epilogue.fillArgs(sh.args);
            }
            __syncthreads();
            const uint8_t cb = sh.args.w_codebook_id;
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a)
            {
                if (cb == 5u)      persistentImmaGemmBody<5,  kEp>(sh);
                else if (cb == 7u) persistentImmaGemmBody<7,  kEp>(sh);
                else               persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45b)
            {
                if (cb == 7u)      persistentImmaGemmBody<7,  kEp>(sh);
                else               persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
            {
                if (cb == 12u)     persistentImmaGemmBody<12, kEp>(sh);
                else if (cb == 6u) persistentImmaGemmBody<6,  kEp>(sh);
                else if (cb == 4u) persistentImmaGemmBody<4,  kEp>(sh);
                else if (cb == 8u) persistentImmaGemmBody<8,  kEp>(sh);
                else               persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQb)
            {
                if (cb == 24u)     persistentImmaGemmBody<24, kEp>(sh);
                else if (cb == 6u) persistentImmaGemmBody<6,  kEp>(sh);
                else if (cb == 4u) persistentImmaGemmBody<4,  kEp>(sh);
                else if (cb == 8u) persistentImmaGemmBody<8,  kEp>(sh);
                else               persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc)
            {
                if (cb == 13u)      persistentImmaGemmBody<13, kEp>(sh);
                else if (cb == 26u) persistentImmaGemmBody<26, kEp>(sh);
                else if (cb == 4u)  persistentImmaGemmBody<4,  kEp>(sh);
                else if (cb == 8u)  persistentImmaGemmBody<8,  kEp>(sh);
                else                persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
            {
                if (cb == 8u)      persistentImmaGemmBody<8,  kEp>(sh);
                else if (cb == 5u) persistentImmaGemmBody<5,  kEp>(sh);
                else if (cb == 7u) persistentImmaGemmBody<7,  kEp>(sh);
                else               persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (cb == 13u)      persistentImmaGemmBody<13, kEp>(sh);
                else if (cb == 12u) persistentImmaGemmBody<12, kEp>(sh);
                else if (cb == 6u)  persistentImmaGemmBody<6,  kEp>(sh);
                else if (cb == 26u) persistentImmaGemmBody<26, kEp>(sh);
                else if (cb == 4u)  persistentImmaGemmBody<4,  kEp>(sh);
                else if (cb == 8u)  persistentImmaGemmBody<8,  kEp>(sh);
                else                persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
            {
                if (cb == 15u)      persistentImmaGemmBody<15, kEp>(sh);
                else if (cb == 14u) persistentImmaGemmBody<14, kEp>(sh);
                else if (cb == 13u) persistentImmaGemmBody<13, kEp>(sh);
                else if (cb == 26u) persistentImmaGemmBody<26, kEp>(sh);
                else if (cb == 4u)  persistentImmaGemmBody<4,  kEp>(sh);
                else if (cb == 8u)  persistentImmaGemmBody<8,  kEp>(sh);
                else                persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA1)
            {
                if (cb == 0u)      persistentImmaGemmBody<0,  kEp>(sh);
                else if (cb == 5u) persistentImmaGemmBody<5,  kEp>(sh);
                else if (cb == 6u) persistentImmaGemmBody<6,  kEp>(sh);
                else if (cb == 7u) persistentImmaGemmBody<7,  kEp>(sh);
                else if (cb == 8u) persistentImmaGemmBody<8,  kEp>(sh);
                else               persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
            {
                if (cb == 24u)      persistentImmaGemmBody<24, kEp>(sh);
                else if (cb == 25u) persistentImmaGemmBody<25, kEp>(sh);
                else if (cb == 26u) persistentImmaGemmBody<26, kEp>(sh);
                else if (cb == 8u)  persistentImmaGemmBody<8,  kEp>(sh);
                else                persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB1)
            {
                if (cb == 9u)       persistentImmaGemmBody<9,  kEp>(sh);
                else if (cb == 11u) persistentImmaGemmBody<11, kEp>(sh);
                else if (cb == 12u) persistentImmaGemmBody<12, kEp>(sh);
                else if (cb == 8u)  persistentImmaGemmBody<8,  kEp>(sh);
                else                persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomB2)
            {
                if (cb == 13u)      persistentImmaGemmBody<13, kEp>(sh);
                else if (cb == 14u) persistentImmaGemmBody<14, kEp>(sh);
                else if (cb == 15u) persistentImmaGemmBody<15, kEp>(sh);
                else if (cb == 8u)  persistentImmaGemmBody<8,  kEp>(sh);
                else                persistentImmaGemmBody<19, kEp>(sh);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ1)
            {
                if (cb == 10u)      persistentImmaGemmBody<10, kEp>(sh);
                else if (cb == 16u) persistentImmaGemmBody<16, kEp>(sh);
                else if (cb == 17u) persistentImmaGemmBody<17, kEp>(sh);
                else if (cb == 8u)  persistentImmaGemmBody<8,  kEp>(sh);
                else                persistentImmaGemmBody<19, kEp>(sh);
            }
        }

        /** @brief Epilogue storing routed expert Down output directly into route_partials[row, slot, col]. */
        struct RoutedDownScatterEpilogue
        {
            static constexpr retained_prefill::PrefillEpilogueKind kKind =
                retained_prefill::PrefillEpilogueKind::RoutedDownScatter;
            float *__restrict__ route_partials;
            const std::int32_t *__restrict__ packed_row_slot;
            int top_k;
            int hidden;
            __device__ __forceinline__ void fillArgs(retained_prefill::PrefillImmaArgs &a) const
            {
                a.ep_ptr0 = route_partials;
                a.ep_ptr1 = nullptr;
                a.ep_idx = packed_row_slot;
                a.ep_i0 = top_k;
                a.ep_i1 = hidden;
            }
        };

        /** @brief Fused SwiGLU(gate, up) + SingleQ8 over [rows, width]. */
        __device__ __forceinline__ void phaseSwiGLUQ8(
            const float *__restrict__ gate_buf,
            const float *__restrict__ up_buf,
            int8_t *__restrict__ q8_codes,
            float *__restrict__ q8_scales,
            int16_t *__restrict__ q8_sums,
            int rows,
            int width,
            int cta_id,
            int num_ctas)
        {
            const int blocks = rows * (width / 32);
            const int total_warps = num_ctas * 8;
            const int g_warp = cta_id * 8 + static_cast<int>(threadIdx.x >> 5);
            const unsigned lane = threadIdx.x & 31u;
            for (int blk = g_warp; blk < blocks; blk += total_warps)
            {
                const std::size_t off = static_cast<std::size_t>(blk) * 32u + lane;
                const float gv = gate_buf[off];
                const float uv = up_buf[off];
                const float y = (gv / (1.0f + expf(-gv))) * uv;
                retained_prefill::quantizeWarp32BlockQ8(
                    y, q8_codes + static_cast<std::size_t>(blk) * 32u,
                    q8_scales + blk, q8_sums + static_cast<std::size_t>(blk) * 4u, lane);
            }
        }
    } // namespace detail

    /**
     * @brief Resident cooperative sm_86 Post-Attention HC+Router+Shared+Routed MoE Prefill megakernel.
     *
     * 1 single resident launch per layer across all 48 layers; supports all 14 Unsloth mixes +
     * mixed gate!=up layers + arbitrary positive TP/EP topologies with 0B register spills!
     */
    template <PrefillHCFFNCodebookShard Shard>
    __global__ __launch_bounds__(256, Shard == PrefillHCFFNCodebookShard::GeneralCompat ? 1 : 2)
    void cudaRetainedPrefillHCFFNKernel(const __grid_constant__ PrefillHCFFNInvocation inv)
    {
        constexpr bool kCompat = (Shard == PrefillHCFFNCodebookShard::GeneralCompat);
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0)
            return;

        __shared__ detail::PrefillHCFFNShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);

        auto sptr = [&](int idx) -> unsigned char * {
            return static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[idx];
        };

        // Zero expert_counts & counters before Phase 1 sync
        {
            const int tid = static_cast<int>(threadIdx.x);
            auto *expert_counts = reinterpret_cast<std::uint32_t *>(sptr(12));
            auto *counters      = reinterpret_cast<std::uint32_t *>(sptr(15));
            for (int e = cta_id * 256 + tid; e < inv.num_experts; e += num_ctas * 256)
                expert_counts[e] = 0u;
            if (cta_id == 0 && tid < 8)
                counters[tid] = 0u;
        }

        // Phase 1 + 2a: Optional HC attention write + HC FFN BranchRMSNorm + SingleQ8 + Injection + HC Down
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sptr(0));
            auto *norm_scales = reinterpret_cast<float *>(sptr(1));
            auto *norm_sums   = reinterpret_cast<int16_t *>(sptr(2));
            retained_prefill::phasePrefillHCWriteNormQ8(
                sh.norm_256, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                norm_codes, norm_scales, norm_sums, inv.hc_injection, inv.hc_injection_out, cta_id, num_ctas);
            grid.sync();

            if constexpr (kCompat)
            {
                if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised && inv.hc_injection_out != nullptr)
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, norm_codes, norm_scales, norm_sums, inv.hc_injection.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.hc_injection_out, 4});
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, norm_codes, norm_scales, norm_sums, inv.hc_down.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.hc_raw_down_out, inv.low_rank});
            }
            else
            {
                if (inv.hc_down.quantised.codebook_id == 4u)
                    retained_prefill::persistentImmaGemmTileLoop<4>(
                        sh.imma, norm_codes, norm_scales, nullptr, inv.hc_down.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.hc_raw_down_out, inv.low_rank});
                else
                    retained_prefill::persistentImmaGemmTileLoop<19>(
                        sh.imma, norm_codes, norm_scales, nullptr, inv.hc_down.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.hc_raw_down_out, inv.low_rank});
            }
            grid.sync();
        }

        // Phase 2b + 3a: /4-SiLU + Two-Term Q8 -> HC Up Two-Term Q8
        {
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
            retained_prefill::phasePrefillHCDownSiluTwoTerm(
                live_rows, inv.low_rank, inv.hc_raw_down_out, inv.hc_activated_down_out,
                down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            grid.sync();

            if constexpr (kCompat)
            {
                retained_prefill::dispatchTwoTermImmaGemmAll19(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
            }
            else
            {
                if (inv.hc_up.quantised.codebook_id == 4u)
                    retained_prefill::persistentTwoTermImmaGemm<4>(
                        sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
                else
                    retained_prefill::persistentTwoTermImmaGemm<19>(
                        sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
            }
            grid.sync();
        }

        // Phase 3b + 4a: ResidualRead + FFN RMSNorm + SingleQ8 + SharedGateDot -> Router
        {
            auto *ffn_codes     = reinterpret_cast<int8_t *>(sptr(7));
            auto *ffn_scales    = reinterpret_cast<float *>(sptr(8));
            auto *ffn_sums      = reinterpret_cast<int16_t *>(sptr(9));
            auto *sh_gate_fac   = reinterpret_cast<float *>(sptr(10));
            auto *router_logits = reinterpret_cast<float *>(sptr(11));

            retained_prefill::phasePrefillHCReadNormQ8(
                sh.norm_256, live_rows, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                true, inv.ffn_norm_gain, inv.ffn_eps, inv.ffn_norm_subtract_one, inv.ffn_normalized_out,
                ffn_codes, ffn_scales, ffn_sums, inv.shared_gate_inp, sh_gate_fac, cta_id, num_ctas);
            grid.sync();

            if (inv.router_weights.encoding == WeightEncoding::NativeQuantised)
            {
                if constexpr (kCompat)
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, ffn_codes, ffn_scales, ffn_sums, inv.router_weights.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{router_logits, inv.num_experts});
                else if (inv.router_weights.quantised.codebook_id == 19u)
                    retained_prefill::persistentImmaGemmTileLoop<19>(
                        sh.imma, ffn_codes, ffn_scales, nullptr, inv.router_weights.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{router_logits, inv.num_experts});
                else
                    __trap();
            }
            else
            {
                retained_prefill::persistentFloatingProjection(
                    inv.ffn_normalized_out, inv.router_weights, router_logits, live_rows, cta_id, num_ctas);
            }
            grid.sync();
        }

        // Phase 4b-5a: Exact Softmax + Top-K + Prefix-sum directory + Scatter local Q8 rows
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const unsigned lane = static_cast<unsigned>(tid & 31);
            auto *ffn_codes      = reinterpret_cast<int8_t *>(sptr(7));
            auto *ffn_scales     = reinterpret_cast<float *>(sptr(8));
            auto *ffn_sums       = reinterpret_cast<int16_t *>(sptr(9));
            auto *router_logits  = reinterpret_cast<float *>(sptr(11));
            auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sptr(12));
            auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sptr(13));
            auto *active_experts = reinterpret_cast<std::int32_t *>(sptr(14));
            auto *counters       = reinterpret_cast<std::uint32_t *>(sptr(15));
            auto *gu_tile_off    = counters + 8u;
            auto *dn_tile_off    = gu_tile_off + (inv.num_experts + 1);
            auto *packed_src     = reinterpret_cast<std::int32_t *>(sptr(16));
            auto *scat_codes     = reinterpret_cast<int8_t *>(sptr(17));
            auto *scat_scales    = reinterpret_cast<float *>(sptr(18));
            auto *scat_sums      = reinterpret_cast<int16_t *>(sptr(19));

            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;

            for (int row = cta_id; row < live_rows; row += num_ctas)
            {
                float *logits = router_logits + static_cast<std::size_t>(row) * inv.num_experts;
                float rmax = -INFINITY;
                for (int e = tid; e < inv.num_experts; e += 256)
                    rmax = fmaxf(rmax, logits[e]);
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                if (lane == 0u) sh.router.warp_max[warp] = rmax;
                __syncthreads();
                if (tid == 0)
                {
                    float gm = sh.router.warp_max[0];
                    for (int w = 1; w < 8; ++w) gm = fmaxf(gm, sh.router.warp_max[w]);
                    sh.router.warp_max[0] = gm;
                }
                __syncthreads();
                const float max_val = sh.router.warp_max[0];

                float rsum = 0.0f;
                for (int e = tid; e < inv.num_experts; e += 256)
                {
                    const float p = expf(logits[e] - max_val);
                    logits[e] = p;
                    rsum += p;
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                if (lane == 0u) sh.router.warp_max[warp] = rsum;
                __syncthreads();
                if (tid == 0)
                {
                    float gs = 0.0f;
                    for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                    sh.router.warp_max[0] = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                }
                __syncthreads();
                const float inv_sum = sh.router.warp_max[0];
                for (int e = tid; e < inv.num_experts; e += 256)
                    logits[e] *= inv_sum;
                __syncthreads();

                for (int k = 0; k < inv.top_k; ++k)
                {
                    float bv = -1.0f;
                    int32_t bi = inv.num_experts;
                    for (int e = tid; e < inv.num_experts; e += 256)
                    {
                        const float v = logits[e];
                        if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                    }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                    __syncthreads();
                    if (tid == 0)
                    {
                        float gv = -1.0f; int32_t gi = inv.num_experts;
                        for (int w = 0; w < 8; ++w)
                        {
                            if (sh.router.warp_max[w] > gv || (sh.router.warp_max[w] == gv && sh.router.warp_idx[w] < gi))
                            { gv = sh.router.warp_max[w]; gi = sh.router.warp_idx[w]; }
                        }
                        sh.router.top_val[k] = gv;
                        sh.router.top_idx[k] = gi;
                        logits[gi] = -2.0f;
                    }
                    __syncthreads();
                }
                if (tid < inv.top_k)
                {
                    const int32_t eid = sh.router.top_idx[tid];
                    float w = sh.router.top_val[tid];
                    if (inv.norm_topk_prob)
                    {
                        float ts = 0.0f;
                        for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                        if (ts > 0.0f) w /= ts;
                    }
                    inv.routing_indices_out[static_cast<std::size_t>(row) * inv.top_k + tid] = static_cast<float>(eid);
                    inv.routing_weights_out[static_cast<std::size_t>(row) * inv.top_k + tid] = w;
                    const bool is_local = (local_mask == nullptr) || (local_mask[eid] != 0u);
                    if (is_local)
                        atomicAdd(&expert_counts[eid], 1u);
                    if (inv.record_prefill_demand && inv.runtime_layer != nullptr)
                    {
                        atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[eid]), 1ULL);
                        if (is_local)
                            atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_local_histogram[eid]), 1ULL);
                    }
                }
                __syncthreads();
            }
            grid.sync();

            if (cta_id == 0 && tid == 0)
            {
                const std::uint32_t gu_tn = static_cast<std::uint32_t>((inv.routed_intermediate + 63) / 64);
                const std::uint32_t dn_tn = static_cast<std::uint32_t>((inv.hidden + 63) / 64);
                std::uint32_t running = 0u;
                std::uint32_t n_active = 0u;
                std::uint32_t gu_tiles_acc = 0u;
                std::uint32_t dn_tiles_acc = 0u;
                for (int e = 0; e < inv.num_experts; ++e)
                {
                    expert_offsets[e] = running;
                    const std::uint32_t cnt = expert_counts[e];
                    if (cnt > 0u)
                    {
                        const std::uint32_t tm = (cnt + 63u) / 64u;
                        gu_tile_off[n_active] = gu_tiles_acc;
                        dn_tile_off[n_active] = dn_tiles_acc;
                        gu_tiles_acc += tm * gu_tn;
                        dn_tiles_acc += tm * dn_tn;
                        active_experts[n_active++] = e;
                        running += cnt;
                    }
                    expert_counts[e] = 0u;
                }
                expert_offsets[inv.num_experts] = running;
                gu_tile_off[n_active] = gu_tiles_acc;
                dn_tile_off[n_active] = dn_tiles_acc;
                counters[0] = n_active;
                counters[1] = 0u;
                counters[2] = 0u;
            }
            grid.sync();

            const int blocks_h = inv.hidden / 32;
            const int total_pairs = live_rows * inv.top_k;
            for (int p = cta_id; p < total_pairs; p += num_ctas)
            {
                const int row = p / inv.top_k;
                const int slot = p - row * inv.top_k;
                const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                const bool is_local = (local_mask == nullptr) || (local_mask[eid] != 0u);
                if (!is_local)
                {
                    float *dst = inv.route_partials + static_cast<std::size_t>(p) * inv.hidden;
                    for (int c = tid; c < inv.hidden; c += 256)
                        dst[c] = 0.0f;
                }
                else
                {
                    if (tid == 0)
                    {
                        const std::uint32_t pos = expert_offsets[eid] + atomicAdd(&expert_counts[eid], 1u);
                        packed_src[pos] = (row << 8) | slot;
                        sh.norm_256[0] = __uint_as_float(pos);
                    }
                    __syncthreads();
                    const std::uint32_t dst_row = __float_as_uint(sh.norm_256[0]);
                    const int4 *src_c = reinterpret_cast<const int4 *>(ffn_codes + static_cast<std::size_t>(row) * inv.hidden);
                    int4 *dst_c = reinterpret_cast<int4 *>(scat_codes + static_cast<std::size_t>(dst_row) * inv.hidden);
                    for (int v = tid; v < inv.hidden / 16; v += 256)
                        dst_c[v] = src_c[v];
                    for (int b = tid; b < blocks_h; b += 256)
                    {
                        scat_scales[static_cast<std::size_t>(dst_row) * blocks_h + b] =
                            ffn_scales[static_cast<std::size_t>(row) * blocks_h + b];
                        const std::size_t s_src = (static_cast<std::size_t>(row) * blocks_h + b) * 4u;
                        const std::size_t s_dst = (static_cast<std::size_t>(dst_row) * blocks_h + b) * 4u;
                        scat_sums[s_dst + 0] = ffn_sums[s_src + 0];
                        scat_sums[s_dst + 1] = ffn_sums[s_src + 1];
                        scat_sums[s_dst + 2] = ffn_sums[s_src + 2];
                        scat_sums[s_dst + 3] = ffn_sums[s_src + 3];
                    }
                }
                __syncthreads();
            }
        }

        // Phase 5b: Shared Expert FFN (Gate + Up -> SwiGLU + Q8 -> Down -> shared_output)
        if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
        {
            const std::size_t max_sw_blocks = max(
                static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                static_cast<std::size_t>(live_rows) * inv.top_k * (inv.routed_intermediate / 32));
            {
                auto *ffn_codes  = reinterpret_cast<int8_t *>(sptr(7));
                auto *ffn_scales = reinterpret_cast<float *>(sptr(8));
                auto *ffn_sums   = reinterpret_cast<int16_t *>(sptr(9));
                auto *gate_buf   = reinterpret_cast<float *>(sptr(20));
                auto *up_buf     = reinterpret_cast<float *>(sptr(21));
                detail::dispatchShardImmaGemm<Shard>(
                    sh.imma, ffn_codes, ffn_scales, ffn_sums, inv.shared_gate.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{gate_buf, inv.shared_intermediate});
                detail::dispatchShardImmaGemm<Shard>(
                    sh.imma, ffn_codes, ffn_scales, ffn_sums, inv.shared_up.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{up_buf, inv.shared_intermediate});
            }
            grid.sync();

            {
                auto *gate_buf      = reinterpret_cast<float *>(sptr(20));
                auto *up_buf        = reinterpret_cast<float *>(sptr(21));
                auto *swiglu_codes  = reinterpret_cast<int8_t *>(sptr(22));
                auto *swiglu_scales = reinterpret_cast<float *>(sptr(23));
                auto *swiglu_sums   = reinterpret_cast<int16_t *>(swiglu_scales + max_sw_blocks);
                detail::phaseSwiGLUQ8(
                    gate_buf, up_buf, swiglu_codes, swiglu_scales, swiglu_sums,
                    live_rows, inv.shared_intermediate, cta_id, num_ctas);
            }
            grid.sync();

            {
                auto *swiglu_codes  = reinterpret_cast<int8_t *>(sptr(22));
                auto *swiglu_scales = reinterpret_cast<float *>(sptr(23));
                auto *swiglu_sums   = reinterpret_cast<int16_t *>(swiglu_scales + max_sw_blocks);
                detail::dispatchShardImmaGemm<Shard>(
                    sh.imma, swiglu_codes, swiglu_scales, swiglu_sums, inv.shared_down.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.shared_output, inv.hidden});
            }
        }
        grid.sync();

        auto find_active_expert = [](const std::uint32_t *offs, int n_act, std::uint32_t tile_idx) -> int {
            int lo = 0, hi = n_act - 1;
            while (lo < hi)
            {
                const int mid = (lo + hi + 1) >> 1;
                if (offs[mid] <= tile_idx) lo = mid;
                else hi = mid - 1;
            }
            return lo;
        };

        // Phase 6: Dynamic work-stealing over 2 * total_gu_tiles (even = Gate, odd = Up)
        // Re-reads counters from scratch per 64x64 tile -> 0 extra live regs across IMMA -> 0B spills!
        for (;;)
        {
            auto *counters = reinterpret_cast<std::uint32_t *>(sptr(15));
            const int num_active = static_cast<int>(counters[0]);
            auto *gu_tile_off = counters + 8u;
            const std::uint32_t total_gu_work = ((num_active > 0) ? gu_tile_off[num_active] : 0u) * 2u;
            if (total_gu_work == 0u)
                break;
            if (threadIdx.x == 0u)
                sh.norm_256[0] = __uint_as_float(atomicAdd(&counters[1], 1u));
            __syncthreads();
            const std::uint32_t work = __float_as_uint(sh.norm_256[0]);
            __syncthreads();
            if (work >= total_gu_work)
                break;

            const bool is_up = (work & 1u) != 0u;
            const std::uint32_t flat_tile = work >> 1;
            const int ae = find_active_expert(gu_tile_off, num_active, flat_tile);
            const int local_tile = static_cast<int>(flat_tile - gu_tile_off[ae]);
            const int32_t eid = reinterpret_cast<std::int32_t *>(sptr(14))[ae];
            const auto *e_off = reinterpret_cast<std::uint32_t *>(sptr(13));
            const std::uint32_t start_row = e_off[eid];
            const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
            const auto *rt_experts = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
            const DeviceNativeQuantisedMatrixDesc desc = is_up
                ? (rt_experts ? rt_experts[eid].up   : inv.direct_up_descs[eid])
                : (rt_experts ? rt_experts[eid].gate : inv.direct_gate_descs[eid]);
            const int blocks_h = inv.hidden / 32;
            const int Fr = inv.routed_intermediate;
            detail::dispatchShardImmaGemm<Shard>(
                sh.imma,
                reinterpret_cast<int8_t *>(sptr(17))  + static_cast<std::size_t>(start_row) * inv.hidden,
                reinterpret_cast<float *>(sptr(18))   + static_cast<std::size_t>(start_row) * blocks_h,
                reinterpret_cast<int16_t *>(sptr(19)) + static_cast<std::size_t>(start_row) * blocks_h * 4u,
                desc, cnt, local_tile, 0x3fffffff,
                retained_prefill::DirectStoreEpilogue{
                    reinterpret_cast<float *>(sptr(is_up ? 21 : 20)) + static_cast<std::size_t>(start_row) * Fr, Fr});
        }
        grid.sync();

        // Phase 7: SwiGLU + SingleQ8 across ALL scattered local routed rows in one parallel pass
        {
            const int total_scattered = static_cast<int>(reinterpret_cast<std::uint32_t *>(sptr(13))[inv.num_experts]);
            if (total_scattered > 0)
            {
                const std::size_t max_sw_blocks = max(
                    static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                    static_cast<std::size_t>(live_rows) * inv.top_k * (inv.routed_intermediate / 32));
                auto *swiglu_scales = reinterpret_cast<float *>(sptr(23));
                detail::phaseSwiGLUQ8(
                    reinterpret_cast<float *>(sptr(20)), reinterpret_cast<float *>(sptr(21)),
                    reinterpret_cast<int8_t *>(sptr(22)), swiglu_scales,
                    reinterpret_cast<int16_t *>(swiglu_scales + max_sw_blocks),
                    total_scattered, inv.routed_intermediate, cta_id, num_ctas);
            }
        }
        grid.sync();

        // Phase 8: Dynamic work-stealing Routed Down IMMA directly into route_partials[row, slot, col]
        for (;;)
        {
            auto *counters = reinterpret_cast<std::uint32_t *>(sptr(15));
            const int num_active = static_cast<int>(counters[0]);
            auto *dn_tile_off = counters + 8u + (inv.num_experts + 1);
            const std::uint32_t total_dn_tiles = (num_active > 0) ? dn_tile_off[num_active] : 0u;
            if (total_dn_tiles == 0u)
                break;
            if (threadIdx.x == 0u)
                sh.norm_256[0] = __uint_as_float(atomicAdd(&counters[2], 1u));
            __syncthreads();
            const std::uint32_t flat_tile = __float_as_uint(sh.norm_256[0]);
            __syncthreads();
            if (flat_tile >= total_dn_tiles)
                break;

            const int ae = find_active_expert(dn_tile_off, num_active, flat_tile);
            const int local_tile = static_cast<int>(flat_tile - dn_tile_off[ae]);
            const int32_t eid = reinterpret_cast<std::int32_t *>(sptr(14))[ae];
            const auto *e_off = reinterpret_cast<std::uint32_t *>(sptr(13));
            const std::uint32_t start_row = e_off[eid];
            const int cnt = static_cast<int>(e_off[eid + 1] - start_row);
            const auto *rt_experts = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
            const DeviceNativeQuantisedMatrixDesc d_desc = rt_experts ? rt_experts[eid].down : inv.direct_down_descs[eid];
            const int Fr = inv.routed_intermediate;
            const int blocks_fr = Fr / 32;
            const std::size_t max_sw_blocks = max(
                static_cast<std::size_t>(live_rows) * (inv.shared_intermediate / 32),
                static_cast<std::size_t>(live_rows) * inv.top_k * blocks_fr);
            auto *sw_scales = reinterpret_cast<float *>(sptr(23));
            auto *sw_sums   = reinterpret_cast<int16_t *>(sw_scales + max_sw_blocks);
            detail::dispatchShardImmaGemm<Shard>(
                sh.imma,
                reinterpret_cast<int8_t *>(sptr(22)) + static_cast<std::size_t>(start_row) * Fr,
                sw_scales + static_cast<std::size_t>(start_row) * blocks_fr,
                sw_sums   + static_cast<std::size_t>(start_row) * blocks_fr * 4u,
                d_desc, cnt, local_tile, 0x3fffffff,
                detail::RoutedDownScatterEpilogue{
                    inv.route_partials,
                    reinterpret_cast<std::int32_t *>(sptr(16)) + start_row,
                    inv.top_k, inv.hidden});
        }
        grid.sync();

        // Phase 9: Deterministic fixed-order RouteFold (slot 0..top_k-1) + SharedGateAdd
        {
            const int tid = static_cast<int>(threadIdx.x);
            auto *sh_gate_fac = reinterpret_cast<float *>(sptr(10));
            const int total_elems = live_rows * inv.hidden;
            const int total_threads = num_ctas * 256;
            for (int idx = cta_id * 256 + tid; idx < total_elems; idx += total_threads)
            {
                const int row = idx / inv.hidden;
                const int col = idx - row * inv.hidden;
                float sum = 0.0f;
                for (int slot = 0; slot < inv.top_k; ++slot)
                {
                    const float w = inv.routing_weights_out[static_cast<std::size_t>(row) * inv.top_k + slot];
                    const float p = inv.route_partials[(static_cast<std::size_t>(row) * inv.top_k + slot) * inv.hidden + col];
                    sum = __fadd_rn(sum, __fmul_rn(w, p));
                }
                if (inv.routed_out != nullptr)
                    inv.routed_out[idx] = sum;
                if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                    sum = __fadd_rn(sum, __fmul_rn(sh_gate_fac[row], inv.shared_output[idx]));
                inv.combined_out[idx] = sum;
            }
        }
    }
} // namespace llaminar2::cuda::retained_prefill_hc_ffn

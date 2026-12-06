/**
 * @file CUDARetainedPrefillQSA.cuh
 * @brief Persistent cooperative per-layer CUDA QSA Pre-Attention & Post-Attention Prefill megakernels.
 *
 * Mirrors ROCmRetainedPrefillQSA.h for full backend symmetry on sm_86+:
 * - Pre-Attention (`cudaRetainedPrefillQSAPreKernel<Mode>`): collapses replay/row_params
 *   publication, optional previous HC write + BranchRMSNorm + Injection, HC Down (/4-SiLU +
 *   Two-Term Q8), HC Up + ResidualRead + SingleQ8, barrier-free Wq (split Q/fa_gate) + Wk + Wv
 *   + qsa_key + ranking-guarded qsa_query (all 19 codebooks + FP16/BF16/FP32), and per-(row,head)
 *   Q/K RMSNorm + 64-dim RoPE + FP16 KV ring append + ring_head/cached_tokens advance into
 *   ONE resident cooperative sm_86 Tensor-Core launch.
 * - Post-Attention (`cudaRetainedPrefillQSAPostKernel<Mode>`): collapses attn_output sigmoid gate +
 *   SingleQ8 + Wo IMMA projection into ONE resident cooperative sm_86 Tensor-Core launch.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill_qsa
{
    using retained_prefill::PrefillImmaShared;
    using retained_prefill::PrefillTwoTermImmaShared;

    namespace detail
    {
        union PrefillQSAPreShared
        {
            float norm_256[256];
            PrefillImmaShared imma;
            PrefillTwoTermImmaShared two_term;
            struct
            {
                float vals[256];
                float warp_sums[8];
                float s_sin[128];
                float s_cos[128];
            } post;
        };
        static_assert(sizeof(PrefillQSAPreShared) <= 25600u);

        /** @brief Exact 256-lane per-head RMSNorm matching CUDARetainedQSA (no __restrict__ smem / no tid==0 overwrite). */
        __device__ __forceinline__ float qsaPrefillHeadRMSNorm256(
            float val, const float *__restrict__ gamma, float eps, float *warp_sums)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            float sq = val * val;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1)
                sq += __shfl_xor_sync(0xffffffffu, sq, m);
            if (lane == 0u)
                warp_sums[warp] = sq;
            __syncthreads();
            const float total =
                ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) +
                ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
            const float inv_rms = rsqrtf(total / 256.0f + eps);
            return val * inv_rms * gamma[tid];
        }
    } // namespace detail

    /**
     * @brief Resident cooperative sm_86 QSA Pre-Attention Prefill megakernel (1 launch per QSA layer).
     */
    template <PrefillQSAPreCodebookMode Mode>
    __global__ __launch_bounds__(256, Mode == PrefillQSAPreCodebookMode::GeneralCompat ? 1 : 2)
    void cudaRetainedPrefillQSAPreKernel(const __grid_constant__ PrefillQSAPreInvocation inv)
    {
        constexpr bool kCompat = (Mode == PrefillQSAPreCodebookMode::GeneralCompat);
        constexpr uint8_t kProjCb =
            (Mode == PrefillQSAPreCodebookMode::Q8Only) ? 19u :
            (Mode == PrefillQSAPreCodebookMode::Q6Fast) ? 8u :
            (Mode == PrefillQSAPreCodebookMode::Q5Fast) ? 7u : 5u;

        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0)
            return;

        __shared__ detail::PrefillQSAPreShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const int tid = static_cast<int>(threadIdx.x);

        // Phase 0: Publish pre-append QwenSparseReplay & per-row AttentionDeviceParams
        const int prefix = *inv.d_cached_tokens;
        const int cursor = *inv.d_ring_head;
        const int cap = inv.kv_token_capacity;
        const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);
        const int pos0 = inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position;

        if (cta_id == 0 && tid == 0 && inv.replay_out != nullptr)
        {
            if (cursor < 0 || cursor >= cap || prefix < 0 || prefix + live_rows > cap || pos0 < prefix)
                __trap();
            *inv.replay_out = {prefix, live_rows, pos0 - prefix};
        }
        if (inv.row_params_out != nullptr)
        {
            for (int r = cta_id * 256 + tid; r < live_rows; r += num_ctas * 256)
            {
                const int pos_r = inv.position_ids_device ? inv.position_ids_device[r] : (inv.first_position + r);
                inv.row_params_out[r] = {prefix + r + 1, cap, pos_r, 0, origin, cap};
            }
        }

        auto sptr = [&](int idx) -> unsigned char * {
            return static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[idx];
        };

        // Phase 1 + 2a: Optional HC Write + BranchRMSNorm + SingleQ8 + Injection + HC Down
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sptr(0));
            auto *norm_scales = reinterpret_cast<float *>(sptr(1));
            auto *norm_sums   = reinterpret_cast<int16_t *>(sptr(2));
            retained_prefill::phasePrefillHCWriteNormQ8(
                sh.norm_256, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.norm_gain, inv.normalized_out,
                norm_codes, norm_scales, norm_sums, inv.injection, inv.injection_out, cta_id, num_ctas);
            grid.sync();

            if constexpr (kCompat)
            {
                if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out != nullptr)
                {
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, norm_codes, norm_scales, norm_sums, inv.injection.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.injection_out, 4});
                }
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, norm_codes, norm_scales, norm_sums, inv.hc_down.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.raw_down_out, inv.low_rank});
            }
            else
            {
                if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out != nullptr)
                {
                    if (inv.injection.quantised.codebook_id == 19u)
                        retained_prefill::persistentImmaGemmTileLoop<19>(
                            sh.imma, norm_codes, norm_scales, nullptr, inv.injection.quantised, live_rows,
                            cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.injection_out, 4});
                    else
                        __trap();
                }
                retained_prefill::persistentImmaGemmTileLoop<19>(
                    sh.imma, norm_codes, norm_scales, nullptr, inv.hc_down.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.raw_down_out, inv.low_rank});
            }
            grid.sync();
        }

        // Phase 2b + 3a: /4-SiLU + Two-Term Q8 -> HC Up
        {
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
            retained_prefill::phasePrefillHCDownSiluTwoTerm(
                live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            grid.sync();

            if constexpr (kCompat)
            {
                retained_prefill::dispatchTwoTermImmaGemmAll19(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.read_logits_out, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::persistentTwoTermImmaGemm<19>(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.read_logits_out, cta_id, num_ctas);
            }
            grid.sync();
        }

        // Phase 3b + 4: ResidualRead + SingleQ8(mixed) -> Wq/Wk/Wv + qsa_key + optional qsa_query
        {
            auto *mix_codes  = reinterpret_cast<int8_t *>(sptr(7));
            auto *mix_scales = reinterpret_cast<float *>(sptr(8));
            auto *mix_sums   = reinterpret_cast<int16_t *>(sptr(9));
            retained_prefill::phasePrefillHCReadNormQ8(
                sh.norm_256, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                false, nullptr, 0.0f, false, nullptr,
                mix_codes, mix_scales, mix_sums, nullptr, nullptr, cta_id, num_ctas);
            grid.sync();

            const int q_dim = inv.local_q_heads * 256;
            const int kv_dim = inv.local_kv_heads * 256;
            if constexpr (kCompat)
            {
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, mix_codes, mix_scales, mix_sums, inv.wq.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::QSASplitQGateEpilogue{inv.Q, inv.fa_gate, q_dim});
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, mix_codes, mix_scales, mix_sums, inv.wk.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.K, kv_dim});
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, mix_codes, mix_scales, mix_sums, inv.wv.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.V, kv_dim});
            }
            else
            {
                retained_prefill::persistentImmaGemmTileLoop<kProjCb>(
                    sh.imma, mix_codes, mix_scales, mix_sums, inv.wq.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::QSASplitQGateEpilogue{inv.Q, inv.fa_gate, q_dim});
                retained_prefill::persistentImmaGemmTileLoop<kProjCb>(
                    sh.imma, mix_codes, mix_scales, mix_sums, inv.wk.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.K, kv_dim});
                retained_prefill::persistentImmaGemmTileLoop<kProjCb>(
                    sh.imma, mix_codes, mix_scales, mix_sums, inv.wv.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.V, kv_dim});
            }

            const bool run_qsa_query =
                (inv.qsa_query.encoding != WeightEncoding::Absent) &&
                (inv.qsa_query_out != nullptr) &&
                (!inv.qsa_query_ranking_only ||
                 (prefix + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
            for (int which = 0; which < 2; ++which)
            {
                const bool active = (which == 0)
                    ? (inv.qsa_key.encoding != WeightEncoding::Absent && inv.qsa_key_out != nullptr)
                    : run_qsa_query;
                if (!active)
                    continue;
                const PrefillMatrixOperand &w_idx = (which == 0) ? inv.qsa_key : inv.qsa_query;
                float *out_idx = (which == 0) ? inv.qsa_key_out : inv.qsa_query_out;
                if (w_idx.encoding == WeightEncoding::NativeQuantised)
                {
                    if constexpr (kCompat)
                        retained_prefill::dispatchImmaGemmAll19(
                            sh.imma, mix_codes, mix_scales, mix_sums, w_idx.quantised, live_rows,
                            cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{out_idx, w_idx.n});
                    else if (w_idx.quantised.codebook_id == 19u)
                        retained_prefill::persistentImmaGemmTileLoop<19>(
                            sh.imma, mix_codes, mix_scales, nullptr, w_idx.quantised, live_rows,
                            cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{out_idx, w_idx.n});
                    else if (w_idx.quantised.codebook_id == kProjCb)
                        retained_prefill::persistentImmaGemmTileLoop<kProjCb>(
                            sh.imma, mix_codes, mix_scales, mix_sums, w_idx.quantised, live_rows,
                            cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{out_idx, w_idx.n});
                    else
                        __trap();
                }
                else
                {
                    retained_prefill::persistentFloatingProjection(
                        inv.mixed_out, w_idx, out_idx, live_rows, cta_id, num_ctas);
                }
            }
            grid.sync();
        }

        // Phase 5: Per-(row, head) Q/K RMSNorm + 64-dim split-half RoPE + FP16 KV ring append
        //          + canonical device ring_head / cached_tokens advance
        const int n_q = inv.local_q_heads;
        const int n_kv = inv.local_kv_heads;
        const int q_dim = n_q * 256;
        const int kv_dim = n_kv * 256;
        const int heads_per_row = n_q + n_kv;
        const int total_row_heads = live_rows * heads_per_row;
        const int rotary_dim = inv.rotary_dim;
        const int half_rotary = rotary_dim >> 1;

        if (cta_id == 0 && tid == 0)
        {
            *inv.d_ring_head = (cursor + live_rows) % cap;
            const int next_cached = prefix + live_rows;
            *inv.d_cached_tokens = (next_cached > cap) ? cap : next_cached;
        }

        for (int task = cta_id; task < total_row_heads; task += num_ctas)
        {
            const int row = task / heads_per_row;
            const int h = task - row * heads_per_row;
            const int pos_r = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);

            if (tid < half_rotary)
            {
                const float exponent = (2.0f * static_cast<float>(tid)) / static_cast<float>(rotary_dim);
                const float inv_freq = expf(inv.rope_neg_log_theta * exponent);
                __sincosf(static_cast<float>(pos_r) * inv_freq, &sh.post.s_sin[tid], &sh.post.s_cos[tid]);
            }
            __syncthreads();

            if (h < n_q)
            {
                float *q_head = inv.Q + static_cast<std::size_t>(row) * q_dim + h * 256;
                float val = q_head[tid];
                if (inv.q_norm_gamma != nullptr)
                    val = detail::qsaPrefillHeadRMSNorm256(val, inv.q_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                sh.post.vals[tid] = val;
                __syncthreads();
                float out = val;
                if (tid < half_rotary)
                    out = sh.post.vals[tid] * sh.post.s_cos[tid] -
                          sh.post.vals[tid + half_rotary] * sh.post.s_sin[tid];
                else if (tid < rotary_dim)
                {
                    const int p = tid - half_rotary;
                    out = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid] * sh.post.s_cos[p];
                }
                q_head[tid] = out;
                __syncthreads();
            }
            else
            {
                const int kv_h = h - n_q;
                float *k_head = inv.K + static_cast<std::size_t>(row) * kv_dim + kv_h * 256;
                const float *v_head = inv.V + static_cast<std::size_t>(row) * kv_dim + kv_h * 256;
                float kval = k_head[tid];
                const float vval = v_head[tid];
                if (inv.k_norm_gamma != nullptr)
                    kval = detail::qsaPrefillHeadRMSNorm256(kval, inv.k_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                if (!inv.skip_k_rope)
                {
                    sh.post.vals[tid] = kval;
                    __syncthreads();
                    if (tid < half_rotary)
                        kval = sh.post.vals[tid] * sh.post.s_cos[tid] -
                               sh.post.vals[tid + half_rotary] * sh.post.s_sin[tid];
                    else if (tid < rotary_dim)
                    {
                        const int p = tid - half_rotary;
                        kval = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid] * sh.post.s_cos[p];
                    }
                    __syncthreads();
                }
                k_head[tid] = kval;
                const int phys = (cursor + row) % cap;
                const std::size_t byte_off =
                    static_cast<std::size_t>(phys) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                auto *k_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off);
                auto *v_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off);
                k_dst[tid] = __float2half_rn(kval);
                v_dst[tid] = __float2half_rn(vval);
            }
        }
    }

    /**
     * @brief Resident cooperative sm_86 QSA Post-Attention Prefill megakernel (1 launch per QSA layer).
     *
     * Fuses in-place sigmoid output gating (`attn_in_out *= sigmoid(fa_gate)`) + SingleQ8 +
     * Tensor-Core Wo projection -> `wo_out`.
     */
    template <PrefillQSAPostCodebookMode Mode>
    __global__ __launch_bounds__(256, Mode == PrefillQSAPostCodebookMode::GeneralCompat ? 2 : 3)
    void cudaRetainedPrefillQSAPostKernel(const __grid_constant__ PrefillQSAPostInvocation inv)
    {
        constexpr bool kCompat = (Mode == PrefillQSAPostCodebookMode::GeneralCompat);
        constexpr uint8_t kWoCb =
            (Mode == PrefillQSAPostCodebookMode::Q8Only) ? 19u :
            (Mode == PrefillQSAPostCodebookMode::Q6Fast) ? 8u :
            (Mode == PrefillQSAPostCodebookMode::Q5Fast) ? 7u : 5u;

        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0)
            return;

        __shared__ PrefillImmaShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const int warp = static_cast<int>(threadIdx.x >> 5);
        const unsigned lane = threadIdx.x & 31u;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
        auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *q8_sums   = reinterpret_cast<int16_t *>(sb + inv.scratch_off[2]);

        // Phase 1: Fused sigmoid fa_gate + SingleQ8(attn_in_out)
        const int blocks_per_row = inv.feature_dim / 32;
        const int total_blocks = live_rows * blocks_per_row;
        const int total_warps = num_ctas * 8;
        for (int blk = cta_id * 8 + warp; blk < total_blocks; blk += total_warps)
        {
            const std::size_t off = static_cast<std::size_t>(blk) * 32u + lane;
            const float g = 1.0f / (1.0f + expf(-inv.fa_gate[off]));
            const float y = inv.attn_in_out[off] * g;
            inv.attn_in_out[off] = y;
            retained_prefill::quantizeWarp32BlockQ8(
                y,
                q8_codes + static_cast<std::size_t>(blk) * 32u,
                q8_scales + blk,
                q8_sums + static_cast<std::size_t>(blk) * 4u,
                lane);
        }
        grid.sync();

        // Phase 2: Wo [H, feature_dim] IMMA Tensor Core -> wo_out
        if constexpr (kCompat)
        {
            retained_prefill::dispatchImmaGemmAll19(
                sh, q8_codes, q8_scales, q8_sums, inv.wo.quantised, live_rows,
                cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.wo_out, inv.hidden});
        }
        else
        {
            retained_prefill::persistentImmaGemmTileLoop<kWoCb>(
                sh, q8_codes, q8_scales, q8_sums, inv.wo.quantised, live_rows,
                cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.wo_out, inv.hidden});
        }
    }
} // namespace llaminar2::cuda::retained_prefill_qsa

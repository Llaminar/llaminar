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
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDNQSACore.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCUp.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillImma128.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillRouter.cuh"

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
            struct
            {
                float red[256];
                float row[2560];
            } norm_work;
            PrefillImmaShared imma;
            PrefillTwoTermImmaShared two_term;
            retained_prefill::PrefillImma128Shared imma128;
            retained_prefill_gdn_qsa::V2Imma128x128Shared v2_imma128;
            retained_prefill_gdn_qsa::V2Imma64x64Shared v2_imma64;
            struct
            {
                float vals[2][256];
                float warp_sums[8];
                float s_sin[128];
                float s_cos[128];
            } post;
        };
        static_assert(sizeof(PrefillQSAPreShared) <= 23552u);

        /** @brief Exact 256-lane per-head RMSNorm matching CUDARetainedQSA (no __restrict__ smem / no tid==0 overwrite). */
        __device__ __forceinline__ float qsaPrefillHeadRMSNorm256(
            float val, const float *__restrict__ gamma, float eps, float *warp_sums)
        {
            const unsigned tid = static_cast<unsigned>(retained_prefill::localTid());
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
    template <PrefillQSAPreCodebookMode Mode, bool kSkipHC = false>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ >= 1200)
    __global__ __launch_bounds__(256, 1)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, Mode == PrefillQSAPreCodebookMode::GeneralCompat ? 1 : 2)
#endif
    void cudaRetainedPrefillQSAPreKernel(const __grid_constant__ PrefillQSAPreInvocation inv)
    {
        constexpr bool kCompat = (Mode == PrefillQSAPreCodebookMode::GeneralCompat);
        constexpr uint8_t kHcUpCb = (Mode == PrefillQSAPreCodebookMode::Q6Fast_HC6) ? 8u : 19u;
        constexpr uint8_t kProjCb =
            (Mode == PrefillQSAPreCodebookMode::Q8Only) ? 19u :
            (Mode == PrefillQSAPreCodebookMode::Q6Fast || Mode == PrefillQSAPreCodebookMode::Q6Fast_HC6) ? 8u :
            (Mode == PrefillQSAPreCodebookMode::Q5Fast) ? 7u : 5u;

        const int live_rows_init = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows_init <= 0)
            return;

        __shared__ detail::PrefillQSAPreShared sh;
        __shared__ volatile std::uintptr_t s_scratch_addr;

        // Phase 0: Publish pre-append QwenSparseReplay & per-row AttentionDeviceParams
        // Store prefix/cursor/live_rows/cta_id/num_ctas in volatile __shared__ -> 0 live regs across Phases 1..5!
        __shared__ volatile int s_qsa_ctx[6];
        if (retained_prefill::localTid() == 0)
        {
            s_scratch_addr = reinterpret_cast<std::uintptr_t>(inv.scratch);
            s_qsa_ctx[0] = inv.d_cached_tokens ? *inv.d_cached_tokens : 0;
            s_qsa_ctx[1] = inv.d_ring_head ? *inv.d_ring_head : 0;
            s_qsa_ctx[2] = live_rows_init;
            s_qsa_ctx[3] = static_cast<int>(blockIdx.x);
            s_qsa_ctx[4] = static_cast<int>(gridDim.x);
            s_qsa_ctx[5] = 1;
        }
        __syncthreads();
        const volatile int &live_rows = s_qsa_ctx[2];
        const volatile int &cta_id    = s_qsa_ctx[3];
        const volatile int &num_ctas  = s_qsa_ctx[4];
        auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };
        if (inv.d_ring_head != nullptr)
        {
            const int tid0 = retained_prefill::localTid();
            const int prefix = s_qsa_ctx[0];
            const int cursor = s_qsa_ctx[1];
            const int cap = inv.kv_token_capacity;
            const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);
            const int pos0 = inv.position_ids_device ? inv.position_ids_device[0] : inv.first_position;

            if (cta_id == 0 && tid0 == 0 && inv.replay_out != nullptr)
            {
                if (cursor < 0 || cursor >= cap || prefix < 0 || prefix + live_rows > cap || pos0 < prefix)
                    __trap();
                *inv.replay_out = {prefix, live_rows, pos0 - prefix};
            }
            if (inv.row_params_out != nullptr)
            {
                for (int r = cta_id * 256 + tid0; r < live_rows; r += num_ctas * 256)
                {
                    const int pos_r = inv.position_ids_device ? inv.position_ids_device[r] : (inv.first_position + r);
                    inv.row_params_out[r] = {prefix + r + 1, cap, pos_r, 0, origin, cap};
                }
            }
        }

        auto sptr = [&](int idx) -> unsigned char * {
            return reinterpret_cast<unsigned char *>(s_scratch_addr) + inv.scratch_off[idx];
        };

        if constexpr (!kSkipHC)
        {
        // Phase 1 + 2a: Optional HC Write + BranchRMSNorm + SingleQ8 + Injection + HC Down
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sptr(0));
            auto *norm_scales = reinterpret_cast<float *>(sptr(1));
            auto *norm_sums   = kCompat ? reinterpret_cast<int16_t *>(sptr(2)) : nullptr;
            auto *inj_parts   = (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr;
            retained_prefill::phasePrefillHCWriteNormQ8(
                sh.norm_work.red, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.norm_gain,
                (kCompat || (kHcUpCb != 19u && kHcUpCb != 8u)) ? inv.normalized_out : nullptr,
                norm_codes, norm_scales, norm_sums, inv.injection, inv.injection_out, cta_id, num_ctas,
                sh.norm_work.row, inj_parts,
                (kCompat || (kHcUpCb != 19u && kHcUpCb != 8u)) ? nullptr : reinterpret_cast<float *>(sptr(2)));
            grid_sync();
            retained_prefill::phasePrefillHCFoldInjection(
                inv.injection, inj_parts, inv.injection_out, live_rows, cta_id, num_ctas);

            if constexpr (kCompat)
            {
                if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out != nullptr)
                {
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, norm_codes, norm_scales, norm_sums, inv.injection.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.injection_out, 4});
                }
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_down.encoding))
                {
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.normalized_out, inv.hc_down.floating_weights, inv.hc_down.encoding,
                        inv.raw_down_out, nullptr, nullptr, nullptr,
                        live_rows, inv.low_rank, 4 * inv.hidden, inv.low_rank, 0, 1, cta_id, num_ctas);
                }
                else
                {
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, norm_codes, norm_scales, norm_sums, inv.hc_down.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.raw_down_out, inv.low_rank});
                }
            }
            else
            {
                if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out != nullptr)
                {
                    if (inv.injection.quantised.codebook_id == 19u)
                        retained_prefill::persistentHCInjectionQuant<19u>(
                            norm_codes, norm_scales, inv.injection.quantised, live_rows,
                            inv.injection_out, cta_id, num_ctas);
                    else
                        __trap();
                }
                static_assert(sizeof(sh.two_term) >= 20480u, "BK=64 HCDown requires >= 20 KB overlaid SMEM");
                const int dn_sk = retained_prefill::persistentHCDownImmaGemm<19, true>(
                    sh.imma, norm_codes, norm_scales, inv.hc_down.quantised, live_rows,
                    inv.raw_down_out, inv.read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                    nullptr, reinterpret_cast<uint8_t *>(&sh.two_term));
                if (retained_prefill::localTid() == 0) s_qsa_ctx[5] = dn_sk;
                __syncthreads();
            }
            grid_sync();
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
            if (kCompat && retained_prefill::isFloatingWeightEncoding(inv.hc_up.encoding))
            {
                float *act_down = inv.activated_down_out ? inv.activated_down_out : inv.raw_down_out;
                retained_prefill::phasePrefillHCDownSiluFloatOnly(
                    live_rows, inv.low_rank, inv.raw_down_out, act_down, nullptr, 1, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas,
                    (!kCompat && s_qsa_ctx[5] > 1) ? inv.read_logits_out : nullptr, s_qsa_ctx[5]);
            }
            grid_sync();
        }

        // Phase 3a + 3b: Fused HC Up + ResidualRead + canonical SingleQ8
        {
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));

            if constexpr (!kCompat && (kHcUpCb == 19u || kHcUpCb == 8u))
            {
                retained_prefill::persistentFusedHCUpReadQ8<kHcUpCb>(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.hidden,
                    inv.trunk_out, inv.norm_gain, reinterpret_cast<const float *>(sptr(2)),
                    inv.mixed_out,
                    reinterpret_cast<int8_t *>(sptr(7)),
                    reinterpret_cast<float *>(sptr(8)),
                    nullptr,
                    cta_id, num_ctas);
                grid_sync();
            }
            else if constexpr (!kCompat)
            {
                retained_prefill::persistentTwoTermImmaGemm<kHcUpCb>(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.read_logits_out, cta_id, num_ctas);
                grid_sync();
                retained_prefill::phasePrefillHCReadNormQ8(
                    sh.norm_256, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                    false, nullptr, 0.0f, false, nullptr,
                    reinterpret_cast<int8_t *>(sptr(7)),
                    reinterpret_cast<float *>(sptr(8)),
                    nullptr,
                    nullptr, nullptr, cta_id, num_ctas);
                grid_sync();
            }
            else
            {
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_up.encoding))
                {
                    const float *act_down = inv.activated_down_out ? inv.activated_down_out : inv.raw_down_out;
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        act_down, inv.hc_up.floating_weights, inv.hc_up.encoding,
                        inv.read_logits_out, nullptr, nullptr, nullptr,
                        live_rows, 4 * inv.hidden, inv.low_rank, 4 * inv.hidden, 0, 1, cta_id, num_ctas);
                }
                else
                {
                    retained_prefill::dispatchTwoTermImmaGemmAll19(
                        sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_up.quantised, live_rows, inv.read_logits_out, cta_id, num_ctas);
                }
                grid_sync();
                retained_prefill::phasePrefillHCReadNormQ8(
                    sh.norm_256, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                    false, nullptr, 0.0f, false, nullptr,
                    reinterpret_cast<int8_t *>(sptr(7)),
                    reinterpret_cast<float *>(sptr(8)),
                    reinterpret_cast<int16_t *>(sptr(9)),
                    nullptr, nullptr, cta_id, num_ctas);
                grid_sync();
            }
        }
        }
        else
        {
            retained_prefill::phasePrefillSkipHCQuantizeMixed<false>(
                nullptr, live_rows, inv.hidden, inv.mixed_out,
                false, nullptr, 0.0f, false, nullptr,
                reinterpret_cast<int8_t *>(sptr(7)),
                reinterpret_cast<float *>(sptr(8)),
                kCompat ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                nullptr, nullptr, cta_id, num_ctas);
            grid_sync();
        }

        // Phase 4: Wq/Wk/Wv + qsa_key + optional qsa_query on canonical 328 TOPS Q8_0 IMMA
        {
            __shared__ volatile int s_prev_t;
            if (retained_prefill::localTid() == 0)
                s_prev_t = 0;
            __syncthreads();
            if constexpr (kCompat)
            {
                const bool term_only = inv.terminal_row_only;
                const int q_rows = term_only ? 1 : live_rows;
                const int q_dim = inv.local_q_heads * 256;
                const std::size_t q_row_off = term_only ? static_cast<std::size_t>(live_rows - 1) : 0u;
                const std::size_t q_h_off = q_row_off * static_cast<std::size_t>(inv.hidden);
                const std::size_t q_blk_off = q_row_off * static_cast<std::size_t>(inv.hidden >> 5);
                float *q_dst = inv.Q + q_row_off * static_cast<std::size_t>(q_dim);
                float *gate_dst = inv.fa_gate + q_row_off * static_cast<std::size_t>(q_dim);
                const int kv_dim = inv.local_kv_heads * 256;
                if (retained_prefill::isFloatingWeightEncoding(inv.wq.encoding))
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.mixed_out + q_h_off, inv.wq.floating_weights, inv.wq.encoding,
                        q_dst, gate_dst, nullptr, nullptr,
                        q_rows, q_dim * 2, inv.hidden, q_dim, 0, 1, cta_id, num_ctas,
                        retained_prefill::FloatGemmEpilogue::QSASplitQGate);
                else
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma,
                        reinterpret_cast<int8_t *>(sptr(7)) + q_h_off,
                        reinterpret_cast<float *>(sptr(8)) + q_blk_off,
                        reinterpret_cast<int16_t *>(sptr(9)) + q_blk_off * 4u,
                        inv.wq.quantised, q_rows,
                        cta_id, num_ctas, retained_prefill::QSASplitQGateEpilogue{q_dst, gate_dst, q_dim});
                if (retained_prefill::isFloatingWeightEncoding(inv.wk.encoding))
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.mixed_out, inv.wk.floating_weights, inv.wk.encoding,
                        inv.K, nullptr, nullptr, nullptr,
                        live_rows, kv_dim, inv.hidden, kv_dim, 0, 1, cta_id, num_ctas);
                else
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        reinterpret_cast<int16_t *>(sptr(9)), inv.wk.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.K, kv_dim});
                if (retained_prefill::isFloatingWeightEncoding(inv.wv.encoding))
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.mixed_out, inv.wv.floating_weights, inv.wv.encoding,
                        inv.V, nullptr, nullptr, nullptr,
                        live_rows, kv_dim, inv.hidden, kv_dim, 0, 1, cta_id, num_ctas);
                else
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        reinterpret_cast<int16_t *>(sptr(9)), inv.wv.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.V, kv_dim});
            }
            else
            {
                // Unified single-instance barrier-free CTA-rotated IMMA loop across Wq(0) -> Wk(1) -> Wv(2) -> qsa_key(3) -> qsa_query(4):
                // M>=128 uses 128x128 (V2Imma128x128BK32 for Q6_K, cp.async persistentImma128x128 for Q8_0/Q5_K/Q4_K)
                // so Wk+Wv+qsa_key+qsa_query (52 tiles <= 128 free Wq wave-2 CTAs) fit with 0 Wave-3 spill;
                // M<128 / terminal_row_only uses V2Imma64x64BK64 (-32.5 us/L at M=95!).
                // Single call site per tile shape cuts QSAShard1 .text by ~60 KB and guarantees 0 live loop regs -> 0B spills!
                __shared__ volatile int s_kv;
                if (retained_prefill::localTid() == 0) s_kv = 0;
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    const int kv = s_kv;
                    if (kv >= 5) break;
                    bool run_imma = (kv < 3);
                    if (kv == 3)
                        run_imma = (inv.qsa_key.encoding == WeightEncoding::NativeQuantised &&
                                    inv.qsa_key_out != nullptr && inv.qsa_key.quantised.codebook_id == kProjCb);
                    else if (kv == 4)
                        run_imma = (inv.qsa_query.encoding == WeightEncoding::NativeQuantised &&
                                    inv.qsa_query_out != nullptr && inv.qsa_query.quantised.codebook_id == kProjCb &&
                                    (!inv.qsa_query_ranking_only ||
                                     (s_qsa_ctx[0] + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow));
                    if (run_imma)
                    {
                        const bool kv_term = inv.terminal_row_only && (kv == 0 || kv == 4);
                        const int kv_rows = kv_term ? 1 : static_cast<int>(live_rows);
                        const std::size_t kv_r_off = kv_term ? static_cast<std::size_t>(live_rows - 1) : 0u;
                        const int q_dim = inv.local_q_heads * 256;
                        const DeviceNativeQuantisedMatrixDesc *w_mat =
                            (kv == 0) ? &inv.wq.quantised :
                            (kv == 1) ? &inv.wk.quantised :
                            (kv == 2) ? &inv.wv.quantised :
                            (kv == 3) ? &inv.qsa_key.quantised : &inv.qsa_query.quantised;
                        float *out_mat =
                            (kv == 0) ? (inv.Q + kv_r_off * static_cast<std::size_t>(q_dim)) :
                            (kv == 1) ? inv.K :
                            (kv == 2) ? inv.V :
                            (kv == 3) ? inv.qsa_key_out :
                                        (inv.qsa_query_out + kv_r_off * 512u);
                        float *out_mat1 = (kv == 0) ? (inv.fa_gate + kv_r_off * static_cast<std::size_t>(q_dim)) : nullptr;
                        const int8_t *in_codes = reinterpret_cast<const int8_t *>(sptr(7)) + kv_r_off * static_cast<std::size_t>(inv.hidden);
                        const float *in_scales = reinterpret_cast<const float *>(sptr(8)) + kv_r_off * static_cast<std::size_t>(inv.hidden >> 5);
                        const int out_ld = (kv == 0) ? q_dim : ((kv < 3) ? (inv.local_kv_heads * 256) : w_mat->n);
                        const int rot_cta = (cta_id + num_ctas - (s_prev_t % num_ctas)) % num_ctas;
                        const int t128_cnt = ((kv_rows + 127) / 128) * ((w_mat->n + 127) / 128);
                        if (kv_rows >= 128 && !(kProjCb == 8u && w_mat->codebook_id == 19u))
                        {
                            __syncthreads();
                            if (retained_prefill::localTid() == 0)
                                s_prev_t = s_prev_t + t128_cnt;
                            __syncthreads();
                            if constexpr (kProjCb == 8u)
                            {
                                retained_prefill_gdn_qsa::persistentV2Imma128x128BK32<8u, retained_prefill::PrefillEpilogueKind::QSASplitQGate>(
                                    sh.v2_imma128, in_codes, in_scales, *w_mat, kv_rows, out_mat,
                                    out_mat1, out_ld, rot_cta, num_ctas);
                            }
                            else
                            {
                                retained_prefill::persistentImma128x128<kProjCb, retained_prefill::PrefillEpilogueKind::QSASplitQGate, 128>(
                                    sh.imma128, in_codes, in_scales, *w_mat, kv_rows, out_mat,
                                    out_mat1, out_ld, rot_cta, num_ctas, 1, 0, nullptr, true);
                            }
                        }
                        else
                        {
                            __syncthreads();
                            if (retained_prefill::localTid() == 0)
                                s_prev_t = s_prev_t + ((kv_rows + 63) / 64) * ((w_mat->n + 63) / 64);
                            __syncthreads();
                            if constexpr (kProjCb == 8u)
                            {
                                if (w_mat->codebook_id == 19u)
                                    retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<19u, retained_prefill::PrefillEpilogueKind::DirectStore>(
                                        sh.v2_imma64, in_codes, in_scales, *w_mat, kv_rows, out_mat,
                                        nullptr, out_ld, rot_cta, num_ctas);
                                else
                                    retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<8u, retained_prefill::PrefillEpilogueKind::QSASplitQGate>(
                                        sh.v2_imma64, in_codes, in_scales, *w_mat, kv_rows, out_mat,
                                        out_mat1, out_ld, rot_cta, num_ctas);
                            }
                            else
                            {
                                retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<kProjCb, retained_prefill::PrefillEpilogueKind::QSASplitQGate>(
                                    sh.v2_imma64, in_codes, in_scales, *w_mat, kv_rows, out_mat,
                                    out_mat1, out_ld, rot_cta, num_ctas);
                            }
                        }
                        asm volatile("" ::: "memory");
                    }
                    __syncthreads();
                    if (retained_prefill::localTid() == 0) s_kv = s_kv + 1;
                    __syncthreads();
                }
            }

            // Free-CTA wave-tail pool: when Wq/Wk/Wv leaves >= 32 idle CTAs in its final partial wave,
            // run BF16/FP16 qsa_key + qsa_query exclusively on those idle CTAs (and in parallel at M<128)
            // so P4b Indexer hides completely behind Wq/Wk/Wv wave tail with 0 extra grid_sync & 0-ULP!
            __shared__ volatile int s_which;
            __shared__ volatile int s_idx_t;
            __shared__ volatile int s_kv_rem;
            if (retained_prefill::localTid() == 0)
            {
                s_which = 0;
                s_idx_t = 0;
                s_kv_rem = s_prev_t % num_ctas;
            }
            __syncthreads();
#pragma unroll 1
            for (;;)
            {
                const int which = s_which;
                if (which >= 2) break;
                const bool active = (which == 0)
                    ? (inv.qsa_key.encoding != WeightEncoding::Absent && inv.qsa_key_out != nullptr)
                    : ((inv.qsa_query.encoding != WeightEncoding::Absent) &&
                       (inv.qsa_query_out != nullptr) &&
                       (!inv.qsa_query_ranking_only ||
                        (s_qsa_ctx[0] + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow));
                if (active)
                {
                    const bool idx_term = inv.terminal_row_only && (which == 1);
                    const int idx_rows = idx_term ? 1 : live_rows;
                    const std::size_t idx_r_off = idx_term ? static_cast<std::size_t>(live_rows - 1) : 0u;
                    const std::size_t idx_h_off = idx_r_off * static_cast<std::size_t>(inv.hidden);
                    const std::size_t idx_blk_off = idx_r_off * static_cast<std::size_t>(inv.hidden >> 5);
                    const PrefillMatrixOperand &w_idx = (which == 0) ? inv.qsa_key : inv.qsa_query;
                    float *out_idx = (which == 0)
                        ? inv.qsa_key_out
                        : (inv.qsa_query_out + idx_r_off * 512u);
                    const bool already_done = !kCompat &&
                        (w_idx.encoding == WeightEncoding::NativeQuantised) &&
                        (w_idx.quantised.codebook_id == kProjCb);
                    if (!already_done)
                    {
                        const bool use_tc16 = !kCompat &&
                            (w_idx.encoding == WeightEncoding::FP16 || w_idx.encoding == WeightEncoding::BF16) &&
                            live_rows >= 16 && w_idx.n >= 32 && ((w_idx.k & 31) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(inv.mixed_out) & 15u) == 0u) &&
                            ((reinterpret_cast<std::uintptr_t>(w_idx.floating_weights) & 15u) == 0u);
                        if (use_tc16)
                        {
                            const int kv_rem = s_kv_rem;
                            const int free_ctas = (kv_rem > 0) ? (num_ctas - kv_rem) : 0;
                            const bool use_free_pool = (free_ctas >= 32);
                            const int pool_num = use_free_pool ? free_ctas : num_ctas;
                            const int idx_rot = use_free_pool ? (s_idx_t % pool_num) : (s_prev_t % num_ctas);
                            const bool run_cta = !use_free_pool || (cta_id >= kv_rem);
                            const int idx_cta = use_free_pool
                                ? ((cta_id - kv_rem + pool_num - idx_rot) % pool_num)
                                : ((cta_id + num_ctas - idx_rot) % num_ctas);
                            __syncthreads();
                            if (retained_prefill::localTid() == 0)
                            {
                                const int tile_cnt = ((idx_rows + 31) / 32) * ((w_idx.n + 63) / 64);
                                if (use_free_pool)
                                    s_idx_t = s_idx_t + tile_cnt;
                                else
                                    s_prev_t = s_prev_t + tile_cnt;
                            }
                            __syncthreads();
                            if (run_cta)
                            {
                                retained_prefill::persistentF32x16TC(
                                    reinterpret_cast<uint8_t *>(&sh.two_term),
                                    inv.mixed_out + idx_h_off, static_cast<const uint16_t *>(w_idx.floating_weights),
                                    out_idx, nullptr, 1, idx_rows, w_idx.n, w_idx.k, idx_cta, pool_num,
                                    w_idx.encoding == WeightEncoding::BF16);
                            }
                        }
                        else
                        {
                            const int idx_cta = !kCompat
                                ? ((cta_id + num_ctas - (s_prev_t % num_ctas)) % num_ctas)
                                : cta_id;
                            if (!kCompat)
                            {
                                __syncthreads();
                                if (retained_prefill::localTid() == 0)
                                    s_prev_t = s_prev_t + ((idx_rows + 63) / 64) * ((w_idx.n + 63) / 64);
                                __syncthreads();
                            }
                            if (w_idx.encoding == WeightEncoding::NativeQuantised)
                            {
                                if constexpr (kCompat)
                                    retained_prefill::dispatchImmaGemmAll19(
                                        sh.imma,
                                        reinterpret_cast<int8_t *>(sptr(7)) + idx_h_off,
                                        reinterpret_cast<float *>(sptr(8)) + idx_blk_off,
                                        reinterpret_cast<int16_t *>(sptr(9)) + idx_blk_off * 4u,
                                        w_idx.quantised, idx_rows,
                                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{out_idx, w_idx.n});
                                else if (w_idx.quantised.codebook_id == 19u)
                                    retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<19u, retained_prefill::PrefillEpilogueKind::DirectStore>(
                                        sh.v2_imma64,
                                        reinterpret_cast<const int8_t *>(sptr(7)) + idx_h_off,
                                        reinterpret_cast<const float *>(sptr(8)) + idx_blk_off,
                                        w_idx.quantised, idx_rows, out_idx, nullptr, w_idx.n, idx_cta, num_ctas);
                                else
                                    __trap();
                            }
                            else
                            {
                                retained_prefill::persistentFloatingProjection<false>(
                                    inv.mixed_out + idx_h_off, w_idx, out_idx, idx_rows, idx_cta, num_ctas, kCompat ? &sh.imma : nullptr);
                            }
                        }
                        asm volatile("" ::: "memory");
                    }
                }
                __syncthreads();
                if (retained_prefill::localTid() == 0) s_which = s_which + 1;
                __syncthreads();
            }
            grid_sync();
        }

        // Phase 5: Per-(row, head) Q/K RMSNorm + 64-dim split-half RoPE + FP16 KV ring append
        //          + canonical device ring_head / cached_tokens advance
        const int tid = retained_prefill::localTid();
        const int prefix = s_qsa_ctx[0];
        const int cursor = s_qsa_ctx[1];
        const int cap = inv.kv_token_capacity;
        const int n_q = inv.local_q_heads;
        const int n_kv = inv.local_kv_heads;
        const int q_dim = n_q * 256;
        const int kv_dim = n_kv * 256;
        const int heads_per_row = n_q + n_kv;
        const int rotary_dim = inv.rotary_dim;
        const int half_rotary = rotary_dim >> 1;

        if (cta_id == 0 && tid == 0 && inv.d_ring_head != nullptr)
        {
            *inv.d_ring_head = (cursor + live_rows) % cap;
            const int next_cached = prefix + live_rows;
            *inv.d_cached_tokens = (next_cached > cap) ? cap : next_cached;
        }

        // Parallel (row, head_group) schedule eliminates M=95 / wave-3 CTA starvation (0-ULP exact!)
        // + ping-pong sh.post.vals[2][256] eliminates trailing per-head __syncthreads() (-33% barriers).
        auto process_head = [&](int row, int phys, int h, int pp) __attribute__((always_inline)) {
            if (h < n_q)
            {
                float *q_head = inv.Q + static_cast<std::size_t>(row) * q_dim + h * 256;
                float val = q_head[tid];
                if (inv.q_norm_gamma != nullptr)
                    val = detail::qsaPrefillHeadRMSNorm256(val, inv.q_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                sh.post.vals[pp][tid] = val;
                __syncthreads();
                float out = val;
                if (tid < half_rotary)
                    out = sh.post.vals[pp][tid] * sh.post.s_cos[tid] -
                          sh.post.vals[pp][tid + half_rotary] * sh.post.s_sin[tid];
                else if (tid < rotary_dim)
                {
                    const int p = tid - half_rotary;
                    out = sh.post.vals[pp][p] * sh.post.s_sin[p] + sh.post.vals[pp][tid] * sh.post.s_cos[p];
                }
                q_head[tid] = out;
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
                    sh.post.vals[pp][tid] = kval;
                    __syncthreads();
                    if (tid < half_rotary)
                        kval = sh.post.vals[pp][tid] * sh.post.s_cos[tid] -
                               sh.post.vals[pp][tid + half_rotary] * sh.post.s_sin[tid];
                    else if (tid < rotary_dim)
                    {
                        const int p = tid - half_rotary;
                        kval = sh.post.vals[pp][p] * sh.post.s_sin[p] + sh.post.vals[pp][tid] * sh.post.s_cos[p];
                    }
                }
                else if (inv.k_norm_gamma != nullptr)
                {
                    __syncthreads();
                }
                k_head[tid] = kval;
                if (inv.kv_keys_data != nullptr)
                {
                const std::size_t byte_off =
                    static_cast<std::size_t>(phys) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                if (!inv.kv_is_q8_1)
                {
                    auto *k_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off);
                    auto *v_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off);
                    k_dst[tid] = __float2half_rn(kval);
                    v_dst[tid] = __float2half_rn(vval);
                }
                else
                {
                    // Ensure all warps finish reading sh.post.vals[pp] from RoPE before reusing it for FWHT.
                    __syncthreads();
                    const int blk = tid >> 5;
                    const int lane = tid & 31;
#pragma unroll 1
                    for (int is_v = 0; is_v < 2; ++is_v)
                    {
                        const float src_val = is_v ? vval : kval;
                        const auto basis = is_v ? inv.kv_v_hadamard_basis : inv.kv_k_hadamard_basis;
                        void *const bank = is_v ? inv.kv_values_data : inv.kv_keys_data;
                        const float rot = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                            src_val, sh.post.vals[pp], tid, 256, basis, rotary_dim);
                        auto *dst = reinterpret_cast<Q8_1Block *>(static_cast<unsigned char *>(bank) + byte_off);
                        llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(rot, dst + blk, lane);
                    }
                }
                }
            }
        };

        auto load_rope_row = [&](int row) __attribute__((always_inline)) {
            __syncthreads();
            const int pos_r = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
            if (tid < half_rotary)
            {
                const float exponent = (2.0f * static_cast<float>(tid)) / static_cast<float>(rotary_dim);
                const float inv_freq = expf(inv.rope_neg_log_theta * exponent);
                __sincosf(static_cast<float>(pos_r) * inv_freq, &sh.post.s_sin[tid], &sh.post.s_cos[tid]);
            }
            __syncthreads();
        };

        // Single unified task loop keeps Phase 5 process_head instantiated once per kernel (saving .text!).
        const bool term = inv.terminal_row_only;
        const int grp_sz = term ? 1 : ((live_rows >= num_ctas) ? heads_per_row : ((live_rows >= 64) ? 2 : 1));
        const int n_hgrps = term ? 1 : ((heads_per_row + grp_sz - 1) / grp_sz);
        const int kv_prefix_tasks = (live_rows - 1) * n_kv;
        const int total_tasks = term ? (kv_prefix_tasks + heads_per_row) : (live_rows * n_hgrps);
        int pp = 0;
        for (int task = cta_id; task < total_tasks; task += num_ctas)
        {
            int row, h0, h1;
            if (term)
            {
                if (task < kv_prefix_tasks)
                {
                    row = task / n_kv;
                    h0 = n_q + (task - row * n_kv);
                }
                else
                {
                    row = live_rows - 1;
                    h0 = task - kv_prefix_tasks;
                }
                h1 = h0 + 1;
            }
            else
            {
                row = task / n_hgrps;
                const int hg = task - row * n_hgrps;
                h0 = hg * grp_sz;
                h1 = min(heads_per_row, h0 + grp_sz);
            }
            if (h0 < n_q || !inv.skip_k_rope)
                load_rope_row(row);
            const int phys = (cap > 0) ? ((cursor + row) % cap) : 0;
            for (int h = h0; h < h1; ++h)
            {
                process_head(row, phys, h, pp);
                pp ^= 1;
            }
        }
    }

    /**
     * @brief Resident cooperative sm_86 QSA Post-Attention Prefill megakernel (1 launch per QSA layer).
     *
     * Fuses in-place sigmoid output gating (`attn_in_out *= sigmoid(fa_gate)`) + SingleQ8 +
     * Tensor-Core Wo projection (`V2Imma128x128BK32` / `V2Imma64x64BK64`) -> `wo_out`.
     */
    template <PrefillQSAPostCodebookMode Mode>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    __global__ __launch_bounds__(256, 1)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, Mode == PrefillQSAPostCodebookMode::GeneralCompat ? 1 : 2)
#endif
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

        union
        {
            PrefillImmaShared imma;
            retained_prefill::PrefillImma128Shared imma128;
            retained_prefill_gdn_qsa::V2Imma128x128Shared v2_imma128;
            retained_prefill_gdn_qsa::V2Imma64x64Shared v2_imma64;
        } __shared__ sh;
        __shared__ volatile std::uintptr_t s_post_scratch;
        __shared__ volatile int s_post_ctx[5];
        if (retained_prefill::localTid() == 0)
        {
            s_post_scratch = reinterpret_cast<std::uintptr_t>(inv.scratch);
            s_post_ctx[0] = live_rows;
            s_post_ctx[1] = static_cast<int>(blockIdx.x);
            s_post_ctx[2] = static_cast<int>(gridDim.x);
            s_post_ctx[3] = 0;
            s_post_ctx[4] = 1;
        }
        __syncthreads();
        const volatile int &v_live_rows = s_post_ctx[0];
        const volatile int &cta_id      = s_post_ctx[1];
        const volatile int &num_ctas    = s_post_ctx[2];
        auto post_sptr = [&](int idx) -> unsigned char * {
            return reinterpret_cast<unsigned char *>(s_post_scratch) + inv.scratch_off[idx];
        };
        auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };

        // Phase 1: Fused sigmoid fa_gate + canonical SingleQ8 (scoped so pointers die before Phase 2 IMMA!)
        {
            const int warp = static_cast<int>((retained_prefill::localTid() >> 5));
            const unsigned lane = (static_cast<unsigned>(retained_prefill::localTid()) & 31u);
            auto *q8_codes  = reinterpret_cast<int8_t *>(post_sptr(0));
            auto *q8_scales = reinterpret_cast<float *>(post_sptr(1));
            auto *q8_sums   = reinterpret_cast<int16_t *>(post_sptr(2));
            const bool term_only = inv.terminal_row_only;
            const int post_rows = term_only ? 1 : v_live_rows;
            const std::size_t row_off = term_only
                ? static_cast<std::size_t>(v_live_rows - 1) * static_cast<std::size_t>(inv.feature_dim)
                : 0u;
            float *attn_base = inv.attn_in_out + row_off;
            const float *gate_base = inv.fa_gate + row_off;
            const int blocks_per_row = inv.feature_dim / 32;
            const int total_blocks = post_rows * blocks_per_row;
            const int total_warps = num_ctas * 8;
            const bool stream_io = (post_rows > 128);
            for (int blk = cta_id * 8 + warp; blk < total_blocks; blk += total_warps)
            {
                const std::size_t off = static_cast<std::size_t>(blk) * 32u + lane;
                const float gv = stream_io ? retained_prefill::ldcs_f32(gate_base + off) : gate_base[off];
                const float g = 1.0f / (1.0f + expf(-gv));
                const float y = attn_base[off] * g;
                if (stream_io)
                    retained_prefill::stcs_f32(attn_base + off, y);
                else
                    attn_base[off] = y;
                retained_prefill::quantizeWarp32BlockQ8(
                    y,
                    q8_codes + static_cast<std::size_t>(blk) * 32u,
                    q8_scales + blk,
                    kCompat ? (q8_sums + static_cast<std::size_t>(blk) * 4u) : nullptr,
                    lane);
            }
            grid_sync();
        }

        // Phase 2: Wo [H, feature_dim] V2Imma128x128BK32 / V2Imma64x64BK64 (exact BASE sk!) -> wo_out
        if constexpr (kCompat)
        {
            const int post_rows = inv.terminal_row_only ? 1 : v_live_rows;
            if (retained_prefill::isFloatingWeightEncoding(inv.wo.encoding))
            {
                const std::size_t row_off = inv.terminal_row_only
                    ? static_cast<std::size_t>(v_live_rows - 1) * static_cast<std::size_t>(inv.feature_dim)
                    : 0u;
                (void)retained_prefill::runPrefillFloatGemm(
                    reinterpret_cast<uint8_t *>(&sh),
                    inv.attn_in_out + row_off, inv.wo.floating_weights, inv.wo.encoding,
                    inv.wo_out, nullptr, nullptr, nullptr,
                    post_rows, inv.hidden, inv.feature_dim, inv.hidden, 0, 1, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::dispatchImmaGemmAll19<retained_prefill::DirectStoreEpilogue, 0>(
                    sh.imma,
                    reinterpret_cast<int8_t *>(post_sptr(0)),
                    reinterpret_cast<float *>(post_sptr(1)),
                    reinterpret_cast<int16_t *>(post_sptr(2)),
                    inv.wo.quantised, post_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.wo_out, inv.hidden});
            }
        }
        else
        {
            // Derive BM and post_sk from live_rows (not post_rows=1) so Track 31B terminal_row_only
            // preserves exact K-split summation order and 0-ULP bit-identity with non-trimmed prefill!
            if (retained_prefill::localTid() == 0)
            {
                const int lr = v_live_rows;
                const std::size_t avail_bytes = (inv.scratch_bytes > inv.scratch_off[2])
                    ? (inv.scratch_bytes - inv.scratch_off[2]) : 0u;
                const int max_sk_mem = static_cast<int>(
                    avail_bytes / (sizeof(float) * static_cast<std::size_t>(lr) * static_cast<std::size_t>(max(1, inv.hidden))));
                const int max_sk_blk = static_cast<int>(inv.wo.quantised.blocks_per_row) / 8;
                const bool can_128 = (lr >= 128);
                int sk = 1;
                if (can_128)
                {
                    const int t128 = ((lr + 127) / 128) * ((inv.wo.quantised.n + 127) / 128);
                    const int t64x128 = ((lr + 63) / 64) * ((inv.wo.quantised.n + 127) / 128);
                    if (kWoCb == 8u && t128 < num_ctas && (t64x128 * 4 >= num_ctas * 3))
                    {
                        // 1-wave BM=64 BN=128 Q6_K sk=1 (e.g. M=512 N=2560 -> 160 tiles, kills Split-K fold & saves -33 us/L;
                        // terminal_row_only uses V2Imma64x64BK64<8u> at sk=1 -> strict 0-ULP identical K-order!).
                        s_post_ctx[3] = 2;
                        s_post_ctx[4] = 1;
                    }
                    else
                    {
                        if (t128 < num_ctas)
                        {
                            const int want = num_ctas / max(1, t128);
                            sk = min(min(want, 4), min(max_sk_mem, max_sk_blk));
                            if (sk < 1) sk = 1;
                        }
                        const int take_128 = (t128 >= num_ctas || sk >= 2) ? 1 : 0;
                        s_post_ctx[3] = take_128;
                        s_post_ctx[4] = take_128 ? sk : 1;
                    }
                }
                else
                {
                    s_post_ctx[3] = 0;
                }
                if (s_post_ctx[3] == 0)
                {
                    const int t64 = ((lr + 63) / 64) * ((inv.wo.quantised.n + 63) / 64);
                    int sk64 = 1;
                    if (t64 < num_ctas)
                    {
                        const int want64 = num_ctas / max(1, t64);
                        sk64 = min(min(want64, 4), min(max_sk_mem, max_sk_blk));
                        if (sk64 < 1) sk64 = 1;
                    }
                    s_post_ctx[4] = sk64;
                }
            }
            __syncthreads();
            // Keep exact same `post_sk` factor (0-ULP K-reduction order!), writing ks=0 directly to wo_out!
            if (s_post_ctx[3] == 2 && !inv.terminal_row_only)
            {
                if constexpr (kWoCb == 8u)
                {
                    retained_prefill_gdn_qsa::persistentV2Imma64x128BK32Q6K(
                        sh.v2_imma128,
                        reinterpret_cast<const int8_t *>(post_sptr(0)),
                        reinterpret_cast<const float *>(post_sptr(1)),
                        inv.wo.quantised, v_live_rows,
                        inv.wo_out, inv.hidden, cta_id, num_ctas);
                }
            }
            else if (s_post_ctx[3] != 0 && !inv.terminal_row_only)
            {
                if constexpr (kWoCb == 8u || kWoCb == 7u || kWoCb == 5u)
                {
                    retained_prefill_gdn_qsa::persistentV2Imma128x128BK32<kWoCb, retained_prefill::PrefillEpilogueKind::SplitKStore, retained_prefill::imma128_detail::kSkInPlace>(
                        sh.v2_imma128,
                        reinterpret_cast<const int8_t *>(post_sptr(0)),
                        reinterpret_cast<const float *>(post_sptr(1)),
                        inv.wo.quantised, v_live_rows,
                        inv.wo_out, nullptr,
                        inv.hidden, cta_id, num_ctas, s_post_ctx[4], 2, reinterpret_cast<float *>(post_sptr(2)));
                }
                else
                {
                    retained_prefill::persistentImma128x128<kWoCb, retained_prefill::PrefillEpilogueKind::SplitKStore, 128, retained_prefill::imma128_detail::kSkInPlace>(
                        sh.imma128,
                        reinterpret_cast<const int8_t *>(post_sptr(0)),
                        reinterpret_cast<const float *>(post_sptr(1)),
                        inv.wo.quantised, v_live_rows,
                        inv.wo_out, nullptr,
                        inv.hidden, cta_id, num_ctas, s_post_ctx[4], 2, reinterpret_cast<float *>(post_sptr(2)), true);
                }
            }
            else
            {
                retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<kWoCb, retained_prefill::PrefillEpilogueKind::SplitKStore, retained_prefill::imma128_detail::kSkInPlace>(
                    sh.v2_imma64,
                    reinterpret_cast<const int8_t *>(post_sptr(0)),
                    reinterpret_cast<const float *>(post_sptr(1)),
                    inv.wo.quantised, inv.terminal_row_only ? 1 : v_live_rows,
                    inv.wo_out, nullptr,
                    inv.hidden, cta_id, num_ctas, s_post_ctx[4], 2, reinterpret_cast<float *>(post_sptr(2)));
            }
            if (s_post_ctx[4] > 1)
            {
                grid_sync();
                retained_prefill::foldImma128SplitKInPlace(
                    inv.wo_out, reinterpret_cast<const float *>(post_sptr(2)),
                    inv.terminal_row_only ? 1 : v_live_rows, inv.hidden, s_post_ctx[4], cta_id, num_ctas);
            }
        }
    }
} // namespace llaminar2::cuda::retained_prefill_qsa

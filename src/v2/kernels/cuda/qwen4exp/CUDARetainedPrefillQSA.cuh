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
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCUp.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHmma.cuh"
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
            retained_prefill::PrefillHmmaShared hmma;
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
    template <PrefillQSAPreCodebookMode Mode>
    __global__ __launch_bounds__(256, Mode == PrefillQSAPreCodebookMode::GeneralCompat ? 1 : 2)
    void cudaRetainedPrefillQSAPreKernel(const __grid_constant__ PrefillQSAPreInvocation inv)
    {
        constexpr bool kCompat = (Mode == PrefillQSAPreCodebookMode::GeneralCompat);
        constexpr uint8_t kProjCb =
            (Mode == PrefillQSAPreCodebookMode::Q8Only) ? 19u :
            (Mode == PrefillQSAPreCodebookMode::Q6Fast) ? 8u :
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
            s_qsa_ctx[0] = *inv.d_cached_tokens;
            s_qsa_ctx[1] = *inv.d_ring_head;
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
                kCompat ? inv.normalized_out : nullptr,
                norm_codes, norm_scales, norm_sums, inv.injection, inv.injection_out, cta_id, num_ctas,
                sh.norm_work.row, inj_parts,
                kCompat ? nullptr : reinterpret_cast<float *>(sptr(2)));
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
                const int dn_sk = retained_prefill::persistentHCDownImmaGemm<19>(
                    sh.imma, norm_codes, norm_scales, inv.hc_down.quantised, live_rows,
                    inv.raw_down_out, inv.read_logits_out, inv.hidden * 4, cta_id, num_ctas);
                if (retained_prefill::localTid() == 0) s_qsa_ctx[5] = dn_sk;
                __syncthreads();
            }
            grid_sync();
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
            retained_prefill::phasePrefillHCDownSiluTwoTerm(
                live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas,
                (!kCompat && s_qsa_ctx[5] > 1) ? inv.read_logits_out : nullptr, s_qsa_ctx[5]);
            grid_sync();
        }

        // Phase 3a + 3b: Fused HC Up + ResidualRead + FP16/SingleQ8
        constexpr int kQsaHmmaMinRows = 64;
        constexpr bool kNeedsMixSums = kCompat || (kProjCb == 5u || kProjCb == 7u);
        {
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));

            const bool use_hmma_3b = !kCompat && (live_rows >= kQsaHmmaMinRows);
            const bool need_q8 = !use_hmma_3b ||
                (inv.qsa_key.encoding == WeightEncoding::NativeQuantised && inv.qsa_key.quantised.codebook_id != kProjCb) ||
                (inv.qsa_query_out != nullptr && inv.qsa_query.encoding == WeightEncoding::NativeQuantised &&
                 inv.qsa_query.quantised.codebook_id != kProjCb);

            if constexpr (!kCompat)
            {
                retained_prefill::persistentFusedHCUpReadQ8(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.hidden,
                    inv.trunk_out, inv.norm_gain, reinterpret_cast<const float *>(sptr(2)),
                    inv.mixed_out,
                    use_hmma_3b ? reinterpret_cast<__half *>(sptr(0)) : nullptr,
                    need_q8 ? reinterpret_cast<int8_t *>(sptr(7)) : nullptr,
                    need_q8 ? reinterpret_cast<float *>(sptr(8)) : nullptr,
                    (need_q8 && kNeedsMixSums) ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                    cta_id, num_ctas);
                grid_sync();
            }
            else
            {
                retained_prefill::dispatchTwoTermImmaGemmAll19(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.read_logits_out, cta_id, num_ctas);
                grid_sync();
                retained_prefill::phasePrefillHCReadNormQ8(
                    sh.norm_256, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                    false, nullptr, 0.0f, false, nullptr,
                    need_q8 ? reinterpret_cast<int8_t *>(sptr(7)) : nullptr,
                    need_q8 ? reinterpret_cast<float *>(sptr(8)) : nullptr,
                    (need_q8 && kNeedsMixSums) ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                    nullptr, nullptr, cta_id, num_ctas,
                    use_hmma_3b ? reinterpret_cast<__half *>(sptr(0)) : nullptr);
                grid_sync();
            }
        }

        // Phase 4: Wq/Wk/Wv + qsa_key + optional qsa_query
        {
            const bool term_only = inv.terminal_row_only;
            const int last_r = live_rows - 1;
            const int q_rows = term_only ? 1 : live_rows;
            const int q_dim = inv.local_q_heads * 256;
            const std::size_t q_row_off = term_only ? static_cast<std::size_t>(last_r) : 0u;
            const std::size_t q_h_off = q_row_off * static_cast<std::size_t>(inv.hidden);
            const std::size_t q_blk_off = q_row_off * static_cast<std::size_t>(inv.hidden >> 5);
            float *q_dst = inv.Q + q_row_off * static_cast<std::size_t>(q_dim);
            float *gate_dst = inv.fa_gate + q_row_off * static_cast<std::size_t>(q_dim);

            if constexpr (kCompat)
            {
                const int kv_dim = inv.local_kv_heads * 256;
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma,
                    reinterpret_cast<int8_t *>(sptr(7)) + q_h_off,
                    reinterpret_cast<float *>(sptr(8)) + q_blk_off,
                    reinterpret_cast<int16_t *>(sptr(9)) + q_blk_off * 4u,
                    inv.wq.quantised, q_rows,
                    cta_id, num_ctas, retained_prefill::QSASplitQGateEpilogue{q_dst, gate_dst, q_dim});
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                    reinterpret_cast<int16_t *>(sptr(9)), inv.wk.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.K, kv_dim});
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                    reinterpret_cast<int16_t *>(sptr(9)), inv.wv.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.V, kv_dim});
            }
            else if (live_rows >= kQsaHmmaMinRows)
            {
                // Barrier-free CTA-rotated HMMA across Wq -> Wk -> Wv -> qsa_key -> qsa_query (0 Split-K partials, 0 grid_sync()s!):
                //   M=512: Wq(BM=128, 192t) + Wk(BM=64, 32t) + Wv(32t) + IdxK(40t) + IdxQ(40t) = 336 tiles (2.1 waves!)
                //   M=83:  Wq(BM=64,  96t)  + Wk(BM=64,  8t) + Wv( 8t) + IdxK(10t) + IdxQ(10t) = 132 tiles (0.825 wave!)
                //   Track 31B terminal_row_only: Wq & IdxQ compute only row (live_rows - 1), preserving 0-ULP bit-identity.
                __shared__ volatile int s_kv;
                __shared__ volatile int s_prev_t;
                const __half *q_hmma_a = reinterpret_cast<const __half *>(sptr(0)) + q_h_off;
                if (!term_only && live_rows >= 128)
                {
                    retained_prefill::persistentHmma128x128<kProjCb, retained_prefill::PrefillEpilogueKind::QSASplitQGate, false, 128>(
                        sh.hmma, q_hmma_a, inv.wq.quantised, live_rows, q_dst, gate_dst, q_dim, cta_id, num_ctas);
                    if (retained_prefill::localTid() == 0)
                        s_prev_t = ((live_rows + 127) / 128) * ((inv.wq.quantised.n + 127) / 128);
                }
                else
                {
                    retained_prefill::persistentHmma128x128<kProjCb, retained_prefill::PrefillEpilogueKind::QSASplitQGate, false, 64>(
                        sh.hmma, q_hmma_a, inv.wq.quantised, q_rows, q_dst, gate_dst, q_dim, cta_id, num_ctas);
                    if (retained_prefill::localTid() == 0)
                        s_prev_t = ((q_rows + 63) / 64) * ((inv.wq.quantised.n + 127) / 128);
                }
                if (retained_prefill::localTid() == 0) s_kv = 0;
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    const int kv = s_kv;
                    if (kv >= 4) break;
                    bool run_hmma = (kv < 2);
                    if (kv == 2)
                        run_hmma = (inv.qsa_key.encoding == WeightEncoding::NativeQuantised &&
                                    inv.qsa_key_out != nullptr && inv.qsa_key.quantised.codebook_id == kProjCb);
                    else if (kv == 3)
                        run_hmma = (inv.qsa_query.encoding == WeightEncoding::NativeQuantised &&
                                    inv.qsa_query_out != nullptr && inv.qsa_query.quantised.codebook_id == kProjCb &&
                                    (!inv.qsa_query_ranking_only ||
                                     (s_qsa_ctx[0] + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow));
                    if (run_hmma)
                    {
                        const bool kv_term = term_only && (kv == 3);
                        const int kv_rows = kv_term ? 1 : live_rows;
                        const DeviceNativeQuantisedMatrixDesc *w_mat =
                            (kv == 0) ? &inv.wk.quantised :
                            (kv == 1) ? &inv.wv.quantised :
                            (kv == 2) ? &inv.qsa_key.quantised : &inv.qsa_query.quantised;
                        float *out_mat =
                            (kv == 0) ? inv.K :
                            (kv == 1) ? inv.V :
                            (kv == 2) ? inv.qsa_key_out :
                                        (inv.qsa_query_out + (kv_term ? static_cast<std::size_t>(last_r) * 512u : 0u));
                        const __half *in_hmma = reinterpret_cast<const __half *>(sptr(0)) + (kv_term ? q_h_off : 0u);
                        const int out_ld = (kv < 2) ? (inv.local_kv_heads * 256) : w_mat->n;
                        const int rot_cta = (cta_id + num_ctas - (s_prev_t % num_ctas)) % num_ctas;
                        retained_prefill::persistentHmma128x128<kProjCb, retained_prefill::PrefillEpilogueKind::DirectStore, false, 64>(
                            sh.hmma, in_hmma, *w_mat, kv_rows, out_mat,
                            nullptr, out_ld, rot_cta, num_ctas);
                        if (retained_prefill::localTid() == 0)
                            s_prev_t = s_prev_t + ((kv_rows + 63) / 64) * ((w_mat->n + 127) / 128);
                    }
                    __syncthreads();
                    if (retained_prefill::localTid() == 0) s_kv = s_kv + 1;
                    __syncthreads();
                }
            }
            else
            {
                // Rotate CTA start phase across Wq -> Wk -> Wv (single DirectStore body for Wk+Wv -> 0B spills!)
                retained_prefill::persistentImmaGemmTileLoop<kProjCb>(
                    sh.imma,
                    reinterpret_cast<int8_t *>(sptr(7)) + q_h_off,
                    reinterpret_cast<float *>(sptr(8)) + q_blk_off,
                    kNeedsMixSums ? (reinterpret_cast<int16_t *>(sptr(9)) + q_blk_off * 4u) : nullptr,
                    inv.wq.quantised, q_rows,
                    cta_id, num_ctas, retained_prefill::QSASplitQGateEpilogue{q_dst, gate_dst, q_dim});
                __shared__ volatile int s_kv_imma;
                if (retained_prefill::localTid() == 0) s_kv_imma = 0;
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    const int kv = s_kv_imma;
                    if (kv >= 2) break;
                    const int prev_t =
                        ((q_rows + 63) / 64) * ((inv.wq.quantised.n + 127) / 128) +
                        kv * ((live_rows + 63) / 64) * ((inv.wk.quantised.n + 127) / 128);
                    retained_prefill::persistentImmaGemmTileLoop<kProjCb>(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        kNeedsMixSums ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                        (kv == 0) ? inv.wk.quantised : inv.wv.quantised, live_rows,
                        (cta_id + num_ctas - (prev_t % num_ctas)) % num_ctas, num_ctas,
                        retained_prefill::DirectStoreEpilogue{(kv == 0) ? inv.K : inv.V, inv.local_kv_heads * 256});
                    __syncthreads();
                    if (retained_prefill::localTid() == 0) s_kv_imma = s_kv_imma + 1;
                    __syncthreads();
                }
            }

            __shared__ volatile int s_which;
            if (retained_prefill::localTid() == 0) s_which = 0;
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
                    const bool idx_term = term_only && (which == 1);
                    const int idx_rows = idx_term ? 1 : live_rows;
                    const std::size_t idx_h_off = idx_term ? q_h_off : 0u;
                    const std::size_t idx_blk_off = idx_term ? q_blk_off : 0u;
                    const PrefillMatrixOperand &w_idx = (which == 0) ? inv.qsa_key : inv.qsa_query;
                    float *out_idx = (which == 0)
                        ? inv.qsa_key_out
                        : (inv.qsa_query_out + (idx_term ? static_cast<std::size_t>(last_r) * 512u : 0u));
                    const bool hmma_idx = !kCompat && (live_rows >= kQsaHmmaMinRows);
                    const bool already_hmma = hmma_idx &&
                        (w_idx.encoding == WeightEncoding::NativeQuantised) &&
                        (w_idx.quantised.codebook_id == kProjCb);
                    if (!already_hmma)
                    {
                        const int prev_t = hmma_idx
                            ? (((live_rows + 127) / 128) *
                               (((inv.wq.quantised.n + 127) / 128) + ((inv.wk.quantised.n + 127) / 128) +
                                ((inv.wv.quantised.n + 127) / 128) + which))
                            : 0;
                        const int idx_cta = hmma_idx ? ((cta_id + num_ctas - (prev_t % num_ctas)) % num_ctas) : cta_id;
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
                                retained_prefill::persistentImmaGemmTileLoop<19>(
                                    sh.imma,
                                    reinterpret_cast<int8_t *>(sptr(7)) + idx_h_off,
                                    reinterpret_cast<float *>(sptr(8)) + idx_blk_off,
                                    nullptr, w_idx.quantised, idx_rows,
                                    idx_cta, num_ctas, retained_prefill::DirectStoreEpilogue{out_idx, w_idx.n});
                            else if (w_idx.quantised.codebook_id == kProjCb)
                                retained_prefill::persistentImmaGemmTileLoop<kProjCb>(
                                    sh.imma,
                                    reinterpret_cast<int8_t *>(sptr(7)) + idx_h_off,
                                    reinterpret_cast<float *>(sptr(8)) + idx_blk_off,
                                    kNeedsMixSums ? (reinterpret_cast<int16_t *>(sptr(9)) + idx_blk_off * 4u) : nullptr,
                                    w_idx.quantised, idx_rows,
                                    idx_cta, num_ctas, retained_prefill::DirectStoreEpilogue{out_idx, w_idx.n});
                            else
                                __trap();
                        }
                        else if (!kCompat &&
                                 (w_idx.encoding == WeightEncoding::FP16 || w_idx.encoding == WeightEncoding::BF16) &&
                                 live_rows >= 16 && w_idx.n >= 32 && ((w_idx.k & 31) == 0) &&
                                 ((reinterpret_cast<std::uintptr_t>(inv.mixed_out) & 15u) == 0u) &&
                                 ((reinterpret_cast<std::uintptr_t>(w_idx.floating_weights) & 15u) == 0u))
                        {
                            retained_prefill::persistentF32x16TC(
                                reinterpret_cast<uint8_t *>(&sh.two_term),
                                inv.mixed_out + idx_h_off, static_cast<const uint16_t *>(w_idx.floating_weights),
                                out_idx, nullptr, 1, idx_rows, w_idx.n, w_idx.k, idx_cta, num_ctas,
                                w_idx.encoding == WeightEncoding::BF16);
                        }
                        else
                        {
                            retained_prefill::persistentFloatingProjection<false>(
                                inv.mixed_out + idx_h_off, w_idx, out_idx, idx_rows, idx_cta, num_ctas, &sh.imma);
                        }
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

        if (cta_id == 0 && tid == 0)
        {
            *inv.d_ring_head = (cursor + live_rows) % cap;
            const int next_cached = prefix + live_rows;
            *inv.d_cached_tokens = (next_cached > cap) ? cap : next_cached;
        }

        // Row-outer loop computes expf/__sincosf ONCE per row (13x fewer transcendentals than per-head!)
        const int last_row_p5 = live_rows - 1;
        for (int row = cta_id; row < live_rows; row += num_ctas)
        {
            const bool need_q_heads = !inv.terminal_row_only || (row == last_row_p5);
            if (need_q_heads || !inv.skip_k_rope)
            {
                const int pos_r = inv.position_ids_device ? inv.position_ids_device[row] : (inv.first_position + row);
                if (tid < half_rotary)
                {
                    const float exponent = (2.0f * static_cast<float>(tid)) / static_cast<float>(rotary_dim);
                    const float inv_freq = expf(inv.rope_neg_log_theta * exponent);
                    __sincosf(static_cast<float>(pos_r) * inv_freq, &sh.post.s_sin[tid], &sh.post.s_cos[tid]);
                }
                __syncthreads();
            }

            const int phys = (cursor + row) % cap;
            const int h_start = need_q_heads ? 0 : n_q;
            for (int h = h_start; h < heads_per_row; ++h)
            {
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
    }

    /**
     * @brief Resident cooperative sm_86 QSA Post-Attention Prefill megakernel (1 launch per QSA layer).
     *
     * Fuses in-place sigmoid output gating (`attn_in_out *= sigmoid(fa_gate)`) + SingleQ8 +
     * Tensor-Core Wo projection -> `wo_out`.
     */
    template <PrefillQSAPostCodebookMode Mode>
    __global__ __launch_bounds__(256, 2)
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
            retained_prefill::PrefillHmmaShared hmma;
        } __shared__ sh;
        auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const int warp = static_cast<int>((retained_prefill::localTid() >> 5));
        const unsigned lane = (static_cast<unsigned>(retained_prefill::localTid()) & 31u);

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
        auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *q8_sums   = reinterpret_cast<int16_t *>(sb + inv.scratch_off[2]);

        const bool term_only = inv.terminal_row_only;
        const int post_rows = term_only ? 1 : live_rows;
        const std::size_t row_off = term_only
            ? static_cast<std::size_t>(live_rows - 1) * static_cast<std::size_t>(inv.feature_dim)
            : 0u;
        float *attn_base = inv.attn_in_out + row_off;
        const float *gate_base = inv.fa_gate + row_off;

        const bool use_hmma_post = !kCompat && (live_rows >= 64) && ((inv.feature_dim & 31) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(attn_base) & 15u) == 0u);

        // Phase 1: Fused sigmoid fa_gate (+ SingleQ8 only when IMMA path is selected)
        if (use_hmma_post)
        {
            const int total_elems = post_rows * inv.feature_dim;
            const int stride = num_ctas * 256;
            for (int off = cta_id * 256 + retained_prefill::localTid(); off < total_elems; off += stride)
            {
                const float g = 1.0f / (1.0f + expf(-gate_base[off]));
                attn_base[off] = attn_base[off] * g;
            }
            grid_sync();
            if constexpr (!kCompat)
            {
                // BM=64 x BN=128 FP16-HMMA directly from FP32 attn_in_out:
                //   M=512, N=2560 -> 8 x 20 = 160 exact tiles (1.000 wave, sk=1, 0 partials scratch!)
                //   M=83,  N=2560 -> 2 x 20 = 40 tiles x sk=2 (into unused inv.scratch!) = 80 tiles!
                //   Under terminal_row_only, derive post_sk from live_rows (preserving exact split-K
                //   summation order for the terminal row) and write directly to inv.wo_out row 0.
                __shared__ volatile int s_post_sk;
                if (retained_prefill::localTid() == 0)
                {
                    const int tmn = ((live_rows + 63) / 64) * ((inv.wo.quantised.n + 127) / 128);
                    int sk = 1;
                    if (tmn < num_ctas && inv.scratch != nullptr)
                    {
                        const int max_sk = static_cast<int>(
                            inv.scratch_bytes / (sizeof(float) * static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(max(1, inv.hidden))));
                        const int want_sk = (num_ctas + tmn - 1) / max(1, tmn);
                        sk = min(min(want_sk, 4), min(max_sk, static_cast<int>(inv.wo.quantised.blocks_per_row) / 8));
                        if (sk < 1) sk = 1;
                    }
                    s_post_sk = sk;
                }
                __syncthreads();
                const int post_sk = s_post_sk;
                retained_prefill::persistentHmma128x128<kWoCb, retained_prefill::PrefillEpilogueKind::SplitKStore, true, 64>(
                    sh.hmma, attn_base, inv.wo.quantised, post_rows,
                    inv.wo_out, reinterpret_cast<float *>(inv.scratch), inv.hidden,
                    cta_id, num_ctas, post_sk);
                if (post_sk > 1)
                {
                    grid_sync();
                    retained_prefill::foldHCDownSplitK(
                        reinterpret_cast<float *>(inv.scratch), inv.wo_out, post_rows, inv.hidden,
                        post_sk, cta_id, num_ctas);
                }
            }
            return;
        }

        const int blocks_per_row = inv.feature_dim / 32;
        const int total_blocks = post_rows * blocks_per_row;
        const int total_warps = num_ctas * 8;
        for (int blk = cta_id * 8 + warp; blk < total_blocks; blk += total_warps)
        {
            const std::size_t off = static_cast<std::size_t>(blk) * 32u + lane;
            const float g = 1.0f / (1.0f + expf(-gate_base[off]));
            const float y = attn_base[off] * g;
            attn_base[off] = y;
            retained_prefill::quantizeWarp32BlockQ8(
                y,
                q8_codes + static_cast<std::size_t>(blk) * 32u,
                q8_scales + blk,
                q8_sums + static_cast<std::size_t>(blk) * 4u,
                lane);
        }
        grid_sync();

        // Phase 2: Wo [H, feature_dim] IMMA Tensor Core -> wo_out
        if constexpr (kCompat)
        {
            retained_prefill::dispatchImmaGemmAll19(
                sh.imma, q8_codes, q8_scales, q8_sums, inv.wo.quantised, post_rows,
                cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.wo_out, inv.hidden});
        }
        else
        {
            retained_prefill::persistentImmaGemmTileLoop<kWoCb>(
                sh.imma, q8_codes, q8_scales, q8_sums, inv.wo.quantised, post_rows,
                cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.wo_out, inv.hidden});
        }
    }
} // namespace llaminar2::cuda::retained_prefill_qsa

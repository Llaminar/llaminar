/**
 * @file CUDAGroupedVerifierGDN.cuh
 * @brief Persistent cooperative per-layer CUDA M = 1..16 MTP Grouped Verifier GDN megakernel.
 *
 * Collapses the entire participant-local GDN verifier layer (HC Prefix + QKV/Z/Alpha/Beta +
 * exact sequential ShortConv1d + SiLU + Q/K L2Norm + exact row-split GDN Recurrence with
 * optional per-row rollback snapshots + GatedRMSNorm + Q8 + ssm_out) into ONE resident
 * cooperative CUDA launch while sharing every weight matrix across all live speculative rows
 * (`1 <= live_rows <= 16`) and guaranteeing strict 0-ULP serial-row byte equivalence!
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierMma.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "tensors/TensorKernels.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_gdn
{
    namespace detail
    {
        /** @brief Phase-overlaid shared memory (<= 24 KiB -> fits 2 CTAs/SM in 48 KB SMEM on sm_86). */
        union VerifierGDNShared
        {
            float norm_256[256];
            grouped_verifier::VerifierProjectShared proj; // <= 24,576 B
            struct
            {
                alignas(16) float q_local[4][128];  //  2,048 B (4-row batch precompute -> 4x fewer barriers!)
                alignas(16) float k_local[4][128];  //  2,048 B
                alignas(16) float v_local[4][32];   //    512 B (preloaded V -> kills global load stall in chain!)
                alignas(16) float out_buf[4][32];   //    512 B (coalesced 32-lane attn_output flush!)
                alignas(16) float del_buf[4][32];   //    512 B (coalesced 32-lane compact delta flush!)
                float warp_sums[8];
                float decay[4];
                float beta_h[4];
            } rec;                                  //  5,696 B (ZERO wbuf SMEM — st[16] register-direct!)
            alignas(16) float s_stage[128][33];     // 16,896 B (coalesced KeyMajor <-> register transpose)
        };
        static_assert(sizeof(VerifierGDNShared) <= 24576u,
            "VerifierGDNShared must fit 2 CTAs/SM in 48 KB SMEM on sm_86");
    } // namespace detail

    /**
     * @brief Persistent cooperative M = 1..16 MTP Grouped Verifier GDN megakernel (1 launch/layer).
     *
     * Strictly 0-ULP bit-equivalent to serial M=1 `CUDARetainedGDN` across every row m in [0, live_rows).
     */
    template <VerifierGDNCodebookMode Mode>
    __global__ __launch_bounds__(256, Mode == VerifierGDNCodebookMode::GeneralCompat ? 1 : 2)
    void cudaGroupedVerifierGDNKernel(const __grid_constant__ GroupedVerifierGDNInvocation inv)
    {
        constexpr bool kCompat = (Mode == VerifierGDNCodebookMode::GeneralCompat);
        constexpr uint8_t kQkvCb =
            (Mode == VerifierGDNCodebookMode::Q8Only) ? 19u :
            (Mode == VerifierGDNCodebookMode::Q6_Q8 || Mode == VerifierGDNCodebookMode::Q6_Q6) ? 8u : 7u;
        constexpr uint8_t kZCb =
            (Mode == VerifierGDNCodebookMode::Q5_Q6_Q8 || Mode == VerifierGDNCodebookMode::Q5_Q6_Q5 ||
             Mode == VerifierGDNCodebookMode::Q5_Q6_Q6) ? 8u : kQkvCb;
        constexpr uint8_t kOutCb =
            (Mode == VerifierGDNCodebookMode::Q6_Q6 || Mode == VerifierGDNCodebookMode::Q5_Q6_Q6) ? 8u :
            (Mode == VerifierGDNCodebookMode::Q5_Q5 || Mode == VerifierGDNCodebookMode::Q5_Q6_Q5) ? 7u : 19u;

        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::VerifierGDNShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;

        auto *sb = static_cast<unsigned char *>(inv.scratch);

        // ---------------------------------------------------------------------
        // Phase 1: Roofline Multi-row exact HC Prefix (Write+L2Prefetch -> Overlapped Inj+Down -> Up -> Read)
        // ---------------------------------------------------------------------
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            grouped_verifier::verifierHCWriteNormQ8(
                sh.proj, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.norm_gain, inv.normalized_out,
                norm_codes, norm_scales, &inv.hc_down.weights, cta_id, num_ctas);
            grid.sync();

            const bool has_float_inj = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                 inv.hc_injection.encoding == WeightEncoding::FP16 ||
                 inv.hc_injection.encoding == WeightEncoding::BF16);
            const bool has_quant_inj = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const unsigned inj_tasks = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);

            const unsigned hd_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = static_cast<unsigned>(inv.qkv.weights.n) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_min_ctas = (((static_cast<unsigned>(inv.low_rank) >> 4) * hd_kb) + 7u) >> 3;
            const unsigned avail_inj_ctas = (static_cast<unsigned>(num_ctas) > hd_min_ctas)
                ? (static_cast<unsigned>(num_ctas) - hd_min_ctas) : 0u;
            const unsigned inj_groups = has_float_inj
                ? min(static_cast<unsigned>(live_rows), min(8u, max(1u, avail_inj_ctas >> 2)))
                : 1u;
            const unsigned aw_inj_tasks = has_float_inj ? (4u * inj_groups) : (has_quant_inj ? 1u : 0u);
            const bool use_allwarp_hd = (inv.hc_down.weights.codebook_id == 19u) &&
                (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                (hd_kb <= hd_slots0 + hd_slots1) && (num_ctas > static_cast<int>(aw_inj_tasks));

            if constexpr (!kCompat)
            {
                const int hd_ctas = num_ctas - static_cast<int>(aw_inj_tasks);
                if (cta_id < hd_ctas)
                {
                    grouped_verifier::verifierHCDownQ8AllWarps(
                        inv.hc_down, live_rows, norm_codes, norm_scales,
                        hd_slots0, inv.read_logits_out, inv.qkv.output, hd_slots1,
                        cta_id, hd_ctas);
                }
                else if (has_float_inj)
                {
                    const unsigned task = static_cast<unsigned>(cta_id - hd_ctas);
                    const unsigned col = task & 3u;
                    const unsigned grp = task >> 2;
                    const int r_begin = static_cast<int>((grp * static_cast<unsigned>(live_rows)) / inj_groups);
                    const int r_end   = static_cast<int>(((grp + 1u) * static_cast<unsigned>(live_rows)) / inj_groups);
                    grouped_verifier::verifierFloatingRowProjectionSlice(
                        inv.normalized_out, inv.hc_injection.floating_weights,
                        static_cast<std::uint8_t>(inv.hc_injection.encoding),
                        inv.injection_out, r_begin, r_end, 4, inv.hidden * 4, sh.proj,
                        static_cast<int>(col));
                }
                else if (has_quant_inj)
                {
                    if (inv.hc_injection_quant.weights.n <= 4)
                        grouped_verifier::verifierHCQuantInjQ8Fast(
                            inv.hc_injection_quant, live_rows, norm_codes, norm_scales, sh.proj);
                    else
                        grouped_verifier::verifierTile16BestRaw<19>(
                            inv.hc_injection_quant.weights,
                            static_cast<unsigned>(inv.hc_injection_quant.k_partitions),
                            static_cast<unsigned>(inv.hc_injection_quant.blocks_per_partition),
                            0u, live_rows, norm_codes, norm_scales, sh.proj, inv.hc_injection_quant.output);
                }
            }
            else if (use_allwarp_hd)
            {
                const int hd_ctas = num_ctas - static_cast<int>(aw_inj_tasks);
                if (cta_id < hd_ctas)
                {
                    grouped_verifier::verifierHCDownQ8AllWarps(
                        inv.hc_down, live_rows, norm_codes, norm_scales,
                        hd_slots0, inv.read_logits_out, inv.qkv.output, hd_slots1,
                        cta_id, hd_ctas);
                }
                else
                {
                    const unsigned task = static_cast<unsigned>(cta_id - hd_ctas);
                    if (has_float_inj)
                    {
                        const unsigned col = task & 3u;
                        const unsigned grp = task >> 2;
                        const int r_begin = static_cast<int>((grp * static_cast<unsigned>(live_rows)) / inj_groups);
                        const int r_end   = static_cast<int>(((grp + 1u) * static_cast<unsigned>(live_rows)) / inj_groups);
                        grouped_verifier::verifierFloatingRowProjectionSlice(
                            inv.normalized_out, inv.hc_injection.floating_weights,
                            static_cast<std::uint8_t>(inv.hc_injection.encoding),
                            inv.injection_out, r_begin, r_end, 4, inv.hidden * 4, sh.proj,
                            static_cast<int>(col));
                    }
                    else
                        grouped_verifier::verifierProjectTile32Dynamic(
                            inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                }
            }
            else if (inv.hc_down.weights.codebook_id == 19u)
            {
                const unsigned down_tiles4 = (static_cast<unsigned>(inv.low_rank) + 3u) >> 2;
                for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tiles4; task += static_cast<unsigned>(num_ctas))
                {
                    if (task < inj_tasks)
                    {
                        if (has_float_inj)
                            grouped_verifier::verifierFloatingRowProjection(
                                inv.normalized_out, inv.hc_injection.floating_weights,
                                static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                inv.injection_out, live_rows, 4, inv.hidden * 4, sh.proj,
                                static_cast<int>(task), 4);
                        else
                            grouped_verifier::verifierProjectTile32Dynamic(
                                inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                    else
                    {
                        const unsigned tile4 = task - inj_tasks;
                        grouped_verifier::verifierHCDownQ8SubWarp4Col(
                            inv.hc_down, tile4 << 2, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                }
            }
            else
            {
                const unsigned down_tiles = (static_cast<unsigned>(inv.low_rank) + 31u) >> 5;
                for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tiles; task += static_cast<unsigned>(num_ctas))
                {
                    if (task < inj_tasks)
                    {
                        if (has_float_inj)
                            grouped_verifier::verifierFloatingRowProjection(
                                inv.normalized_out, inv.hc_injection.floating_weights,
                                static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                inv.injection_out, live_rows, 4, inv.hidden * 4, sh.proj,
                                static_cast<int>(task), 4);
                        else
                            grouped_verifier::verifierProjectTile32Dynamic(
                                inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                    else
                    {
                        const unsigned tile = task - inj_tasks;
                        grouped_verifier::verifierProjectTile32Dynamic(
                            inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                }
            }
            grid.sync();

            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
            if constexpr (!kCompat)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.qkv.output,
                    inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.qkv.output,
                    inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            grid.sync();

            if constexpr (!kCompat)
            {
                grouped_verifier::verifierTwoTermUpQ8Fast(
                    inv.hc_up_weights, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.read_logits_out, sh.proj, cta_id, num_ctas);
            }
            else if (inv.hc_up_weights.codebook_id == 19u)
            {
                grouped_verifier::verifierTwoTermUpQ8Fast(
                    inv.hc_up_weights, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.read_logits_out, sh.proj, cta_id, num_ctas);
            }
            else
            {
                const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTwoTermUpTile256Dynamic(
                        inv.hc_up_weights, tile << 8, live_rows,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.read_logits_out);
            }
            grid.sync();
        }

        {
            auto *q8_codes   = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *q8_scales  = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
            auto *mixed_fp16 = reinterpret_cast<__half *>(sb + inv.scratch_off[8]);

            grouped_verifier::verifierHCReadNormQ8(
                sh.proj, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                false, nullptr, 0.0f, false, nullptr,
                q8_codes, q8_scales, nullptr, nullptr, cta_id, num_ctas,
                (inv.alpha_weights != nullptr || inv.beta_weights != nullptr) ? mixed_fp16 : nullptr);
            grid.sync();

            // Phase 2: Roofline 16-col adaptive QKV+Z + Wave-4-overlapped 1-pass M=1..16 Alpha/Beta!
            unsigned qz_rem = 0u;
            {
                unsigned cta2, gd2;
                asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta2));
                asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(gd2));
                const unsigned qkv_tiles = (static_cast<unsigned>(inv.qkv.weights.n) + 15u) >> 4;
                const unsigned z_tiles = (static_cast<unsigned>(inv.z.weights.n) + 15u) >> 4;
                const unsigned qz_tiles = qkv_tiles + z_tiles;
                qz_rem = qz_tiles % gd2;
                if constexpr (kCompat)
                {
                    for (unsigned tile = cta2; tile < qz_tiles; tile += gd2)
                    {
                        const bool is_qkv = (tile < qkv_tiles);
                        const VerifierProjection *proj_p = is_qkv ? &inv.qkv : &inv.z;
                        const unsigned col_base = (is_qkv ? tile : (tile - qkv_tiles)) << 4;
                        grouped_verifier::verifierTile16Dp4aRow8Dynamic(
                            *proj_p, col_base, live_rows, q8_codes, q8_scales, sh.proj);
                    }
                }
                else
                {
                    for (unsigned tile = cta2; tile < qz_tiles; tile += gd2)
                    {
                        if (tile < qkv_tiles)
                            grouped_verifier::verifierDenseTile16Best<kQkvCb>(
                                inv.qkv, tile << 4, live_rows, q8_codes, q8_scales, sh.proj);
                        else
                            grouped_verifier::verifierDenseTile16Best<kZCb>(
                                inv.z, (tile - qkv_tiles) << 4, live_rows, q8_codes, q8_scales, sh.proj);
                    }
                }
            }
            // Shift Alpha/Beta onto idle Wave-4 CTAs [qz_rem .. num_ctas-1] so Alpha + Beta overlap 100% with Wave 4 of QKV+Z!
            const unsigned ab_cta0 = (static_cast<unsigned>(cta_id) + static_cast<unsigned>(num_ctas) - qz_rem) % static_cast<unsigned>(num_ctas);
            if (inv.alpha_weights != nullptr || inv.beta_weights != nullptr)
            {
                const unsigned alpha_cols = (inv.alpha_output != nullptr && inv.alpha_weights != nullptr) ? static_cast<unsigned>(inv.n_v_heads) : 0u;
                const unsigned beta_cols = (inv.beta_output != nullptr && inv.beta_weights != nullptr) ? static_cast<unsigned>(inv.n_v_heads) : 0u;
                const unsigned alpha_tasks = (alpha_cols + 3u) >> 2;
                const unsigned total_ab = alpha_tasks + ((beta_cols + 3u) >> 2);
                for (unsigned tile = ab_cta0; tile < total_ab; tile += static_cast<unsigned>(num_ctas))
                {
                    const bool is_a = (tile < alpha_tasks);
                    const unsigned c0 = (is_a ? tile : (tile - alpha_tasks)) * 4u;
                    const unsigned c1 = min(is_a ? alpha_cols : beta_cols, c0 + 4u);
                    const uint16_t *w_ab = is_a ? inv.alpha_weights : inv.beta_weights;
                    float *out_ab = is_a ? inv.alpha_output : inv.beta_output;
                    for (unsigned col = c0; col < c1; ++col)
                        grouped_verifier::verifierHalfRowProjection(
                            mixed_fp16, w_ab, out_ab, live_rows,
                            inv.n_v_heads, inv.hidden, sh.proj, static_cast<int>(col), inv.n_v_heads);
                }
            }
            // Roofline 1-warp/col Alpha+Beta (non-overlapping idle CTAs during Wave 4 of QKV+Z, 0-ULP, 0B spills!)
            {
                const bool run_a = (inv.alpha_output != nullptr && inv.alpha_weights == nullptr && inv.alpha_alt.encoding != WeightEncoding::Absent);
                const bool run_b = (inv.beta_output != nullptr && inv.beta_weights == nullptr && inv.beta_alt.encoding != WeightEncoding::Absent);
                const unsigned a_shift = run_a ? (static_cast<unsigned>(inv.n_v_heads) % static_cast<unsigned>(num_ctas)) : 0u;
#pragma unroll 1
                for (int fp = 0; fp < 2; ++fp)
                {
                    if ((fp == 0) ? !run_a : !run_b) continue;
                    const auto &f_desc = (fp == 0) ? inv.alpha_alt : inv.beta_alt;
                    float *f_out = (fp == 0) ? inv.alpha_output : inv.beta_output;
                    const int eff_cta = static_cast<int>((fp == 0)
                        ? ab_cta0
                        : ((ab_cta0 + static_cast<unsigned>(num_ctas) - a_shift) % static_cast<unsigned>(num_ctas)));
                    grouped_verifier::verifierFloatRouterProjectionWarp<8>(
                        inv.mixed_out, f_desc.floating_weights, static_cast<std::uint8_t>(f_desc.encoding),
                        f_out, live_rows, inv.n_v_heads, inv.hidden, eff_cta, num_ctas);
                }
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3a: Exact ShortConv1d + SiLU (unified linear chain & parent-indexed prefix tree, 0-ULP!)
        // ---------------------------------------------------------------------
        const int n_qkv = inv.qkv.weights.n;
        for (int ch = cta_id * 256 + static_cast<int>(tid); ch < n_qkv; ch += num_ctas * 256)
        {
            const float *cw = inv.conv_weight + static_cast<std::size_t>(ch) * 4u;
            const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
            const bool has_bias = (inv.conv_bias != nullptr);
            const float bias = has_bias ? inv.conv_bias[ch] : 0.0f;
            float *cs = inv.conv_state + static_cast<std::size_t>(ch) * 3u;
            float s0 = cs[0], s1 = cs[1], s2 = cs[2];

            if (inv.tree_meta == nullptr)
            {
                for (int r = 0; r < live_rows; ++r)
                {
                    const std::size_t idx = static_cast<std::size_t>(r) * n_qkv + ch;
                    const float x = inv.qkv.output[idx];
                    float y = 0.0f;
                    y += s0 * w0;
                    y += s1 * w1;
                    y += s2 * w2;
                    y += x * w3;
                    if (has_bias)
                        y += bias;
                    inv.gdn_recurrence_in[idx] = y / (1.0f + expf(-y));
                    s0 = s1; s1 = s2; s2 = x;
                    if (inv.conv_state_snapshots != nullptr)
                    {
                        float *snap = inv.conv_state_snapshots + (static_cast<std::size_t>(r) * n_qkv + ch) * 3u;
                        snap[0] = s0; snap[1] = s1; snap[2] = s2;
                    }
                }
                if (inv.conv_state_snapshots == nullptr)
                {
                    cs[0] = s0; cs[1] = s1; cs[2] = s2;
                }
            }
            else
            {
                for (int r = 0; r < live_rows; ++r)
                {
                    const int p1 = static_cast<int>(inv.tree_meta->parent_row[r]);
                    const int p2 = (p1 >= 0) ? static_cast<int>(inv.tree_meta->parent_row[p1]) : -1;
                    const int p3 = (p2 >= 0) ? static_cast<int>(inv.tree_meta->parent_row[p2]) : -1;
                    const float h2 = (p1 >= 0) ? inv.qkv.output[static_cast<std::size_t>(p1) * n_qkv + ch] : s2;
                    const float h1 = (p1 < 0) ? s1
                        : ((p2 >= 0) ? inv.qkv.output[static_cast<std::size_t>(p2) * n_qkv + ch] : s2);
                    const float h0 = (p1 < 0) ? s0
                        : ((p2 < 0) ? s1
                            : ((p3 >= 0) ? inv.qkv.output[static_cast<std::size_t>(p3) * n_qkv + ch] : s2));
                    const std::size_t idx = static_cast<std::size_t>(r) * n_qkv + ch;
                    const float x = inv.qkv.output[idx];
                    float y = 0.0f;
                    y += h0 * w0;
                    y += h1 * w1;
                    y += h2 * w2;
                    y += x * w3;
                    if (has_bias)
                        y += bias;
                    inv.gdn_recurrence_in[idx] = y / (1.0f + expf(-y));
                    if (inv.conv_state_snapshots != nullptr)
                    {
                        float *snap = inv.conv_state_snapshots + (static_cast<std::size_t>(r) * n_qkv + ch) * 3u;
                        snap[0] = h1; snap[1] = h2; snap[2] = x;
                    }
                }
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 3b: Zero-SMEM Register-Direct `float st[16]` Single-Wave 96-CTA GDN Recurrence
        //           - ZERO wbuf SMEM transposes & ZERO __syncwarp() per row!
        //           - Parent-indexed prefix-tree state tracking + byte-preserving 0-ULP leaf-store elimination!
        // ---------------------------------------------------------------------
        {
            constexpr float kQueryScale = 0x1.6a09e6p-4f;
            constexpr unsigned kChunksPerHead = 4u; // 32 V rows/CTA (4 V rows/warp -> 96 <= 148 = 1 WAVE!)
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_z = n_v * 128;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const unsigned total_chunks = static_cast<unsigned>(n_v) * kChunksPerHead;
            const uint16_t leaf_mask = (inv.tree_meta != nullptr)
                ? inv.tree_meta->is_leaf_mask
                : static_cast<uint16_t>(1u << (live_rows - 1));

            unsigned cta3, gd3;
            asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta3));
            asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(gd3));
            for (unsigned chunk = cta3; chunk < total_chunks; chunk += gd3)
            {
                const int h = static_cast<int>(chunk / kChunksPerHead);
                const int c = static_cast<int>(chunk % kChunksPerHead);
                int source_head = (h + inv.global_v_offset) % n_k;
                if (source_head < 0) source_head += n_k;

                const int vi0 = c * 32 + static_cast<int>(warp) * 4;
                const int v_local = static_cast<int>(lane >> 3); // 0..3
                const int my_vi = vi0 + v_local;
                const unsigned d_sp = lane & 7u;                // 0..7
                const int d_rbase = static_cast<int>(d_sp) * 16;
                const int fold_src_base = static_cast<int>(lane & ~7u);

                float *S_head = inv.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
                float st[16];
                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                {
                    __syncthreads();
                    for (unsigned idx = tid; idx < 128u * 32u; idx += 256u)
                    {
                        const unsigned k_idx = idx >> 5;
                        const unsigned v_sub = idx & 31u;
                        sh.s_stage[k_idx][v_sub] = S_head[static_cast<std::size_t>(k_idx) * 128u + c * 32 + v_sub];
                    }
                    __syncthreads();
                    const unsigned v_col = warp * 4u + static_cast<unsigned>(v_local);
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        st[j] = sh.s_stage[d_rbase + j][v_col];
                    __syncthreads();
                }
                else
                {
                    const auto *sp = reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll
                    for (int jg = 0; jg < 4; ++jg)
                    {
                        const float4 v4 = sp[jg];
                        st[jg * 4 + 0] = v4.x; st[jg * 4 + 1] = v4.y;
                        st[jg * 4 + 2] = v4.z; st[jg * 4 + 3] = v4.w;
                    }
                }

                int cur_state_row = -1;
#pragma unroll 1
                for (int r_base = 0; r_base < live_rows; r_base += 4)
                {
                    const int r_cnt = min(4, live_rows - r_base);
                    if (warp < 4u)
                    {
                        const int rb = static_cast<int>(warp);
                        if (rb < r_cnt)
                        {
                            const int r = r_base + rb;
                            const float *rec_row = inv.gdn_recurrence_in + static_cast<std::size_t>(r) * n_qkv;
                            const float *q_src = rec_row + static_cast<std::size_t>(source_head) * 128u;
                            const float q0 = q_src[lane], q1 = q_src[lane + 32u], q2 = q_src[lane + 64u], q3 = q_src[lane + 96u];
                            float scale = kQueryScale;
                            if (inv.use_qk_l2norm)
                            {
                                float q_sum = 0.0f;
                                q_sum = __fmaf_rn(q0, q0, q_sum);
                                q_sum = __fmaf_rn(q1, q1, q_sum);
                                q_sum = __fmaf_rn(q2, q2, q_sum);
                                q_sum = __fmaf_rn(q3, q3, q_sum);
#pragma unroll
                                for (int off = 16; off > 0; off >>= 1)
                                    q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
                                scale = kQueryScale / sqrtf(q_sum + 1e-6f);
                            }
                            sh.rec.q_local[rb][lane]       = q0 * scale;
                            sh.rec.q_local[rb][lane + 32u] = q1 * scale;
                            sh.rec.q_local[rb][lane + 64u] = q2 * scale;
                            sh.rec.q_local[rb][lane + 96u] = q3 * scale;
                            if (lane == 0u)
                            {
                                const float x = inv.alpha_output[static_cast<std::size_t>(r) * n_v + h] + inv.dt_bias[h];
                                const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                                sh.rec.decay[rb] = expf(inv.A_log[h] * sp);
                                sh.rec.beta_h[rb] = 1.0f / (1.0f + expf(-inv.beta_output[static_cast<std::size_t>(r) * n_v + h]));
                            }
                        }
                    }
                    else
                    {
                        const int rb = static_cast<int>(warp - 4u);
                        if (rb < r_cnt)
                        {
                            const int r = r_base + rb;
                            const float *rec_row = inv.gdn_recurrence_in + static_cast<std::size_t>(r) * n_qkv;
                            const float *k_src = rec_row + key_span + static_cast<std::size_t>(source_head) * 128u;
                            const float k0 = k_src[lane], k1 = k_src[lane + 32u], k2 = k_src[lane + 64u], k3 = k_src[lane + 96u];
                            float scale = 1.0f;
                            if (inv.use_qk_l2norm)
                            {
                                float k_sum = 0.0f;
                                k_sum = __fmaf_rn(k0, k0, k_sum);
                                k_sum = __fmaf_rn(k1, k1, k_sum);
                                k_sum = __fmaf_rn(k2, k2, k_sum);
                                k_sum = __fmaf_rn(k3, k3, k_sum);
#pragma unroll
                                for (int off = 16; off > 0; off >>= 1)
                                    k_sum += __shfl_xor_sync(0xffffffffu, k_sum, off);
                                scale = 1.0f / sqrtf(k_sum + 1e-6f);
                            }
                            sh.rec.k_local[rb][lane]       = k0 * scale;
                            sh.rec.k_local[rb][lane + 32u] = k1 * scale;
                            sh.rec.k_local[rb][lane + 64u] = k2 * scale;
                            sh.rec.k_local[rb][lane + 96u] = k3 * scale;
                            // Coalesced 32-lane V preload: removes 400-cycle global stall from serial recurrence chain!
                            sh.rec.v_local[rb][lane] = __ldg(
                                rec_row + 2u * key_span + static_cast<std::size_t>(h) * 128u + c * 32 + lane);
                        }
                    }
                    __syncthreads();

                    const unsigned v_col = warp * 4u + static_cast<unsigned>(v_local);
                    if (inv.tree_meta == nullptr)
                    {
#pragma unroll 1
                        for (int rb = 0; rb < r_cnt; ++rb)
                        {
                            const int r = r_base + rb;
                            const float decay = sh.rec.decay[rb];
                            const float beta_h = sh.rec.beta_h[rb];
                            const auto *k4p = reinterpret_cast<const float4 *>(sh.rec.k_local[rb] + d_rbase);
                            const auto *q4p = reinterpret_cast<const float4 *>(sh.rec.q_local[rb] + d_rbase);

                            float pkv = 0.0f;
#pragma unroll
                            for (int jg = 0; jg < 4; ++jg)
                            {
                                const float4 kv4 = k4p[jg];
                                st[jg * 4 + 0] = __fmul_rn(st[jg * 4 + 0], decay); pkv += st[jg * 4 + 0] * kv4.x;
                                st[jg * 4 + 1] = __fmul_rn(st[jg * 4 + 1], decay); pkv += st[jg * 4 + 1] * kv4.y;
                                st[jg * 4 + 2] = __fmul_rn(st[jg * 4 + 2], decay); pkv += st[jg * 4 + 2] * kv4.z;
                                st[jg * 4 + 3] = __fmul_rn(st[jg * 4 + 3], decay); pkv += st[jg * 4 + 3] * kv4.w;
                            }

                            float kv = 0.0f;
#pragma unroll
                            for (int s = 0; s < 8; ++s)
                            {
                                const float ps = __shfl_sync(0xffffffffu, pkv, fold_src_base + s);
                                if (d_sp == 0u) kv += ps;
                            }
                            float my_delta = 0.0f;
                            if (d_sp == 0u)
                            {
                                my_delta = (sh.rec.v_local[rb][v_col] - kv) * beta_h;
                                sh.rec.del_buf[rb][v_col] = my_delta;
                            }
                            const float delta = __shfl_sync(0xffffffffu, my_delta, fold_src_base);

                            float pout = 0.0f;
#pragma unroll
                            for (int jg = 0; jg < 4; ++jg)
                            {
                                const float4 kv4 = k4p[jg];
                                const float4 qv4 = q4p[jg];
                                st[jg * 4 + 0] += kv4.x * delta; pout += st[jg * 4 + 0] * qv4.x;
                                st[jg * 4 + 1] += kv4.y * delta; pout += st[jg * 4 + 1] * qv4.y;
                                st[jg * 4 + 2] += kv4.z * delta; pout += st[jg * 4 + 2] * qv4.z;
                                st[jg * 4 + 3] += kv4.w * delta; pout += st[jg * 4 + 3] * qv4.w;
                            }

                            if (inv.recurrence_state_snapshots != nullptr && ((leaf_mask >> r) & 1u) == 0u)
                            {
                                float *S_snap = inv.recurrence_state_snapshots +
                                    (static_cast<std::size_t>(r) * n_v + h) * 128u * 128u;
                                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                                {
#pragma unroll
                                    for (int j = 0; j < 16; ++j)
                                        S_snap[static_cast<std::size_t>(d_rbase + j) * 128u + my_vi] = st[j];
                                }
                                else
                                {
                                    auto *sp = reinterpret_cast<float4 *>(S_snap + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll
                                    for (int jg = 0; jg < 4; ++jg)
                                        sp[jg] = make_float4(st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]);
                                }
                            }

                            float out_vi = 0.0f;
#pragma unroll
                            for (int s = 0; s < 8; ++s)
                            {
                                const float ps = __shfl_sync(0xffffffffu, pout, fold_src_base + s);
                                if (d_sp == 0u) out_vi += ps;
                            }
                            if (d_sp == 0u)
                                sh.rec.out_buf[rb][v_col] = out_vi;
                        }
                        __syncthreads();
                        // Coalesced 32-lane flushes for all r_cnt rows (0 strided stores in inner chain!)
                        if (warp < 4u)
                        {
                            const int rb = static_cast<int>(warp);
                            if (rb < r_cnt)
                            {
                                const int r = r_base + rb;
                                inv.attn_output[static_cast<std::size_t>(r) * n_z + h * 128 + c * 32 + lane] = sh.rec.out_buf[rb][lane];
                                if (inv.recurrence_compact_deltas != nullptr)
                                {
                                    float *d_row = inv.recurrence_compact_deltas +
                                        (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                    d_row[128 + c * 32 + lane] = sh.rec.del_buf[rb][lane];
                                }
                            }
                        }
                        else if (c == 0 && inv.recurrence_compact_deltas != nullptr)
                        {
                            const int rb = static_cast<int>(warp - 4u);
                            if (rb < r_cnt)
                            {
                                const int r = r_base + rb;
                                float *d_row = inv.recurrence_compact_deltas +
                                    (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                d_row[lane]       = sh.rec.k_local[rb][lane];
                                d_row[lane + 32u] = sh.rec.k_local[rb][lane + 32u];
                                d_row[lane + 64u] = sh.rec.k_local[rb][lane + 64u];
                                d_row[lane + 96u] = sh.rec.k_local[rb][lane + 96u];
                                if (lane == 0u) d_row[256] = sh.rec.decay[rb];
                            }
                        }
                        __syncthreads();
                    }
                    else
                    {
#pragma unroll 1
                        for (int rb = 0; rb < r_cnt; ++rb)
                        {
                            const int r = r_base + rb;
                            const int parent = static_cast<int>(inv.tree_meta->parent_row[r]);
                            if (parent != cur_state_row)
                            {
                                const bool reload_from_snap = (parent >= 0 && inv.recurrence_state_snapshots != nullptr);
                                const float *S_src = reload_from_snap
                                    ? (inv.recurrence_state_snapshots + (static_cast<std::size_t>(parent) * n_v + h) * 128u * 128u)
                                    : S_head;
                                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                                {
#pragma unroll
                                    for (int j = 0; j < 16; ++j)
                                        st[j] = S_src[static_cast<std::size_t>(d_rbase + j) * 128u + my_vi];
                                }
                                else
                                {
                                    const auto *sp = reinterpret_cast<const float4 *>(S_src + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll
                                    for (int jg = 0; jg < 4; ++jg)
                                    {
                                        const float4 v4 = sp[jg];
                                        st[jg * 4 + 0] = v4.x; st[jg * 4 + 1] = v4.y;
                                        st[jg * 4 + 2] = v4.z; st[jg * 4 + 3] = v4.w;
                                    }
                                }
                                if (parent >= 0 && !reload_from_snap && inv.recurrence_compact_deltas != nullptr)
                                {
                                    uint64_t packed_path = 0u;
                                    int plen = 0;
                                    for (int cur = parent; cur >= 0 && plen < kMaxVerifierRows; ++plen)
                                    {
                                        packed_path = (packed_path << 4) | (static_cast<uint64_t>(cur) & 0xFu);
                                        cur = static_cast<int>(inv.tree_meta->parent_row[cur]);
                                    }
#pragma unroll 1
                                    for (int step = 0; step < plen; ++step)
                                    {
                                        const int ar = static_cast<int>(packed_path & 0xFu);
                                        packed_path >>= 4;
                                        const float *ad = inv.recurrence_compact_deltas +
                                            (static_cast<std::size_t>(ar) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                        const float a_dec = ad[256];
                                        const float a_del = ad[128 + my_vi];
#pragma unroll
                                        for (int j = 0; j < 16; ++j)
                                            st[j] = fmaf(ad[d_rbase + j], a_del, __fmul_rn(st[j], a_dec));
                                    }
                                }
                            }

                            const float decay = sh.rec.decay[rb];
                            const float beta_h = sh.rec.beta_h[rb];
                            const float *q_cur = sh.rec.q_local[rb];
                            const float *k_cur = sh.rec.k_local[rb];

                            float pkv = 0.0f;
#pragma unroll
                            for (int j = 0; j < 16; ++j)
                            {
                                st[j] = __fmul_rn(st[j], decay);
                                pkv += st[j] * k_cur[d_rbase + j];
                            }
                            float kv = 0.0f;
#pragma unroll
                            for (int s = 0; s < 8; ++s)
                            {
                                const float ps = __shfl_sync(0xffffffffu, pkv, fold_src_base + s);
                                if (d_sp == 0u) kv += ps;
                            }
                            float my_delta = 0.0f;
                            if (d_sp == 0u)
                                my_delta = (sh.rec.v_local[rb][v_col] - kv) * beta_h;
                            const float delta = __shfl_sync(0xffffffffu, my_delta, fold_src_base);

                            float pout = 0.0f;
#pragma unroll
                            for (int j = 0; j < 16; ++j)
                            {
                                st[j] += k_cur[d_rbase + j] * delta;
                                pout += st[j] * q_cur[d_rbase + j];
                            }
                            cur_state_row = r;

                            if (inv.recurrence_compact_deltas != nullptr)
                            {
                                float *d_row = inv.recurrence_compact_deltas +
                                    (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                if (c == 0)
                                {
                                    if (tid < 128u) d_row[tid] = k_cur[tid];
                                    else if (tid == 128u) d_row[256] = decay;
                                }
                                if (d_sp == 0u) d_row[128 + my_vi] = my_delta;
                            }
                            if (inv.recurrence_state_snapshots != nullptr && ((leaf_mask >> r) & 1u) == 0u)
                            {
                                float *S_snap = inv.recurrence_state_snapshots +
                                    (static_cast<std::size_t>(r) * n_v + h) * 128u * 128u;
                                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                                {
#pragma unroll
                                    for (int j = 0; j < 16; ++j)
                                        S_snap[static_cast<std::size_t>(d_rbase + j) * 128u + my_vi] = st[j];
                                }
                                else
                                {
                                    auto *sp = reinterpret_cast<float4 *>(S_snap + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll
                                    for (int jg = 0; jg < 4; ++jg)
                                        sp[jg] = make_float4(st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]);
                                }
                            }

                            float out_vi = 0.0f;
#pragma unroll
                            for (int s = 0; s < 8; ++s)
                            {
                                const float ps = __shfl_sync(0xffffffffu, pout, fold_src_base + s);
                                if (d_sp == 0u) out_vi += ps;
                            }
                            if (d_sp == 0u)
                                inv.attn_output[static_cast<std::size_t>(r) * n_z + h * 128 + my_vi] = out_vi;
                        }
                        __syncthreads();
                    }
                }

                if (inv.recurrence_compact_deltas == nullptr && inv.tree_meta == nullptr)
                {
                    if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                    {
                        __syncthreads();
                        const unsigned v_col = warp * 4u + static_cast<unsigned>(v_local);
#pragma unroll
                        for (int j = 0; j < 16; ++j)
                            sh.s_stage[d_rbase + j][v_col] = st[j];
                        __syncthreads();
                        for (unsigned idx = tid; idx < 128u * 32u; idx += 256u)
                        {
                            const unsigned k_idx = idx >> 5;
                            const unsigned v_sub = idx & 31u;
                            S_head[static_cast<std::size_t>(k_idx) * 128u + c * 32 + v_sub] = sh.s_stage[k_idx][v_sub];
                        }
                        __syncthreads();
                    }
                    else
                    {
                        auto *sp = reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll
                        for (int jg = 0; jg < 4; ++jg)
                            sp[jg] = make_float4(st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]);
                    }
                }
            }
        }
        grid.sync();

        // Phase 3c: 2-heads-per-CTA (100% active threads!) GatedRMSNorm + SingleQ8 across all (row, head) pairs
        {
            const int n_v = inv.n_v_heads;
            const int n_z = n_v * 128;
            const int blocks_per_row = n_z / 32;
            const int total_heads = live_rows * n_v;
            const int half_cta = static_cast<int>(tid >> 7); // 0 or 1
            const unsigned h_tid = tid & 127u;
            const unsigned h_warp = warp & 3u;
            for (int base_task = cta_id * 2; base_task < total_heads; base_task += num_ctas * 2)
            {
                const int task = base_task + half_cta;
                const bool valid_task = (task < total_heads);
                float val = 0.0f;
                int r = 0, h = 0;
                std::size_t head_off = 0u;
                if (valid_task)
                {
                    r = task / n_v;
                    h = task - r * n_v;
                    head_off = static_cast<std::size_t>(r) * n_z + h * 128;
                    val = inv.attn_output[head_off + h_tid];
                    float sum_sq = val * val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
                    if (lane == 0u) sh.rec.warp_sums[warp] = sum_sq;
                }
                __syncthreads();
                if (valid_task)
                {
                    const unsigned w_base = static_cast<unsigned>(half_cta) * 4u;
                    float tot = 0.0f;
#pragma unroll
                    for (unsigned w = 0u; w < 4u; ++w) tot += sh.rec.warp_sums[w_base + w];
                    const float inv_rms = rsqrtf(tot / 128.0f + inv.ssm_norm_eps);
                    const float g_eff = inv.ssm_norm_subtract_one
                        ? (1.0f + inv.ssm_norm_gamma[h_tid]) : inv.ssm_norm_gamma[h_tid];
                    const float z = inv.z.output[head_off + h_tid];
                    float gate = (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                        ? (z / (1.0f + expf(-z)))
                        : (inv.ssm_norm_activation == GatedNormActivation::Sigmoid
                               ? (1.0f / (1.0f + expf(-z))) : z);
                    const float out_val = (val * inv_rms) * g_eff * gate;
                    inv.attn_output[head_off + h_tid] = out_val;
                    const std::size_t blk = static_cast<std::size_t>(r) * blocks_per_row + h * 4 + h_warp;
                    grouped_verifier::verifierQuantizeBlock32(
                        out_val,
                        reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]) + blk * 32u,
                        reinterpret_cast<float *>(sb + inv.scratch_off[7]) + blk, lane);
                }
                __syncthreads();
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 4: Roofline 16-col adaptive ssm_out (160 tiles16 = 1.000 wave! TransposedMma16/1-pass M16 Q6_K/FastDp4a16!)
        // ---------------------------------------------------------------------
        {
            unsigned cta4, gd4;
            asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta4));
            asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(gd4));
            const int lr4 = inv.live_rows ? *inv.live_rows : inv.row_capacity;
            auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
            const unsigned out_tiles = (static_cast<unsigned>(inv.ssm_out.weights.n) + 15u) >> 4;
            if constexpr (kCompat)
            {
                for (unsigned tile = cta4; tile < out_tiles; tile += gd4)
                    grouped_verifier::verifierTile16Dp4aRow8Dynamic(inv.ssm_out, tile << 4, lr4, q8_codes, q8_scales, sh.proj);
            }
            else
            {
                for (unsigned tile = cta4; tile < out_tiles; tile += gd4)
                    grouped_verifier::verifierDenseTile16Best<kOutCb>(inv.ssm_out, tile << 4, lr4, q8_codes, q8_scales, sh.proj);
            }
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_gdn

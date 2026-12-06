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
        /** @brief Phase-overlaid shared memory (<= 11.5 KB -> 4 CTAs/SM = 328 CTAs on RTX 3090!). */
        union VerifierGDNShared
        {
            float norm_256[256];
            float partials[16][4][32]; // 8,192 B (16 K-partitions x 4 rows x 32 cols)
            struct
            {
                alignas(16) float q_local[128];
                alignas(16) float k_local[128];
                alignas(16) float state_lo[8][256]; // 8,192 B (exact dual-row ValueMajor transpose)
                float warp_sums[8];
                float decay;
                float beta_h;
            } rec;
            alignas(16) float s_stage[128][17]; // 8,704 B (coalesced KeyMajor <-> register transpose)
        };
        static_assert(sizeof(VerifierGDNShared) <= 12288u,
            "VerifierGDNShared must fit 4 CTAs/SM in 48 KB SMEM on sm_86");
    } // namespace detail

    /**
     * @brief Persistent cooperative M = 1..16 MTP Grouped Verifier GDN megakernel (1 launch/layer).
     *
     * Strictly 0-ULP bit-equivalent to serial M=1 `CUDARetainedGDN` across every row m in [0, live_rows).
     */
    template <VerifierGDNCodebookMode Mode>
    __global__ __launch_bounds__(256, 2)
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
        auto *norm_codes   = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
        auto *norm_scales  = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
        auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
        auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
        auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
        auto *q8_codes     = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
        auto *q8_scales    = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
        auto *mixed_fp16   = reinterpret_cast<__half *>(sb + inv.scratch_off[8]);

        // ---------------------------------------------------------------------
        // Phase 1: Multi-row exact HC Prefix (Write + Norm + Inj + Down + Up + Read)
        // ---------------------------------------------------------------------
        const PrefillMatrixOperand no_inj{};
        retained_prefill::phasePrefillHCWriteNormQ8(
            sh.norm_256, live_rows, inv.hidden, inv.hc_eps,
            inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
            inv.trunk_out, inv.norm_gain, inv.normalized_out,
            norm_codes, norm_scales, nullptr, no_inj, nullptr, cta_id, num_ctas);
        grid.sync();

        if (inv.injection_out != nullptr)
        {
            if (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                inv.hc_injection.encoding == WeightEncoding::FP16 ||
                inv.hc_injection.encoding == WeightEncoding::BF16)
            {
                grouped_verifier::verifierFloatingRowProjection(
                    inv.normalized_out, inv.hc_injection.floating_weights,
                    static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, live_rows, 4, inv.hidden * 4, sh.norm_256, cta_id, num_ctas);
            }
            else if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised && cta_id == 0)
            {
                if constexpr (kCompat)
                    grouped_verifier::verifierProjectTile32Dynamic(
                        inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.partials);
                else if (inv.hc_injection_quant.weights.codebook_id == 19u)
                    grouped_verifier::verifierProjectTile32<19>(
                        inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.partials);
                else
                    __trap();
            }
        }

        // Weight-shared HC Down [R, 4H] (exact serial-M1 K-partition fold)
        const unsigned down_tiles = (static_cast<unsigned>(inv.low_rank) + 31u) >> 5;
        for (unsigned tile = static_cast<unsigned>(cta_id); tile < down_tiles; tile += static_cast<unsigned>(num_ctas))
        {
            if constexpr (kCompat)
                grouped_verifier::verifierProjectTile32Dynamic(
                    inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.partials);
            else
                grouped_verifier::verifierProjectTile32<19>(
                    inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.partials);
        }
        grid.sync();

        retained_prefill::phasePrefillHCDownSiluTwoTerm(
            live_rows, inv.low_rank, inv.hc_down.output, inv.activated_down_out,
            down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
        grid.sync();

        // Weight-shared Two-Term Q8 HC Up [4H, R] (256 cols/CTA -> 40 CTAs for 4H=10240)
        const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
        for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
        {
            if constexpr (kCompat)
                grouped_verifier::verifierTwoTermUpTile256Dynamic(
                    inv.hc_up_weights, tile << 8, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.read_logits_out);
            else
                grouped_verifier::verifierTwoTermUpTile256<19>(
                    inv.hc_up_weights, tile << 8, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.read_logits_out);
        }
        grid.sync();

        // HC ResidualRead + Q8(mixed) + FP16RNE(mixed)
        retained_prefill::phasePrefillHCReadNormQ8(
            sh.norm_256, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
            false, nullptr, 0.0f, false, nullptr,
            q8_codes, q8_scales, nullptr, nullptr, nullptr, cta_id, num_ctas,
            (inv.alpha_weights != nullptr || inv.beta_weights != nullptr) ? mixed_fp16 : nullptr);
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 2: Weight-shared QKV + Z + Alpha + Beta (exact serial-M1 KPAR)
        // ---------------------------------------------------------------------
        const unsigned qkv_tiles = (static_cast<unsigned>(inv.qkv.weights.n) + 31u) >> 5;
        const unsigned z_tiles = (static_cast<unsigned>(inv.z.weights.n) + 31u) >> 5;
        const unsigned total_tiles = qkv_tiles + z_tiles;
        for (unsigned tile = static_cast<unsigned>(cta_id); tile < total_tiles; tile += static_cast<unsigned>(num_ctas))
        {
            const bool is_qkv = tile < qkv_tiles;
            const VerifierProjection &proj = is_qkv ? inv.qkv : inv.z;
            const unsigned col_base = (is_qkv ? tile : (tile - qkv_tiles)) << 5;
            if constexpr (kCompat)
                grouped_verifier::verifierProjectTile32Dynamic(proj, col_base, live_rows, q8_codes, q8_scales, sh.partials);
            else if (is_qkv)
                grouped_verifier::verifierProjectTile32<kQkvCb>(proj, col_base, live_rows, q8_codes, q8_scales, sh.partials);
            else
                grouped_verifier::verifierProjectTile32<kZCb>(proj, col_base, live_rows, q8_codes, q8_scales, sh.partials);
        }
        if (inv.alpha_output != nullptr)
        {
            if (inv.alpha_weights != nullptr)
                grouped_verifier::verifierHalfRowProjection(
                    mixed_fp16, inv.alpha_weights, inv.alpha_output, live_rows,
                    inv.n_v_heads, inv.hidden, sh.norm_256, cta_id, num_ctas);
            else if (inv.alpha_alt.encoding != WeightEncoding::Absent)
                grouped_verifier::verifierFloatingRowProjection(
                    inv.mixed_out, inv.alpha_alt.floating_weights, static_cast<std::uint8_t>(inv.alpha_alt.encoding),
                    inv.alpha_output, live_rows, inv.n_v_heads, inv.hidden, sh.norm_256, cta_id, num_ctas);
        }
        if (inv.beta_output != nullptr)
        {
            if (inv.beta_weights != nullptr)
                grouped_verifier::verifierHalfRowProjection(
                    mixed_fp16, inv.beta_weights, inv.beta_output, live_rows,
                    inv.n_v_heads, inv.hidden, sh.norm_256, cta_id, num_ctas);
            else if (inv.beta_alt.encoding != WeightEncoding::Absent)
                grouped_verifier::verifierFloatingRowProjection(
                    inv.mixed_out, inv.beta_alt.floating_weights, static_cast<std::uint8_t>(inv.beta_alt.encoding),
                    inv.beta_output, live_rows, inv.n_v_heads, inv.hidden, sh.norm_256, cta_id, num_ctas);
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 3a: Exact sequential ShortConv1d + SiLU (+ optional per-row snapshot)
        //           Matches CUDARetainedGDN ascending accumulation order (0-ULP).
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
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 3b: Exact serial-M1 row-split GDN Recurrence over r = 0..live_rows-1
        //           (IDENTICAL 8-split x 16-elem ascending FMA order -> 0-ULP exact!)
        // ---------------------------------------------------------------------
        {
            constexpr float kQueryScale = 0x1.6a09e6p-4f;
            constexpr unsigned kChunksPerHead = 8u; // 16 V rows/CTA (2 V rows/warp)
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_z = n_v * 128;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const unsigned total_chunks = static_cast<unsigned>(n_v) * kChunksPerHead;

            for (unsigned chunk = static_cast<unsigned>(cta_id); chunk < total_chunks; chunk += static_cast<unsigned>(num_ctas))
            {
                const int h = static_cast<int>(chunk / kChunksPerHead);
                const int c = static_cast<int>(chunk % kChunksPerHead);
                int source_head = (h + inv.global_v_offset) % n_k;
                if (source_head < 0) source_head += n_k;

                const int vi0 = c * 16 + static_cast<int>(warp) * 2;
                const int vi1 = vi0 + 1;
                const unsigned w_sp = lane >> 2;
                const unsigned w_sub = lane & 3u;
                const unsigned wr_base = w_sub * 4u;
                const unsigned d_sp = lane & 7u;
                const int d_rbase = static_cast<int>(d_sp) * 16;
                const int fold_src_base = (lane < 8u) ? 0 : 8;
                float *wbuf = &sh.rec.state_lo[warp][0];

                float *S_head = inv.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
                float4 sv0, sv1;
                if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                {
                    __syncthreads();
                    for (unsigned idx = tid; idx < 128u * 16u; idx += 256u)
                    {
                        const unsigned k_idx = idx >> 4;
                        const unsigned v_sub = idx & 15u;
                        sh.s_stage[k_idx][v_sub] = S_head[static_cast<std::size_t>(k_idx) * 128u + c * 16 + v_sub];
                    }
                    __syncthreads();
                    const unsigned v0 = warp * 2u;
                    const unsigned v1 = v0 + 1u;
                    const unsigned k0 = lane * 4u;
                    sv0 = make_float4(sh.s_stage[k0 + 0u][v0], sh.s_stage[k0 + 1u][v0],
                                      sh.s_stage[k0 + 2u][v0], sh.s_stage[k0 + 3u][v0]);
                    sv1 = make_float4(sh.s_stage[k0 + 0u][v1], sh.s_stage[k0 + 1u][v1],
                                      sh.s_stage[k0 + 2u][v1], sh.s_stage[k0 + 3u][v1]);
                    __syncthreads();
                }
                else
                {
                    sv0 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4u);
                    sv1 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4u);
                }

                for (int r = 0; r < live_rows; ++r)
                {
                    const float *rec_row = inv.gdn_recurrence_in + static_cast<std::size_t>(r) * n_qkv;
                    if (tid < 128u)
                    {
                        sh.rec.q_local[tid] = rec_row[static_cast<std::size_t>(source_head) * 128u + tid];
                        sh.rec.k_local[tid] = rec_row[key_span + static_cast<std::size_t>(source_head) * 128u + tid];
                    }
                    else if (tid == 128u)
                    {
                        const float x = inv.alpha_output[static_cast<std::size_t>(r) * n_v + h] + inv.dt_bias[h];
                        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                        sh.rec.decay = expf(inv.A_log[h] * sp);
                        sh.rec.beta_h = 1.0f / (1.0f + expf(-inv.beta_output[static_cast<std::size_t>(r) * n_v + h]));
                    }
                    __syncthreads();

                    if (inv.use_qk_l2norm)
                    {
                        if (warp == 0u)
                        {
                            float q_sum = 0.0f;
                            for (int i = static_cast<int>(lane); i < 128; i += 32)
                                q_sum += sh.rec.q_local[i] * sh.rec.q_local[i];
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1)
                                q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
                            if (lane == 0u) sh.rec.warp_sums[0] = q_sum;
                        }
                        else if (warp == 1u)
                        {
                            float k_sum = 0.0f;
                            for (int i = static_cast<int>(lane); i < 128; i += 32)
                                k_sum += sh.rec.k_local[i] * sh.rec.k_local[i];
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1)
                                k_sum += __shfl_xor_sync(0xffffffffu, k_sum, off);
                            if (lane == 0u) sh.rec.warp_sums[1] = k_sum;
                        }
                        __syncthreads();
                        if (tid < 128u)
                        {
                            sh.rec.q_local[tid] *= (kQueryScale / sqrtf(sh.rec.warp_sums[0] + 1e-6f));
                            sh.rec.k_local[tid] *= (1.0f / sqrtf(sh.rec.warp_sums[1] + 1e-6f));
                        }
                        __syncthreads();
                    }
                    else
                    {
                        if (tid < 128u) sh.rec.q_local[tid] *= kQueryScale;
                        __syncthreads();
                    }

                    const float decay = sh.rec.decay;
                    const float beta_h = sh.rec.beta_h;
                    const float4 kv4 = *reinterpret_cast<const float4 *>(sh.rec.k_local + lane * 4u);

                    sv0.x *= decay; sv0.y *= decay; sv0.z *= decay; sv0.w *= decay;
                    sv1.x *= decay; sv1.y *= decay; sv1.z *= decay; sv1.w *= decay;

                    wbuf[(wr_base + 0u) * 16u + w_sp] = sv0.x;
                    wbuf[(wr_base + 1u) * 16u + w_sp] = sv0.y;
                    wbuf[(wr_base + 2u) * 16u + w_sp] = sv0.z;
                    wbuf[(wr_base + 3u) * 16u + w_sp] = sv0.w;
                    wbuf[(wr_base + 0u) * 16u + 8u + w_sp] = sv1.x;
                    wbuf[(wr_base + 1u) * 16u + 8u + w_sp] = sv1.y;
                    wbuf[(wr_base + 2u) * 16u + 8u + w_sp] = sv1.z;
                    wbuf[(wr_base + 3u) * 16u + 8u + w_sp] = sv1.w;
                    __syncwarp();

                    float pkv = 0.0f;
                    if (lane < 16u)
                    {
#pragma unroll
                        for (int k = 0; k < 16; ++k)
                            pkv += wbuf[static_cast<unsigned>(k) * 16u + lane] * sh.rec.k_local[d_rbase + k];
                    }
                    float kv = 0.0f;
#pragma unroll
                    for (int s = 0; s < 8; ++s)
                    {
                        const float ps = __shfl_sync(0xffffffffu, pkv, fold_src_base + s);
                        if (lane == 0u || lane == 8u) kv += ps;
                    }
                    float my_delta = 0.0f;
                    if (lane == 0u || lane == 8u)
                    {
                        const int my_vi = (lane == 0u) ? vi0 : vi1;
                        const float v_val = rec_row[2u * key_span + static_cast<std::size_t>(h) * 128u + my_vi];
                        my_delta = (v_val - kv) * beta_h;
                    }
                    const float delta0 = __shfl_sync(0xffffffffu, my_delta, 0);
                    const float delta1 = __shfl_sync(0xffffffffu, my_delta, 8);

                    sv0.x += kv4.x * delta0; sv0.y += kv4.y * delta0;
                    sv0.z += kv4.z * delta0; sv0.w += kv4.w * delta0;
                    sv1.x += kv4.x * delta1; sv1.y += kv4.y * delta1;
                    sv1.z += kv4.z * delta1; sv1.w += kv4.w * delta1;

                    if (inv.recurrence_compact_deltas != nullptr)
                    {
                        float *d_row = inv.recurrence_compact_deltas +
                            (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                        if (c == 0)
                        {
                            if (tid < 128u) d_row[tid] = sh.rec.k_local[tid];
                            else if (tid == 128u) d_row[256] = decay;
                        }
                        if (lane == 0u) d_row[128 + vi0] = delta0;
                        else if (lane == 8u) d_row[128 + vi1] = delta1;
                    }
                    else if (inv.recurrence_state_snapshots != nullptr)
                    {
                        float *S_snap = inv.recurrence_state_snapshots +
                            (static_cast<std::size_t>(r) * n_v + h) * 128u * 128u;
                        if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                        {
                            S_snap[static_cast<std::size_t>(lane * 4u + 0u) * 128u + vi0] = sv0.x;
                            S_snap[static_cast<std::size_t>(lane * 4u + 1u) * 128u + vi0] = sv0.y;
                            S_snap[static_cast<std::size_t>(lane * 4u + 2u) * 128u + vi0] = sv0.z;
                            S_snap[static_cast<std::size_t>(lane * 4u + 3u) * 128u + vi0] = sv0.w;
                            S_snap[static_cast<std::size_t>(lane * 4u + 0u) * 128u + vi1] = sv1.x;
                            S_snap[static_cast<std::size_t>(lane * 4u + 1u) * 128u + vi1] = sv1.y;
                            S_snap[static_cast<std::size_t>(lane * 4u + 2u) * 128u + vi1] = sv1.z;
                            S_snap[static_cast<std::size_t>(lane * 4u + 3u) * 128u + vi1] = sv1.w;
                        }
                        else
                        {
                            *reinterpret_cast<float4 *>(S_snap + static_cast<std::size_t>(vi0) * 128u + lane * 4u) = sv0;
                            *reinterpret_cast<float4 *>(S_snap + static_cast<std::size_t>(vi1) * 128u + lane * 4u) = sv1;
                        }
                    }

                    wbuf[(wr_base + 0u) * 16u + w_sp] = sv0.x;
                    wbuf[(wr_base + 1u) * 16u + w_sp] = sv0.y;
                    wbuf[(wr_base + 2u) * 16u + w_sp] = sv0.z;
                    wbuf[(wr_base + 3u) * 16u + w_sp] = sv0.w;
                    wbuf[(wr_base + 0u) * 16u + 8u + w_sp] = sv1.x;
                    wbuf[(wr_base + 1u) * 16u + 8u + w_sp] = sv1.y;
                    wbuf[(wr_base + 2u) * 16u + 8u + w_sp] = sv1.z;
                    wbuf[(wr_base + 3u) * 16u + 8u + w_sp] = sv1.w;
                    __syncwarp();

                    float pout = 0.0f;
                    if (lane < 16u)
                    {
#pragma unroll
                        for (int k = 0; k < 16; ++k)
                            pout += wbuf[static_cast<unsigned>(k) * 16u + lane] * sh.rec.q_local[d_rbase + k];
                    }
                    float out_vi = 0.0f;
#pragma unroll
                    for (int s = 0; s < 8; ++s)
                    {
                        const float ps = __shfl_sync(0xffffffffu, pout, fold_src_base + s);
                        if (lane == 0u || lane == 8u) out_vi += ps;
                    }
                    if (lane == 0u || lane == 8u)
                    {
                        const int my_vi = (lane == 0u) ? vi0 : vi1;
                        inv.attn_output[static_cast<std::size_t>(r) * n_z + h * 128 + my_vi] = out_vi;
                    }
                    __syncthreads();
                }

                if (inv.recurrence_compact_deltas == nullptr)
                {
                    if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                    {
                        __syncthreads();
                        const unsigned v0 = warp * 2u;
                        const unsigned v1 = v0 + 1u;
                        const unsigned k0 = lane * 4u;
                        sh.s_stage[k0 + 0u][v0] = sv0.x;
                        sh.s_stage[k0 + 1u][v0] = sv0.y;
                        sh.s_stage[k0 + 2u][v0] = sv0.z;
                        sh.s_stage[k0 + 3u][v0] = sv0.w;
                        sh.s_stage[k0 + 0u][v1] = sv1.x;
                        sh.s_stage[k0 + 1u][v1] = sv1.y;
                        sh.s_stage[k0 + 2u][v1] = sv1.z;
                        sh.s_stage[k0 + 3u][v1] = sv1.w;
                        __syncthreads();
                        for (unsigned idx = tid; idx < 128u * 16u; idx += 256u)
                        {
                            const unsigned k_idx = idx >> 4;
                            const unsigned v_sub = idx & 15u;
                            S_head[static_cast<std::size_t>(k_idx) * 128u + c * 16 + v_sub] = sh.s_stage[k_idx][v_sub];
                        }
                        __syncthreads();
                    }
                    else
                    {
                        *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4u) = sv0;
                        *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4u) = sv1;
                    }
                }
            }
        }
        grid.sync();

        // Phase 3c: Exact 128-thread (4-warp) GatedRMSNorm + SingleQ8 across all (row, head) pairs
        {
            const int n_v = inv.n_v_heads;
            const int n_z = n_v * 128;
            const int blocks_per_row = n_z / 32;
            const int total_heads = live_rows * n_v;
            for (int task = cta_id; task < total_heads; task += num_ctas)
            {
                const int r = task / n_v;
                const int h = task - r * n_v;
                const std::size_t head_off = static_cast<std::size_t>(r) * n_z + h * 128;
                float val = 0.0f;
                if (tid < 128u)
                {
                    val = inv.attn_output[head_off + tid];
                    float sum_sq = val * val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
                    if (lane == 0u) sh.rec.warp_sums[warp] = sum_sq;
                }
                __syncthreads();
                if (tid < 128u)
                {
                    float tot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 4; ++w) tot += sh.rec.warp_sums[w];
                    const float inv_rms = rsqrtf(tot / 128.0f + inv.ssm_norm_eps);
                    const float g_eff = inv.ssm_norm_subtract_one
                        ? (1.0f + inv.ssm_norm_gamma[tid]) : inv.ssm_norm_gamma[tid];
                    const float z = inv.z.output[head_off + tid];
                    float gate = (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                        ? (z / (1.0f + expf(-z)))
                        : (inv.ssm_norm_activation == GatedNormActivation::Sigmoid
                               ? (1.0f / (1.0f + expf(-z))) : z);
                    const float out_val = (val * inv_rms) * g_eff * gate;
                    inv.attn_output[head_off + tid] = out_val;
                    const std::size_t blk = static_cast<std::size_t>(r) * blocks_per_row + h * 4 + warp;
                    grouped_verifier::verifierQuantizeBlock32(
                        out_val, q8_codes + blk * 32u, q8_scales + blk, lane);
                }
                __syncthreads();
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 4: Weight-shared ssm_out [H, n_z] -> attn_proj (exact 0-ULP KPAR)
        // ---------------------------------------------------------------------
        const unsigned out_tiles = (static_cast<unsigned>(inv.ssm_out.weights.n) + 31u) >> 5;
        for (unsigned tile = static_cast<unsigned>(cta_id); tile < out_tiles; tile += static_cast<unsigned>(num_ctas))
        {
            if constexpr (kCompat)
                grouped_verifier::verifierProjectTile32Dynamic(inv.ssm_out, tile << 5, live_rows, q8_codes, q8_scales, sh.partials);
            else
                grouped_verifier::verifierProjectTile32<kOutCb>(inv.ssm_out, tile << 5, live_rows, q8_codes, q8_scales, sh.partials);
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_gdn

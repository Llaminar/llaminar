/**
 * @file CUDAGroupedVerifierGDNShardFloat.cu
 * @brief Roofline 2-CTA/SM persistent cooperative CUDA M = 1..16 Grouped Verifier GDN shard
 *        for arbitrary {BF16, FP16, FP32, Q8_0} mixes (e.g., UD-Q8_K_XL and pure BF16).
 *
 * Guarantees strict 0-ULP serial-row byte equivalence (`M = 1 == M = 2..16`) across every
 * projection (`hc_down`, `hc_inj`, `hc_up`, `qkv`, `z`, `alpha`, `beta`, `ssm_out`), ShortConv1d,
 * GDN Recurrence (linear & prefix-tree, snapshots & compact deltas), and GatedRMSNorm.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierMma.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"
#include "tensors/TensorKernels.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_gdn::detail
{
namespace
{
    __device__ __forceinline__ void stGlobalCsF32(float *p, float v)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(p), "f"(v));
#else
        *p = v;
#endif
    }

    __device__ __forceinline__ float ldGlobalCsF32(const float *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        float v;
        asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ float4 ldGlobalCsF4(const float4 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        float4 v;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ void stGlobalCsF4(float4 *p, float4 v)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
        *p = v;
#endif
    }

    __device__ __forceinline__ float shflIdxF32(float v, int src_lane)
    {
        return __shfl_sync(0xffffffffu, v, src_lane);
    }

    union VerifierGDNFloatShared
    {
        float norm_256[256];
        grouped_verifier::VerifierProjectShared proj; // <= 23,552 B
        struct
        {
            alignas(16) float q_local[4][128];
            alignas(16) float k_local[4][128];
            alignas(16) float v_local[4][32];
            alignas(16) float out_buf[4][32];
            alignas(16) float del_buf[4][32];
            float warp_sums[8];
            float decay[4];
            float beta_h[4];
            alignas(16) float s[32][128];
        } rec;
        struct
        {
            alignas(16) float4 q4[16][4][8];
            alignas(16) float4 k4[16][4][8];
            alignas(16) float v_local[16][32];
            alignas(16) float out_local[16][32];
            alignas(16) float red[2][8][4][8];
            float decay[16];
            float beta_h[16];
            int meta[4];
        } rec16;
        alignas(16) float s_stage[128][33];
    };
    static_assert(sizeof(VerifierGDNFloatShared) <= 23552u,
        "VerifierGDNFloatShared must fit 2 CTAs/SM in 48 KB SMEM on sm_86");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, 1)
#endif
    void cudaGroupedVerifierGDNFloatKernel(const __grid_constant__ GroupedVerifierGDNInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ VerifierGDNFloatShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        auto *sb = static_cast<unsigned char *>(inv.scratch);

        // ---------------------------------------------------------------------
        // Phase 1: HC Write + BranchRMSNorm + HC Down + HC Inj + /4-SiLU + HC Up + ResidualRead
        // ---------------------------------------------------------------------
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            const bool hc_down_float = inv.hc_down.isFloating();
            const bool hc_up_float   = retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding);

            grouped_verifier::verifierHCWriteNormQ8(
                sh.proj, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.norm_gain, inv.normalized_out,
                norm_codes, norm_scales,
                hc_down_float ? nullptr : &inv.hc_down.weights,
                cta_id, num_ctas);
            grid.sync();

            const bool has_float_inj = (inv.injection_out != nullptr) &&
                retained_prefill::isFloatingWeightEncoding(inv.hc_injection.encoding);
            const bool has_quant_inj = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);

            const unsigned hd_kb = hc_down_float ? 0u : static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = static_cast<unsigned>(inv.qkv.colCount()) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots2 = static_cast<unsigned>(inv.z.colCount()) / static_cast<unsigned>(inv.low_rank);
            const bool use_allwarp_hd = (!hc_down_float) &&
                (inv.hc_down.weights.codebook_id == 19u) &&
                (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                (hd_kb <= hd_slots0 + hd_slots1 + hd_slots2) && (num_ctas >= 1);

            if (hc_down_float)
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.normalized_out, inv.hc_down, inv.hc_down.output, nullptr,
                    live_rows, inv.low_rank, cta_id, num_ctas, sh.norm_256);
                __syncthreads();
                if (has_float_inj)
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.normalized_out, inv.hc_injection, inv.injection_out,
                        live_rows, cta_id, num_ctas, sh.norm_256);
                }
                else if (has_quant_inj && cta_id == 0)
                {
                    grouped_verifier::verifierHCQuantInjQ8Fast(
                        inv.hc_injection_quant, live_rows, norm_codes, norm_scales, sh.proj);
                }
            }
            else if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownAndInj<false>(
                    inv.hc_down, live_rows, inv.hidden, inv.low_rank,
                    hd_slots0, inv.read_logits_out, inv.qkv.output, hd_slots1,
                    has_float_inj, has_quant_inj, inv.normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh.proj, cta_id, num_ctas, inv.z.output, hd_slots2);
            }
            else
            {
                const unsigned down_tiles4 = (static_cast<unsigned>(inv.low_rank) + 3u) >> 2;
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < down_tiles4; tile += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierHCDownQ8SubWarp4Col(
                        inv.hc_down, tile << 2, live_rows, norm_codes, norm_scales, sh.proj);
                __syncthreads();
                if (has_float_inj)
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.normalized_out, inv.hc_injection, inv.injection_out,
                        live_rows, cta_id, num_ctas, sh.norm_256);
                }
                else if (has_quant_inj && cta_id == 0)
                {
                    grouped_verifier::verifierHCQuantInjQ8Fast(
                        inv.hc_injection_quant, live_rows, norm_codes, norm_scales, sh.proj);
                }
            }
            grid.sync();

            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
            float *act_down = inv.activated_down_out ? inv.activated_down_out : inv.hc_down.output;

            if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.qkv.output, inv.hc_down.output, act_down,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    cta_id, num_ctas, hd_slots2, inv.z.output);
            }
            else if (hc_up_float)
            {
                retained_prefill::phasePrefillHCDownSiluFloatOnly(
                    live_rows, inv.low_rank, inv.hc_down.output, act_down, nullptr, 1, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            grid.sync();

            if (hc_up_float)
            {
                grouped_verifier::runVerifierFloatOperand(
                    act_down, inv.hc_up_float, inv.read_logits_out,
                    live_rows, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                grouped_verifier::verifierTwoTermUpQ8Fast(
                    inv.hc_up_weights, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.read_logits_out, sh.proj, cta_id, num_ctas);
            }
            grid.sync();

            auto *q8_codes   = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *q8_scales  = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
            auto *mixed_fp16 = (inv.alpha_weights != nullptr || inv.beta_weights != nullptr)
                ? reinterpret_cast<__half *>(sb + inv.scratch_off[8])
                : nullptr;
            grouped_verifier::verifierHCReadNormQ8(
                sh.proj, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                false, nullptr, 0.0f, false, nullptr,
                q8_codes, q8_scales, nullptr, nullptr, cta_id, num_ctas, mixed_fp16);
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 2: QKV + Z + Alpha + Beta (any mix of Floating + Q8_0, strict 0-ULP M=1 == M=2..16)
        // ---------------------------------------------------------------------
        {
            auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);

            if (inv.qkv.isFloating())
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.mixed_out, inv.qkv, inv.qkv.output, nullptr,
                    live_rows, inv.qkv.float_n, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                const unsigned tiles = (static_cast<unsigned>(inv.qkv.weights.n) + 15u) >> 4;
                for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                        inv.qkv, t << 4, live_rows, q8_codes, q8_scales, sh.proj);
            }
            __syncthreads();

            if (inv.z.isFloating())
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.mixed_out, inv.z, inv.z.output, nullptr,
                    live_rows, inv.z.float_n, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                const unsigned tiles = (static_cast<unsigned>(inv.z.weights.n) + 15u) >> 4;
                for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                        inv.z, t << 4, live_rows, q8_codes, q8_scales, sh.proj);
            }
            __syncthreads();

            // Alpha projection: FP16-RNE, Floating (BF16/FP16/FP32), or Q8_0 (UD-Q8_K_XL!)
            if (inv.alpha_output != nullptr)
            {
                if (inv.alpha_weights != nullptr)
                {
                    auto *mixed_fp16 = reinterpret_cast<__half *>(sb + inv.scratch_off[8]);
                    for (int col = cta_id; col < inv.n_v_heads; col += num_ctas)
                        grouped_verifier::verifierHalfRowProjection(
                            mixed_fp16, inv.alpha_weights, inv.alpha_output, live_rows,
                            inv.n_v_heads, inv.hidden, sh.proj, col, inv.n_v_heads);
                }
                else if (retained_prefill::isFloatingWeightEncoding(inv.alpha_alt.encoding))
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.mixed_out, inv.alpha_alt, inv.alpha_output,
                        live_rows, cta_id, num_ctas, sh.norm_256);
                }
                else if (inv.alpha_quant.weights.payload != nullptr)
                {
                    const unsigned tiles = (static_cast<unsigned>(inv.alpha_quant.weights.n) + 15u) >> 4;
                    for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                        grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                            inv.alpha_quant, t << 4, live_rows, q8_codes, q8_scales, sh.proj);
                }
                __syncthreads();
            }

            // Beta projection: FP16-RNE, Floating (BF16/FP16/FP32), or Q8_0 (UD-Q8_K_XL!)
            if (inv.beta_output != nullptr)
            {
                if (inv.beta_weights != nullptr)
                {
                    auto *mixed_fp16 = reinterpret_cast<__half *>(sb + inv.scratch_off[8]);
                    for (int col = cta_id; col < inv.n_v_heads; col += num_ctas)
                        grouped_verifier::verifierHalfRowProjection(
                            mixed_fp16, inv.beta_weights, inv.beta_output, live_rows,
                            inv.n_v_heads, inv.hidden, sh.proj, col, inv.n_v_heads);
                }
                else if (retained_prefill::isFloatingWeightEncoding(inv.beta_alt.encoding))
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.mixed_out, inv.beta_alt, inv.beta_output,
                        live_rows, cta_id, num_ctas, sh.norm_256);
                }
                else if (inv.beta_quant.weights.payload != nullptr)
                {
                    const unsigned tiles = (static_cast<unsigned>(inv.beta_quant.weights.n) + 15u) >> 4;
                    for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                        grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                            inv.beta_quant, t << 4, live_rows, q8_codes, q8_scales, sh.proj);
                }
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3a: ShortConv1d + SiLU (linear chain + prefix tree + rollback snapshots)
        // ---------------------------------------------------------------------
        const int n_qkv = inv.qkv.colCount();
        {
            const unsigned tid = threadIdx.x;
            for (int ch = cta_id * 256 + static_cast<int>(tid); ch < n_qkv; ch += num_ctas * 256)
            {
                const float *cw = inv.conv_weight + static_cast<std::size_t>(ch) * 4u;
                const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
                const bool has_bias = (inv.conv_bias != nullptr);
                const float bias = has_bias ? inv.conv_bias[ch] : 0.0f;
                float *cs = inv.convStatePtr() + static_cast<std::size_t>(ch) * 3u;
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
        }

        // ---------------------------------------------------------------------
        // Phase 3b: GDN Recurrence (fast 1-pass rec16 + full 4-row tree/snapshot fallback)
        // ---------------------------------------------------------------------
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            constexpr float kQueryScale = 0x1.6a09e6p-4f;
            constexpr unsigned kChunksPerHead = 4u;
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_z = n_v * 128;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const unsigned total_chunks = static_cast<unsigned>(n_v) * kChunksPerHead;
            const uint16_t leaf_mask = (inv.tree_meta != nullptr)
                ? inv.tree_meta->is_leaf_mask
                : static_cast<uint16_t>(1u << (live_rows - 1));
            const unsigned cta3 = blockIdx.x;
            const unsigned gd3 = gridDim.x;

            const bool use_fast_rec16 =
                (inv.tree_meta == nullptr) &&
                (inv.recurrence_state_snapshots == nullptr) &&
                (n_v > 0) &&
                (static_cast<int>(gd3) >= n_v * 4);
            if (use_fast_rec16)
            {
                const int eff_ctas = min(static_cast<int>(gd3), n_v * 32);
                if (static_cast<int>(cta3) < eff_ctas)
                {
                    const int base_cph = eff_ctas / n_v;
                    const int extra_h  = eff_ctas % n_v;
                    const int big_ctas = extra_h * (base_cph + 1);
                    int h = 0, c_idx = 0, c_cnt = 0;
                    if (static_cast<int>(cta3) < big_ctas)
                    {
                        c_cnt = base_cph + 1;
                        h = static_cast<int>(cta3) / c_cnt;
                        c_idx = static_cast<int>(cta3) - h * c_cnt;
                    }
                    else
                    {
                        c_cnt = base_cph;
                        const int rem = static_cast<int>(cta3) - big_ctas;
                        h = extra_h + rem / c_cnt;
                        c_idx = rem - (h - extra_h) * c_cnt;
                    }
                    const int v_begin = (c_idx * 128) / c_cnt;
                    const int v_end   = ((c_idx + 1) * 128) / c_cnt;
                    const int v_cnt   = v_end - v_begin;
                    int source_head = (h + inv.global_v_offset) % n_k;
                    if (source_head < 0) source_head += n_k;

                    const unsigned d_sp = lane & 7u;
                    const int d_rbase = static_cast<int>(d_sp) * 16;
                    const int v_sub = static_cast<int>(warp) * 4 + static_cast<int>(lane >> 3);
                    const bool active_v = (v_sub < v_cnt);
                    const int my_vi = v_begin + v_sub;
                    float *S_head = inv.recurrenceStatePtr() + static_cast<std::size_t>(h) * 128u * 128u;
                    const bool is_key_major = (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous);

                    float st[16];
                    if (is_key_major)
                    {
                        if (static_cast<int>(lane) < v_cnt)
                        {
#pragma unroll
                            for (int ki = 0; ki < 16; ++ki)
                                st[ki] = ldGlobalCsF32(
                                    S_head + static_cast<std::size_t>(warp + static_cast<unsigned>(ki) * 8u) * 128u + v_begin + lane);
                        }
                    }
                    else if (active_v)
                    {
                        const auto *sp = reinterpret_cast<const float4 *>(
                            S_head + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll
                        for (int jg = 0; jg < 4; ++jg)
                        {
                            const float4 v4 = ldGlobalCsF4(sp + jg);
                            st[jg * 4 + 0] = v4.x; st[jg * 4 + 1] = v4.y;
                            st[jg * 4 + 2] = v4.z; st[jg * 4 + 3] = v4.w;
                        }
                    }

                    float q0a = 0.0f, q1a = 0.0f, q2a = 0.0f, q3a = 0.0f;
                    float k0a = 0.0f, k1a = 0.0f, k2a = 0.0f, k3a = 0.0f;
                    float va = 0.0f, deca = 0.0f, bha = 0.0f;
                    const float dtb = __ldg(inv.dt_bias + h);
                    const float alh = __ldg(inv.A_log + h);
                    const bool has_deltas = (inv.recurrence_compact_deltas != nullptr);

                    auto prep_r = [&](int r,
                                      float &q0, float &q1, float &q2, float &q3,
                                      float &k0, float &k1, float &k2, float &k3,
                                      float &vv, float &dv, float &bhv) __attribute__((always_inline)) {
                        const float *rec_row = inv.gdn_recurrence_in + static_cast<std::size_t>(r) * n_qkv;
                        const float *q_src = rec_row + static_cast<std::size_t>(source_head) * 128u;
                        q0 = __ldg(q_src + lane);
                        q1 = __ldg(q_src + lane + 32u);
                        q2 = __ldg(q_src + lane + 64u);
                        q3 = __ldg(q_src + lane + 96u);
                        float qsc = kQueryScale;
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
                            qsc = kQueryScale / sqrtf(q_sum + 1e-6f);
                        }
                        q0 *= qsc; q1 *= qsc; q2 *= qsc; q3 *= qsc;

                        const float *k_src = rec_row + key_span + static_cast<std::size_t>(source_head) * 128u;
                        k0 = __ldg(k_src + lane);
                        k1 = __ldg(k_src + lane + 32u);
                        k2 = __ldg(k_src + lane + 64u);
                        k3 = __ldg(k_src + lane + 96u);
                        float ksc = 1.0f;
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
                            ksc = 1.0f / sqrtf(k_sum + 1e-6f);
                        }
                        k0 *= ksc; k1 *= ksc; k2 *= ksc; k3 *= ksc;

                        if (static_cast<int>(lane) < v_cnt)
                            vv = __ldg(rec_row + 2u * key_span + static_cast<std::size_t>(h) * 128u + v_begin + lane);
                        if (lane == 0u)
                        {
                            const float x = __ldg(inv.alpha_output + static_cast<std::size_t>(r) * n_v + h) + dtb;
                            const float spv = (x > 20.0f) ? x : log1pf(expf(x));
                            dv = expf(alh * spv);
                            bhv = 1.0f / (1.0f + expf(-__ldg(inv.beta_output + static_cast<std::size_t>(r) * n_v + h)));
                            if (c_idx == 0 && has_deltas)
                            {
                                float *d_row = inv.recurrence_compact_deltas +
                                    (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                                stGlobalCsF32(d_row + 256, dv);
                            }
                        }
                        if (c_idx == 0 && has_deltas)
                        {
                            float *d_row = inv.recurrence_compact_deltas +
                                (static_cast<std::size_t>(r) * n_v + h) * kCompactRecurrenceDeltaFloatsPerHead;
                            stGlobalCsF32(d_row + lane, k0);
                            stGlobalCsF32(d_row + lane + 32u, k1);
                            stGlobalCsF32(d_row + lane + 64u, k2);
                            stGlobalCsF32(d_row + lane + 96u, k3);
                        }
                    };
                    if (static_cast<int>(warp) < live_rows)
                        prep_r(static_cast<int>(warp), q0a, q1a, q2a, q3a, k0a, k1a, k2a, k3a, va, deca, bha);

                    if (is_key_major)
                    {
                        if (static_cast<int>(lane) < v_cnt)
                        {
#pragma unroll
                            for (int ki = 0; ki < 16; ++ki)
                                sh.s_stage[warp + static_cast<unsigned>(ki) * 8u][lane] = st[ki];
                        }
                        __syncthreads();
                        if (active_v)
                        {
#pragma unroll
                            for (int j = 0; j < 16; ++j)
                                st[j] = sh.s_stage[d_rbase + j][v_sub];
                        }
                        __syncthreads();
                    }

                    const unsigned si = ((((lane & 15u) >> 2) * 8u) + (lane >> 4)) * 4u + (lane & 3u);
                    auto put_r = [&](int r,
                                     float q0, float q1, float q2, float q3,
                                     float k0, float k1, float k2, float k3,
                                     float vv, float dv, float bhv) __attribute__((always_inline)) {
                        float *qf = reinterpret_cast<float *>(&sh.rec16.q4[r][0][0]);
                        float *kf = reinterpret_cast<float *>(&sh.rec16.k4[r][0][0]);
                        qf[si] = q0; qf[si + 8u] = q1; qf[si + 16u] = q2; qf[si + 24u] = q3;
                        kf[si] = k0; kf[si + 8u] = k1; kf[si + 16u] = k2; kf[si + 24u] = k3;
                        if (static_cast<int>(lane) < v_cnt)
                            sh.rec16.v_local[r][lane] = vv;
                        if (lane == 0u)
                        {
                            sh.rec16.decay[r] = dv;
                            sh.rec16.beta_h[r] = bhv;
                        }
                    };
                    if (static_cast<int>(warp) < live_rows)
                        put_r(static_cast<int>(warp), q0a, q1a, q2a, q3a, k0a, k1a, k2a, k3a, va, deca, bha);
                    if (static_cast<int>(warp + 8u) < live_rows)
                    {
                        prep_r(static_cast<int>(warp + 8u), q0a, q1a, q2a, q3a, k0a, k1a, k2a, k3a, va, deca, bha);
                        put_r(static_cast<int>(warp + 8u), q0a, q1a, q2a, q3a, k0a, k1a, k2a, k3a, va, deca, bha);
                    }
                    if (tid == 0u)
                    {
                        sh.rec16.meta[0] = h;
                        sh.rec16.meta[1] = v_begin;
                        sh.rec16.meta[2] = v_cnt;
                    }
                    __syncthreads();

                    if (static_cast<int>(warp) * 4 < v_cnt)
                    {
#pragma unroll 1
                        for (int r = 0; r < live_rows; ++r)
                        {
                            const float decay = sh.rec16.decay[r];
                            const float4 k0 = sh.rec16.k4[r][0][d_sp];
                            const float4 k1 = sh.rec16.k4[r][1][d_sp];
                            const float4 k2 = sh.rec16.k4[r][2][d_sp];
                            const float4 k3 = sh.rec16.k4[r][3][d_sp];
#pragma unroll
                            for (int j = 0; j < 16; ++j)
                                st[j] = __fmul_rn(st[j], decay);

                            float pkv = 0.0f;
                            pkv += st[0]  * k0.x; pkv += st[1]  * k0.y; pkv += st[2]  * k0.z; pkv += st[3]  * k0.w;
                            pkv += st[4]  * k1.x; pkv += st[5]  * k1.y; pkv += st[6]  * k1.z; pkv += st[7]  * k1.w;
                            pkv += st[8]  * k2.x; pkv += st[9]  * k2.y; pkv += st[10] * k2.z; pkv += st[11] * k2.w;
                            pkv += st[12] * k3.x; pkv += st[13] * k3.y; pkv += st[14] * k3.z; pkv += st[15] * k3.w;

                            const unsigned v_in_w = lane >> 3;
                            const unsigned rb = static_cast<unsigned>(r) & 1u;
                            sh.rec16.red[rb][warp][v_in_w][d_sp] = pkv;
                            __syncwarp(0xffffffffu);
                            const float4 kp03 = *reinterpret_cast<const float4 *>(&sh.rec16.red[rb][warp][v_in_w][0]);
                            const float4 kp47 = *reinterpret_cast<const float4 *>(&sh.rec16.red[rb][warp][v_in_w][4]);
                            const float kv = (((((((__fadd_rn(0.0f, kp03.x) + kp03.y) + kp03.z) + kp03.w) +
                                                kp47.x) + kp47.y) + kp47.z) + kp47.w);
                            const float delta = (sh.rec16.v_local[r][v_sub] - kv) * sh.rec16.beta_h[r];
                            if (d_sp == 0u)
                                sh.rec16.v_local[r][v_sub] = delta;

                            st[0]  += k0.x * delta; st[1]  += k0.y * delta; st[2]  += k0.z * delta; st[3]  += k0.w * delta;
                            st[4]  += k1.x * delta; st[5]  += k1.y * delta; st[6]  += k1.z * delta; st[7]  += k1.w * delta;
                            st[8]  += k2.x * delta; st[9]  += k2.y * delta; st[10] += k2.z * delta; st[11] += k2.w * delta;
                            st[12] += k3.x * delta; st[13] += k3.y * delta; st[14] += k3.z * delta; st[15] += k3.w * delta;

                            const float4 q0 = sh.rec16.q4[r][0][d_sp];
                            const float4 q1 = sh.rec16.q4[r][1][d_sp];
                            const float4 q2 = sh.rec16.q4[r][2][d_sp];
                            const float4 q3 = sh.rec16.q4[r][3][d_sp];
                            float pout = 0.0f;
                            pout += st[0]  * q0.x; pout += st[1]  * q0.y; pout += st[2]  * q0.z; pout += st[3]  * q0.w;
                            pout += st[4]  * q1.x; pout += st[5]  * q1.y; pout += st[6]  * q1.z; pout += st[7]  * q1.w;
                            pout += st[8]  * q2.x; pout += st[9]  * q2.y; pout += st[10] * q2.z; pout += st[11] * q2.w;
                            pout += st[12] * q3.x; pout += st[13] * q3.y; pout += st[14] * q3.z; pout += st[15] * q3.w;

                            sh.rec16.red[rb][warp][v_in_w][d_sp] = pout;
                            __syncwarp(0xffffffffu);
                            if (d_sp == 0u)
                            {
                                const float4 op03 = *reinterpret_cast<const float4 *>(&sh.rec16.red[rb][warp][v_in_w][0]);
                                const float4 op47 = *reinterpret_cast<const float4 *>(&sh.rec16.red[rb][warp][v_in_w][4]);
                                sh.rec16.out_local[r][v_sub] =
                                    (((((((__fadd_rn(0.0f, op03.x) + op03.y) + op03.z) + op03.w) +
                                        op47.x) + op47.y) + op47.z) + op47.w);
                            }
                        }
                    }

                    __syncthreads();
                    {
                        const int hm = sh.rec16.meta[0];
                        const int vb_m = sh.rec16.meta[1];
                        const int vc_m = sh.rec16.meta[2];
                        if (static_cast<int>(lane) < vc_m)
                        {
                            const int v_col_g = hm * 128 + vb_m + static_cast<int>(lane);
                            for (int r = static_cast<int>(warp); r < live_rows; r += 8)
                            {
                                inv.attn_output[static_cast<std::size_t>(r) * n_z + v_col_g] = sh.rec16.out_local[r][lane];
                                if (inv.recurrence_compact_deltas != nullptr)
                                {
                                    float *d_row = inv.recurrence_compact_deltas +
                                        (static_cast<std::size_t>(r) * n_v + hm) * kCompactRecurrenceDeltaFloatsPerHead;
                                    stGlobalCsF32(d_row + 128 + vb_m + lane, sh.rec16.v_local[r][lane]);
                                }
                            }
                        }
                        if (inv.recurrence_compact_deltas == nullptr)
                        {
                            float *S_dst = inv.recurrenceStatePtr() + static_cast<std::size_t>(hm) * 128u * 128u;
                            if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                            {
                                __syncthreads();
                                if (v_sub < vc_m)
                                {
#pragma unroll
                                    for (int j = 0; j < 16; ++j)
                                        sh.s_stage[d_rbase + j][v_sub] = st[j];
                                }
                                __syncthreads();
                                if (static_cast<int>(lane) < vc_m)
                                {
#pragma unroll 1
                                    for (int ki = 0; ki < 16; ++ki)
                                        stGlobalCsF32(
                                            S_dst + static_cast<std::size_t>(warp + static_cast<unsigned>(ki) * 8u) * 128u + vb_m + lane,
                                            sh.s_stage[warp + static_cast<unsigned>(ki) * 8u][lane]);
                                }
                            }
                            else if (v_sub < vc_m)
                            {
                                auto *sp = reinterpret_cast<float4 *>(
                                    S_dst + static_cast<std::size_t>(vb_m + v_sub) * 128u + d_rbase);
#pragma unroll
                                for (int jg = 0; jg < 4; ++jg)
                                    stGlobalCsF4(sp + jg, make_float4(
                                        st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]));
                            }
                        }
                    }
                }
            }
            else
            {
                for (unsigned chunk = cta3; chunk < total_chunks; chunk += gd3)
                {
                    const int h = static_cast<int>(chunk / kChunksPerHead);
                    const int c = static_cast<int>(chunk % kChunksPerHead);
                    int source_head = (h + inv.global_v_offset) % n_k;
                    if (source_head < 0) source_head += n_k;

                    const int vi0 = c * 32 + static_cast<int>(warp) * 4;
                    const int v_local = static_cast<int>(lane >> 3);
                    const int my_vi = vi0 + v_local;
                    const unsigned d_sp = lane & 7u;
                    const int d_rbase = static_cast<int>(d_sp) * 16;
                    const int fold_src_base = static_cast<int>(lane & ~7u);

                    float *S_head = inv.recurrenceStatePtr() + static_cast<std::size_t>(h) * 128u * 128u;
                    const unsigned v_col0 = warp * 4u + static_cast<unsigned>(v_local);
                    float *st = &sh.rec.s[v_col0][d_rbase];
                    if (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
                    {
                        __syncthreads();
#pragma unroll 1
                        for (unsigned idx = tid; idx < 128u * 32u; idx += 256u)
                        {
                            const unsigned k_idx = idx >> 5;
                            const unsigned v_sub = idx & 31u;
                            sh.rec.s[v_sub][k_idx] = S_head[static_cast<std::size_t>(k_idx) * 128u + c * 32 + v_sub];
                        }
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
#pragma unroll 1
                                for (int jg = 0; jg < 4; ++jg)
                                {
                                    const float4 kv4 = k4p[jg];
                                    st[jg * 4 + 0] = __fmul_rn(st[jg * 4 + 0], decay); pkv += st[jg * 4 + 0] * kv4.x;
                                    st[jg * 4 + 1] = __fmul_rn(st[jg * 4 + 1], decay); pkv += st[jg * 4 + 1] * kv4.y;
                                    st[jg * 4 + 2] = __fmul_rn(st[jg * 4 + 2], decay); pkv += st[jg * 4 + 2] * kv4.z;
                                    st[jg * 4 + 3] = __fmul_rn(st[jg * 4 + 3], decay); pkv += st[jg * 4 + 3] * kv4.w;
                                }

                                float kv = 0.0f;
#pragma unroll 1
                                for (int s = 0; s < 8; ++s)
                                {
                                    const float ps = shflIdxF32(pkv, fold_src_base + s);
                                    if (d_sp == 0u) kv += ps;
                                }
                                float my_delta = 0.0f;
                                if (d_sp == 0u)
                                {
                                    my_delta = (sh.rec.v_local[rb][v_col] - kv) * beta_h;
                                    sh.rec.del_buf[rb][v_col] = my_delta;
                                }
                                const float delta = shflIdxF32(my_delta, fold_src_base);

                                float pout = 0.0f;
#pragma unroll 1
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
#pragma unroll 1
                                        for (int j = 0; j < 16; ++j)
                                            S_snap[static_cast<std::size_t>(d_rbase + j) * 128u + my_vi] = st[j];
                                    }
                                    else
                                    {
                                        auto *sp = reinterpret_cast<float4 *>(S_snap + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll 1
                                        for (int jg = 0; jg < 4; ++jg)
                                            sp[jg] = make_float4(st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]);
                                    }
                                }

                                float out_vi = 0.0f;
#pragma unroll 1
                                for (int s = 0; s < 8; ++s)
                                {
                                    const float ps = shflIdxF32(pout, fold_src_base + s);
                                    if (d_sp == 0u) out_vi += ps;
                                }
                                if (d_sp == 0u)
                                    sh.rec.out_buf[rb][v_col] = out_vi;
                            }
                            __syncthreads();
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
#pragma unroll 1
                                        for (int j = 0; j < 16; ++j)
                                            st[j] = S_src[static_cast<std::size_t>(d_rbase + j) * 128u + my_vi];
                                    }
                                    else
                                    {
                                        const auto *sp = reinterpret_cast<const float4 *>(S_src + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll 1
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
#pragma unroll 1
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
#pragma unroll 1
                                for (int j = 0; j < 16; ++j)
                                {
                                    st[j] = __fmul_rn(st[j], decay);
                                    pkv += st[j] * k_cur[d_rbase + j];
                                }
                                float kv = 0.0f;
#pragma unroll 1
                                for (int s = 0; s < 8; ++s)
                                {
                                    const float ps = shflIdxF32(pkv, fold_src_base + s);
                                    if (d_sp == 0u) kv += ps;
                                }
                                float my_delta = 0.0f;
                                if (d_sp == 0u)
                                    my_delta = (sh.rec.v_local[rb][v_col] - kv) * beta_h;
                                const float delta = shflIdxF32(my_delta, fold_src_base);

                                float pout = 0.0f;
#pragma unroll 1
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
#pragma unroll 1
                                        for (int j = 0; j < 16; ++j)
                                            S_snap[static_cast<std::size_t>(d_rbase + j) * 128u + my_vi] = st[j];
                                    }
                                    else
                                    {
                                        auto *sp = reinterpret_cast<float4 *>(S_snap + static_cast<std::size_t>(my_vi) * 128u + d_rbase);
#pragma unroll 1
                                        for (int jg = 0; jg < 4; ++jg)
                                            sp[jg] = make_float4(st[jg * 4 + 0], st[jg * 4 + 1], st[jg * 4 + 2], st[jg * 4 + 3]);
                                    }
                                }

                                float out_vi = 0.0f;
#pragma unroll 1
                                for (int s = 0; s < 8; ++s)
                                {
                                    const float ps = shflIdxF32(pout, fold_src_base + s);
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
#pragma unroll 1
                            for (unsigned idx = tid; idx < 128u * 32u; idx += 256u)
                            {
                                const unsigned k_idx = idx >> 5;
                                const unsigned v_sub = idx & 31u;
                                S_head[static_cast<std::size_t>(k_idx) * 128u + c * 32 + v_sub] = sh.rec.s[v_sub][k_idx];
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
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 3c: 2-heads/CTA GatedRMSNorm (+ optional SingleQ8 if ssm_out is Q8_0)
        // ---------------------------------------------------------------------
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const int n_v = inv.n_v_heads;
            const int n_z = n_v * 128;
            const int blocks_per_row = n_z / 32;
            const int total_heads = live_rows * n_v;
            const int half_cta = static_cast<int>(tid >> 7);
            const unsigned h_tid = tid & 127u;
            const unsigned h_warp = warp & 3u;
            const bool need_q8 = !inv.ssm_out.isFloating();
            auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);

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
                    val = __ldg(inv.attn_output + head_off + h_tid);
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
                        ? (1.0f + __ldg(inv.ssm_norm_gamma + h_tid))
                        : __ldg(inv.ssm_norm_gamma + h_tid);
                    const float z = __ldg(inv.z.output + head_off + h_tid);
                    const float gate = (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                        ? (z / (1.0f + expf(-z)))
                        : (inv.ssm_norm_activation == GatedNormActivation::Sigmoid
                               ? (1.0f / (1.0f + expf(-z))) : z);
                    const float out_val = (val * inv_rms) * g_eff * gate;
                    inv.attn_output[head_off + h_tid] = out_val;
                    if (need_q8)
                    {
                        const std::size_t blk = static_cast<std::size_t>(r) * blocks_per_row +
                            static_cast<std::size_t>(h) * 4u + h_warp;
                        grouped_verifier::verifierQuantizeBlock32(
                            out_val, q8_codes + blk * 32u, q8_scales + blk, lane);
                    }
                }
                if (base_task + num_ctas * 2 < total_heads)
                    __syncthreads();
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 4: ssm_out (Floating or Q8_0, strict 0-ULP M=1 == M=2..16)
        // ---------------------------------------------------------------------
        {
            if (inv.ssm_out.isFloating())
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.attn_output, inv.ssm_out, inv.ssm_out.output, nullptr,
                    live_rows, inv.ssm_out.float_n, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
                auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
                const unsigned tiles = (static_cast<unsigned>(inv.ssm_out.weights.n) + 15u) >> 4;
                for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                        inv.ssm_out, t << 4, live_rows, q8_codes, q8_scales, sh.proj);
            }
        }
    }
} // namespace

    const void *lookupVerifierGDNShardFloatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNFloatKernel);
    }
} // namespace llaminar2::cuda::grouped_verifier_gdn::detail

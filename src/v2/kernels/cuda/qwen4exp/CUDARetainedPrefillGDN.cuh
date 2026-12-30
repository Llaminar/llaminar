/**
 * @file CUDARetainedPrefillGDN.cuh
 * @brief Persistent cooperative per-layer CUDA Pre-Attention Full GDN Prefill megakernel.
 *
 * Mirrors ROCmRetainedPrefillGDN.h for full backend symmetry on sm_86+:
 * collapses the entire participant-local GDN prefill chain (HC write + BranchRMSNorm +
 * injection + HC Down + /4-SiLU + Two-Term Q8 + HC Up + ResidualRead + QKV/Z/a/b +
 * ShortConv1d + SiLU + Q/K L2Norm + GDN Recurrence [chunkwise WY for M >= 192,
 * exact serial for M < 192] + GatedRMSNorm + SingleQ8 + ssm_out) into ONE resident
 * cooperative sm_86 Tensor-Core (`mma.sync.m16n8k32` + `cp.async`) megakernel launch!
 *
 * Covers all 9 Unsloth QFN dense codebook pairs via dedicated zero-spill specializations
 * plus a guarded `GeneralCompat` entry covering all 19 NativeQuantised codebooks.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.h"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDNQSACore.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCUp.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillImma128.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill_gdn
{
    using retained_prefill::PrefillImmaShared;
    using retained_prefill::PrefillTwoTermImmaShared;

    namespace detail
    {
        /** @brief Phase-overlaid shared memory (<= 28 KB -> 3 CTAs/SM = 246 CTAs on RTX 3090). */
        union PrefillGDNShared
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
                alignas(16) float g_cum[64];       //    256 B
                alignas(16) float beta[64];        //    256 B
                alignas(16) float b_exp[64];       //    256 B
                union
                {
                    alignas(16) float mat[64][65]; // 16,640 B (M / L_inv for 64x64 WY chunk)
                    alignas(16) float sb32[32][65];//  8,320 B (32-col overlay after L_inv cached in regs!)
                    struct
                    {
                        alignas(16) float sq[2][64][16]; // 8,192 B (Double-buffered TF32 Q*K^T + K*K^T!)
                        alignas(16) float sk[2][64][16]; // 8,192 B
                    } qk;                                // 16,384 B (<= 16,640 B!)
                } u;                               // 16,640 B
                int ctx[8];                        //     32 B (loop state in SMEM -> 0 live regs across phases!)
            } wy;                                  // 17,440 B (<= 23,552 B -> 2 CTAs/SM in 48 KB SMEM!)
            struct
            {
                alignas(16) float q_buf[128];
                alignas(16) float k_buf[128];
                alignas(16) float u_chunk[64][16]; // 4,096 B (64 tokens x 16 V rows)
                alignas(16) float g_cum[64];       //   256 B
                alignas(16) float dec_end[64];     //   256 B (precomputed expf(g_end - g_cum[i]))
                alignas(16) float warp_sums[8];
            } rec;
            struct
            {
                union
                {
                    struct
                    {
                        alignas(16) float sw[2][64][16]; // 8,192 B (Double-buffered cp.async Step 1+2a!)
                        alignas(16) float sq[2][64][16]; // 8,192 B (u_eff is DEAD during Step 1+2a!)
                        alignas(16) float ss[2][32][16]; // 4,096 B
                    } fused2;                            // 20,480 B
                    struct
                    {
                        alignas(16) float u_eff[64][36]; //  9,216 B (64 tokens x 32 V-rows, stride 36 bank-conflict-free)
                        union
                        {
                            struct
                            {
                                alignas(16) float sa[2][64][16]; // 8,192 B (Double-buffered cp.async Step 2b!)
                                alignas(16) float sb[2][32][16]; // 4,096 B
                            } ab2;                               // 12,288 B -> 9,216 + 12,288 = 21,504 B!
                            struct
                            {
                                alignas(16) float sb[32][16];  // 2,048 B (Fused TF32 Step 3: U_eff*dec_end once for 128 K!)
                                alignas(16) float sk[128][16]; // 8,192 B (K[0..127] both halves in 1 pass!)
                            } st3;                             // 10,240 B (direct MMA s_reg kills ds_tmp!)
                        } work;
                    } post;                                    // 21,504 B
                } mem;                                         // 21,504 B
                alignas(16) float g_cum[64];           //    256 B
                alignas(16) float dec_end[64];         //    256 B
                alignas(16) float eg[64];              //    256 B
                int ctx[8];                            //     32 B (loop state in SMEM -> 0 live regs across phases!)
            } wy_tc;                                   // 22,304 B (<= 23,552 B -> 2 CTAs/SM!)
            struct
            {
                alignas(16) float x[8][64];          //  2,048 B (8 rows x 64 K coalesced staging)
                union
                {
                    alignas(16) float w[64][65];     // 16,640 B (up to 64 cols x 64 K, stride-65 0 bank conflict)
                    alignas(16) float red[8][64][4]; //  8,192 B (epilogue 4-way K-lane reduction)
                } u;
            } ab_work;                               // 18,688 B (<= 23,552 B)
            alignas(16) float s_stage[128][17];    // 8,704 B (coalesced KeyMajor <-> register transpose)
        };
        static_assert(sizeof(PrefillGDNShared) <= 23552u,
            "PrefillGDNShared must fit 2 CTAs/SM in 48 KB SMEM on sm_86");

        __device__ __forceinline__ void loadGDNStateSlice32MMA(
            const float *__restrict__ S_head,
            GDNRecurrenceStateLayout layout,
            int v_base,
            bool is16,
            int tid,
            int warp,
            int lane,
            float (&s_k64)[64][36],
            float (&s_reg0)[2][4],
            float (&s_reg1)[2][4])
        {
            const int wm32 = (warp >> 2) * 16;
            const int wn64 = (warp & 3) * 16;
            const int group_id = lane >> 2;
            const int tid_in_group = lane & 3;
            const int v0 = wm32 + group_id;
            const int v1 = v0 + 8;
            if (layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
            {
                const int v_sub = (tid & 7) * 4;
                const int k_sub = tid >> 3; // 0..31
                auto load_half = [&](int khalf, float (&dst)[2][4]) __attribute__((always_inline)) {
                    __syncthreads();
                    if (!is16 || v_sub < 16)
                    {
                        const float4 f0 = *reinterpret_cast<const float4 *>(
                            S_head + static_cast<std::size_t>(khalf * 64 + k_sub) * 128u + v_base + v_sub);
                        const float4 f1 = *reinterpret_cast<const float4 *>(
                            S_head + static_cast<std::size_t>(khalf * 64 + k_sub + 32) * 128u + v_base + v_sub);
                        *reinterpret_cast<float4 *>(&s_k64[k_sub][v_sub]) = f0;
                        *reinterpret_cast<float4 *>(&s_k64[k_sub + 32][v_sub]) = f1;
                    }
                    __syncthreads();
                    if (!is16 || wm32 == 0)
                    {
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni)
                        {
                            const int kc = wn64 + ni * 8 + tid_in_group * 2;
                            dst[ni][0] = s_k64[kc + 0][v0]; dst[ni][1] = s_k64[kc + 1][v0];
                            dst[ni][2] = s_k64[kc + 0][v1]; dst[ni][3] = s_k64[kc + 1][v1];
                        }
                    }
                };
                load_half(0, s_reg0);
                load_half(1, s_reg1);
                __syncthreads();
            }
            else if (!is16 || wm32 == 0)
            {
#pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                {
                    const int kc = wn64 + ni * 8 + tid_in_group * 2;
                    const float2 a0 = *reinterpret_cast<const float2 *>(S_head + static_cast<std::size_t>(v_base + v0) * 128u + kc);
                    const float2 a1 = *reinterpret_cast<const float2 *>(S_head + static_cast<std::size_t>(v_base + v1) * 128u + kc);
                    s_reg0[ni][0] = a0.x; s_reg0[ni][1] = a0.y; s_reg0[ni][2] = a1.x; s_reg0[ni][3] = a1.y;
                    const float2 b0 = *reinterpret_cast<const float2 *>(S_head + static_cast<std::size_t>(v_base + v0) * 128u + 64 + kc);
                    const float2 b1 = *reinterpret_cast<const float2 *>(S_head + static_cast<std::size_t>(v_base + v1) * 128u + 64 + kc);
                    s_reg1[ni][0] = b0.x; s_reg1[ni][1] = b0.y; s_reg1[ni][2] = b1.x; s_reg1[ni][3] = b1.y;
                }
            }
        }

        __device__ __forceinline__ void storeGDNStateSlice32MMA(
            float *__restrict__ S_head,
            GDNRecurrenceStateLayout layout,
            int v_base,
            bool is16,
            int tid,
            int warp,
            int lane,
            float (&s_k64)[64][36],
            const float (&s_reg0)[2][4],
            const float (&s_reg1)[2][4])
        {
            const int wm32 = (warp >> 2) * 16;
            const int wn64 = (warp & 3) * 16;
            const int group_id = lane >> 2;
            const int tid_in_group = lane & 3;
            const int v0 = wm32 + group_id;
            const int v1 = v0 + 8;
            if (layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
            {
                const int v_sub = (tid & 7) * 4;
                const int k_sub = tid >> 3;
                auto store_half = [&](int khalf, const float (&src)[2][4]) __attribute__((always_inline)) {
                    __syncthreads();
                    if (!is16 || wm32 == 0)
                    {
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni)
                        {
                            const int kc = wn64 + ni * 8 + tid_in_group * 2;
                            s_k64[kc + 0][v0] = src[ni][0]; s_k64[kc + 1][v0] = src[ni][1];
                            s_k64[kc + 0][v1] = src[ni][2]; s_k64[kc + 1][v1] = src[ni][3];
                        }
                    }
                    __syncthreads();
                    if (!is16 || v_sub < 16)
                    {
                        *reinterpret_cast<float4 *>(
                            S_head + static_cast<std::size_t>(khalf * 64 + k_sub) * 128u + v_base + v_sub) =
                            *reinterpret_cast<const float4 *>(&s_k64[k_sub][v_sub]);
                        *reinterpret_cast<float4 *>(
                            S_head + static_cast<std::size_t>(khalf * 64 + k_sub + 32) * 128u + v_base + v_sub) =
                            *reinterpret_cast<const float4 *>(&s_k64[k_sub + 32][v_sub]);
                    }
                };
                store_half(0, s_reg0);
                store_half(1, s_reg1);
                __syncthreads();
            }
            else if (!is16 || wm32 == 0)
            {
#pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                {
                    const int kc = wn64 + ni * 8 + tid_in_group * 2;
                    *reinterpret_cast<float2 *>(S_head + static_cast<std::size_t>(v_base + v0) * 128u + kc)      = make_float2(s_reg0[ni][0], s_reg0[ni][1]);
                    *reinterpret_cast<float2 *>(S_head + static_cast<std::size_t>(v_base + v1) * 128u + kc)      = make_float2(s_reg0[ni][2], s_reg0[ni][3]);
                    *reinterpret_cast<float2 *>(S_head + static_cast<std::size_t>(v_base + v0) * 128u + 64 + kc) = make_float2(s_reg1[ni][0], s_reg1[ni][1]);
                    *reinterpret_cast<float2 *>(S_head + static_cast<std::size_t>(v_base + v1) * 128u + 64 + kc) = make_float2(s_reg1[ni][2], s_reg1[ni][3]);
                }
            }
        }

        __device__ __forceinline__ void loadGDNStateSlice(
            const float *__restrict__ S_head,
            GDNRecurrenceStateLayout layout,
            int sl,
            int tid,
            int warp,
            int lane,
            float (&s_stage)[128][17],
            float4 &sv0,
            float4 &sv1)
        {
            const int vi0 = sl * 16 + warp * 2;
            const int vi1 = vi0 + 1;
            if (layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
            {
                __syncthreads();
                for (int idx = tid; idx < 128 * 16; idx += 256)
                {
                    const int k_idx = idx >> 4;
                    const int v_sub = idx & 15;
                    s_stage[k_idx][v_sub] = S_head[static_cast<std::size_t>(k_idx) * 128u + sl * 16 + v_sub];
                }
                __syncthreads();
                const int v0 = warp * 2;
                const int v1 = v0 + 1;
                const int k0 = lane * 4;
                sv0 = make_float4(s_stage[k0 + 0][v0], s_stage[k0 + 1][v0],
                                  s_stage[k0 + 2][v0], s_stage[k0 + 3][v0]);
                sv1 = make_float4(s_stage[k0 + 0][v1], s_stage[k0 + 1][v1],
                                  s_stage[k0 + 2][v1], s_stage[k0 + 3][v1]);
                __syncthreads();
            }
            else
            {
                sv0 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4);
                sv1 = *reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4);
            }
        }

        __device__ __forceinline__ void storeGDNStateSlice(
            float *__restrict__ S_head,
            GDNRecurrenceStateLayout layout,
            int sl,
            int tid,
            int warp,
            int lane,
            float (&s_stage)[128][17],
            float4 sv0,
            float4 sv1)
        {
            const int vi0 = sl * 16 + warp * 2;
            const int vi1 = vi0 + 1;
            if (layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
            {
                __syncthreads();
                const int v0 = warp * 2;
                const int v1 = v0 + 1;
                const int k0 = lane * 4;
                s_stage[k0 + 0][v0] = sv0.x;
                s_stage[k0 + 1][v0] = sv0.y;
                s_stage[k0 + 2][v0] = sv0.z;
                s_stage[k0 + 3][v0] = sv0.w;
                s_stage[k0 + 0][v1] = sv1.x;
                s_stage[k0 + 1][v1] = sv1.y;
                s_stage[k0 + 2][v1] = sv1.z;
                s_stage[k0 + 3][v1] = sv1.w;
                __syncthreads();
                for (int idx = tid; idx < 128 * 16; idx += 256)
                {
                    const int k_idx = idx >> 4;
                    const int v_sub = idx & 15;
                    S_head[static_cast<std::size_t>(k_idx) * 128u + sl * 16 + v_sub] = s_stage[k_idx][v_sub];
                }
                __syncthreads();
            }
            else
            {
                *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi0) * 128u + lane * 4) = sv0;
                *reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(vi1) * 128u + lane * 4) = sv1;
            }
        }

        __device__ __forceinline__ int gdnShortConvChunkLen(int live_rows, int n_qkv, int num_ctas)
        {
            if (live_rows < 3)
                return live_rows;
            const int n_ch_blocks = max(1, (n_qkv + 255) / 256);
            const int max_tchunks = max(1, num_ctas / n_ch_blocks);
            return max(1, (live_rows + max_tchunks - 1) / max_tchunks);
        }

        /** @brief Phase 5a: Time-chunked causal ShortConv1d (k=4) + SiLU + optional fused Q/K L2Norm (0 extra global reads!). */
        __device__ __forceinline__ void phase5ShortConvAndNorm(
            const PrefillGDNInvocation &inv,
            float *s_red16,
            int live_rows,
            float *__restrict__ q_norm_out,
            float *__restrict__ k_norm_out,
            int cta_id,
            int num_ctas,
            bool fuse_qk_norm)
        {
            constexpr float kQueryScale = 0x1.6a09e6p-4f; // Exact 1/sqrt(128)
            const int n_qkv = inv.w_qkv.n;
            const int n_k = inv.n_k_heads;
            const int key_span = n_k * 128;
            const int qk_end = 2 * key_span;
            const int tid = retained_prefill::localTid();
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int n_ch_blocks = (n_qkv + 255) / 256;
            const int chunk_len = gdnShortConvChunkLen(live_rows, n_qkv, num_ctas);
            const int n_tchunks = (live_rows + chunk_len - 1) / chunk_len;
            // Load-balanced QK/V wave split reusing the single compact loop body (0 .text bloat, 0-ULP!):
            // - n_qkv=5120, key_span=1024 (QFN): 80 QK (10*8) + 84 V (7*12) = 164 CTAs (or 112+48=160)
            // - n_qkv=4096, key_span=1024 (Qwen4-35B TP=2): 96 QK (12*8) + 64 V (8*8) = 160 CTAs
            // - n_qkv=8192, key_span=2048 (Qwen4-35B TP=1): 96 QK (6*16) + 64 V (4*16) = 160 CTAs
            const bool split_80_84 = fuse_qk_norm && inv.use_qk_l2norm && (live_rows >= 128) &&
                (n_qkv == 5120) && (key_span == 1024) && (num_ctas >= 164);
            const bool split_112_48 = !split_80_84 && fuse_qk_norm && inv.use_qk_l2norm && (live_rows >= 128) &&
                (n_qkv == 5120) && (key_span == 1024) && (num_ctas >= 160);
            const bool split_q4_96_64 = fuse_qk_norm && inv.use_qk_l2norm && (live_rows >= 128) &&
                (((n_qkv == 4096) && (key_span == 1024)) || ((n_qkv == 8192) && (key_span == 2048))) &&
                (num_ctas >= 160);
            const int total_tasks = split_80_84 ? 164
                : ((split_112_48 || split_q4_96_64) ? 160 : (n_tchunks * n_ch_blocks));

            for (int task = cta_id; task < total_tasks; task += num_ctas)
            {
                int cb, t0, t1;
                if (split_80_84 || split_112_48 || split_q4_96_64)
                {
                    const int qk_tasks = split_80_84 ? 80 : (split_112_48 ? 112 : 96);
                    if (task < qk_tasks)
                    {
                        const int qk_cbs = qk_end >> 8;
                        const int tc = task / qk_cbs;
                        cb = task - tc * qk_cbs;
                        const int qk_chunks = qk_tasks / qk_cbs;
                        const int cl = (live_rows + qk_chunks - 1) / qk_chunks;
                        t0 = tc * cl;
                        t1 = min(live_rows, t0 + cl);
                    }
                    else
                    {
                        const int qk_cbs = qk_end >> 8;
                        const int v_cbs = n_ch_blocks - qk_cbs;
                        const int vt = task - qk_tasks;
                        const int tc = vt / v_cbs;
                        cb = qk_cbs + (vt - tc * v_cbs);
                        const int v_chunks = (total_tasks - qk_tasks) / v_cbs;
                        const int cl = (live_rows + v_chunks - 1) / v_chunks;
                        t0 = tc * cl;
                        t1 = min(live_rows, t0 + cl);
                    }
                    if (t0 >= t1) continue;
                }
                else
                {
                    const int tc = task / n_ch_blocks;
                    cb = task - tc * n_ch_blocks;
                    t0 = tc * chunk_len;
                    t1 = min(live_rows, t0 + chunk_len);
                }
                const int ch = cb * 256 + tid;
                const bool valid_ch = (ch < n_qkv);
                const bool block_is_qk = fuse_qk_norm && ((cb * 256) < qk_end);
                float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f, bias = 0.0f;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                float *cs = nullptr;
                if (valid_ch)
                {
                    const float *cw = inv.conv_weight + static_cast<std::size_t>(ch) * 4u;
                    w0 = __ldg(cw + 0); w1 = __ldg(cw + 1); w2 = __ldg(cw + 2); w3 = __ldg(cw + 3);
                    bias = inv.conv_bias ? __ldg(inv.conv_bias + ch) : 0.0f;
                    cs = inv.convStatePtr() + static_cast<std::size_t>(ch) * 3u;
                    if (t0 == 0)
                    {
                        s0 = cs[0]; s1 = cs[1]; s2 = cs[2];
                    }
                    else
                    {
                        // Coherent direct reads (never __ldg): qkv_out was written in Phase 4 of this kernel!
                        s0 = (t0 >= 3) ? inv.qkv_out[static_cast<std::size_t>(t0 - 3) * n_qkv + ch] : cs[t0];
                        s1 = (t0 >= 2) ? inv.qkv_out[static_cast<std::size_t>(t0 - 2) * n_qkv + ch] : cs[t0 + 1];
                        s2 = inv.qkv_out[static_cast<std::size_t>(t0 - 1) * n_qkv + ch];
                    }
                }

                const bool stream_qkv = (live_rows > 128);
                auto ld_x = [&](int t) __attribute__((always_inline)) -> float {
                    const float *p = inv.qkv_out + static_cast<std::size_t>(t) * n_qkv + ch;
                    return stream_qkv ? retained_prefill::ldcs_f32(p) : *p;
                };

                if (block_is_qk)
                {
                    // CTA-uniform Q/K block: 2 complete 128-dim heads (warps 0..3 and warps 4..7)!
                    // 4-row lookahead + 4-row batched L2-norm cuts barriers 4x (`64 -> 16`) & hides GDDR6X latency (0-ULP)!
                    const bool is_q = (ch < key_span);
                    const int kh = is_q ? (ch >> 7) : ((ch - key_span) >> 7);
                    const int d = ch & 127;
                    const int wb = (tid >> 7) * 4;
                    float *qk_dst = is_q ? q_norm_out : k_norm_out;
                    const bool do_l2 = inv.use_qk_l2norm;
                    auto *s_red = reinterpret_cast<float (*)[8]>(s_red16); // 4 rows x 8 warps = 32 floats <= norm_256[256]
                    int t = t0;
#pragma unroll 1
                    for (; t + 3 < t1; t += 4)
                    {
                        const float x0 = ld_x(t + 0);
                        const float x1 = ld_x(t + 1);
                        const float x2 = ld_x(t + 2);
                        const float x3 = ld_x(t + 3);
                        float sv[4];
                        {
                            const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x0, w3, bias))));
                            sv[0] = y / (1.0f + expf(-y));
                            s0 = s1; s1 = s2; s2 = x0;
                        }
                        {
                            const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x1, w3, bias))));
                            sv[1] = y / (1.0f + expf(-y));
                            s0 = s1; s1 = s2; s2 = x1;
                        }
                        {
                            const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x2, w3, bias))));
                            sv[2] = y / (1.0f + expf(-y));
                            s0 = s1; s1 = s2; s2 = x2;
                        }
                        {
                            const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x3, w3, bias))));
                            sv[3] = y / (1.0f + expf(-y));
                            s0 = s1; s1 = s2; s2 = x3;
                        }
                        if (do_l2)
                        {
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                float sq = sv[r] * sv[r];
#pragma unroll
                                for (int m = 16; m > 0; m >>= 1)
                                    sq += retained_prefill::ptxShflBflyF32(sq, m);
                                if (lane == 0)
                                    s_red[r][warp] = sq;
                            }
                            if (wb == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
                            else         asm volatile("bar.sync 2, 128;" ::: "memory");
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                const float h_sq = (s_red[r][wb + 0] + s_red[r][wb + 1]) +
                                                   (s_red[r][wb + 2] + s_red[r][wb + 3]);
                                const float sc = is_q ? (kQueryScale / sqrtf(h_sq + 1e-6f)) : (1.0f / sqrtf(h_sq + 1e-6f));
                                float *dp = qk_dst + (static_cast<std::size_t>(t + r) * n_k + kh) * 128u + d;
                                if (stream_qkv) retained_prefill::stcs_f32(dp, sv[r] * sc);
                                else            *dp = sv[r] * sc;
                            }
                            if (wb == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
                            else         asm volatile("bar.sync 2, 128;" ::: "memory");
                        }
                        else
                        {
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                qk_dst[(static_cast<std::size_t>(t + r) * n_k + kh) * 128u + d] =
                                    is_q ? (sv[r] * kQueryScale) : sv[r];
                            }
                        }
                    }
                    for (; t < t1; ++t)
                    {
                        const float x = ld_x(t);
                        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, bias))));
                        const float silu_y = y / (1.0f + expf(-y));
                        s0 = s1; s1 = s2; s2 = x;
                        float out_v = silu_y;
                        if (do_l2)
                        {
                            float sq = silu_y * silu_y;
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                                sq += retained_prefill::ptxShflBflyF32(sq, m);
                            if (lane == 0)
                                s_red[0][warp] = sq;
                            __syncthreads();
                            const float h_sq = (s_red[0][wb + 0] + s_red[0][wb + 1]) +
                                               (s_red[0][wb + 2] + s_red[0][wb + 3]);
                            const float sc = is_q ? (kQueryScale / sqrtf(h_sq + 1e-6f)) : (1.0f / sqrtf(h_sq + 1e-6f));
                            out_v = silu_y * sc;
                            __syncthreads();
                        }
                        else if (is_q)
                        {
                            out_v = silu_y * kQueryScale;
                        }
                        qk_dst[(static_cast<std::size_t>(t) * n_k + kh) * 128u + d] = out_v;
                    }
                }
                else if (valid_ch)
                {
                    int t = t0;
#pragma unroll 1
                    for (; t + 3 < t1; t += 4)
                    {
                        const float x0 = ld_x(t + 0);
                        const float x1 = ld_x(t + 1);
                        const float x2 = ld_x(t + 2);
                        const float x3 = ld_x(t + 3);
                        float o0, o1, o2, o3;
                        { const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x0, w3, bias)))); o0 = y / (1.0f + expf(-y)); s0 = s1; s1 = s2; s2 = x0; }
                        { const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x1, w3, bias)))); o1 = y / (1.0f + expf(-y)); s0 = s1; s1 = s2; s2 = x1; }
                        { const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x2, w3, bias)))); o2 = y / (1.0f + expf(-y)); s0 = s1; s1 = s2; s2 = x2; }
                        { const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x3, w3, bias)))); o3 = y / (1.0f + expf(-y)); s0 = s1; s1 = s2; s2 = x3; }
                        if (stream_qkv)
                        {
                            retained_prefill::stcs_f32(inv.gdn_recurrence_in + static_cast<std::size_t>(t + 0) * n_qkv + ch, o0);
                            retained_prefill::stcs_f32(inv.gdn_recurrence_in + static_cast<std::size_t>(t + 1) * n_qkv + ch, o1);
                            retained_prefill::stcs_f32(inv.gdn_recurrence_in + static_cast<std::size_t>(t + 2) * n_qkv + ch, o2);
                            retained_prefill::stcs_f32(inv.gdn_recurrence_in + static_cast<std::size_t>(t + 3) * n_qkv + ch, o3);
                        }
                        else
                        {
                            inv.gdn_recurrence_in[static_cast<std::size_t>(t + 0) * n_qkv + ch] = o0;
                            inv.gdn_recurrence_in[static_cast<std::size_t>(t + 1) * n_qkv + ch] = o1;
                            inv.gdn_recurrence_in[static_cast<std::size_t>(t + 2) * n_qkv + ch] = o2;
                            inv.gdn_recurrence_in[static_cast<std::size_t>(t + 3) * n_qkv + ch] = o3;
                        }
                    }
                    for (; t < t1; ++t)
                    {
                        const std::size_t idx = static_cast<std::size_t>(t) * n_qkv + ch;
                        const float x = ld_x(t);
                        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, bias))));
                        inv.gdn_recurrence_in[idx] = y / (1.0f + expf(-y));
                        s0 = s1; s1 = s2; s2 = x;
                    }
                }
                if (valid_ch && n_tchunks == 1)
                {
                    cs[0] = s0; cs[1] = s1; cs[2] = s2;
                }
            }
        }

        /** @brief Phase 5b: Compact Q/K L2Norm (1/sqrt(128) scale on Q) + race-free multi-chunk conv_state tail update. */
        __device__ __forceinline__ void phase5bQKL2Norm(
            const PrefillGDNInvocation &inv,
            int live_rows,
            float *__restrict__ q_norm_out,
            float *__restrict__ k_norm_out,
            int cta_id,
            int num_ctas)
        {
            const int n_qkv = inv.w_qkv.n;
            if (gdnShortConvChunkLen(live_rows, n_qkv, num_ctas) < live_rows)
            {
                // Multi-chunk Phase 5a deferred conv_state tail update (guaranteed live_rows >= 3, 0 race!)
                const int tid = retained_prefill::localTid();
                const int total_threads = num_ctas * 256;
                for (int ch = cta_id * 256 + tid; ch < n_qkv; ch += total_threads)
                {
                    float *cs = inv.convStatePtr() + static_cast<std::size_t>(ch) * 3u;
                    cs[0] = inv.qkv_out[static_cast<std::size_t>(live_rows - 3) * n_qkv + ch];
                    cs[1] = inv.qkv_out[static_cast<std::size_t>(live_rows - 2) * n_qkv + ch];
                    cs[2] = inv.qkv_out[static_cast<std::size_t>(live_rows - 1) * n_qkv + ch];
                }
            }
            constexpr float kQueryScale = 0x1.6a09e6p-4f; // Exact 1/sqrt(128)
            const int n_k = inv.n_k_heads;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const int total_pairs = live_rows * n_k;
            const int warp = (retained_prefill::localTid() >> 5);
            const int lane = (retained_prefill::localTid() & 31);
            const int total_warps = num_ctas * 8;

            for (int idx = cta_id * 8 + warp; idx < total_pairs; idx += total_warps)
            {
                const int t = idx / n_k;
                const int kh = idx - t * n_k;
                const float *row_in = inv.gdn_recurrence_in + static_cast<std::size_t>(t) * n_qkv;
                const float *qs = row_in + static_cast<std::size_t>(kh) * 128u;
                const float *ks = row_in + key_span + static_cast<std::size_t>(kh) * 128u;

                float qv[4], kv[4];
                float q_sq = 0.0f, k_sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int d = lane + i * 32;
                    qv[i] = qs[d];
                    kv[i] = ks[d];
                    q_sq = fmaf(qv[i], qv[i], q_sq);
                    k_sq = fmaf(kv[i], kv[i], k_sq);
                }
                if (inv.use_qk_l2norm)
                {
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        q_sq += __shfl_xor_sync(0xffffffffu, q_sq, m);
                        k_sq += __shfl_xor_sync(0xffffffffu, k_sq, m);
                    }
                    const float q_inv = kQueryScale / sqrtf(q_sq + 1e-6f);
                    const float k_inv = 1.0f / sqrtf(k_sq + 1e-6f);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        qv[i] *= q_inv;
                        kv[i] *= k_inv;
                    }
                }
                else
                {
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        qv[i] *= kQueryScale;
                }
                const std::size_t dst_off = static_cast<std::size_t>(idx) * 128u;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int d = lane + i * 32;
                    q_norm_out[dst_off + d] = qv[i];
                    k_norm_out[dst_off + d] = kv[i];
                }
            }
        }

        /** @brief Phase 6 (Short M < 192): Exact deterministic serial per-head GDN recurrence. */
        __device__ __forceinline__ void phase6SerialRecurrence(
            const PrefillGDNInvocation &inv,
            PrefillGDNShared &sh,
            int live_rows,
            const float *__restrict__ q_norm,
            const float *__restrict__ k_norm,
            int cta_id,
            int num_ctas)
        {
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_qkv = inv.w_qkv.n;
            const int n_z = n_v * 128;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            constexpr int kSlicesPerHead = 8; // 16 V rows per CTA (2 V rows per warp)
            const int total_slices = n_v * kSlicesPerHead;
            const int tid = retained_prefill::localTid();
            const int warp = tid >> 5;
            const int lane = tid & 31;

            int l_cta_id, l_num_ctas;
            asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(l_cta_id));
            asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(l_num_ctas));
            for (int slice = l_cta_id; slice < total_slices; slice += l_num_ctas)
            {
                const int h = slice / kSlicesPerHead;
                const int sl = slice - h * kSlicesPerHead;
                int kh = (h + inv.global_v_offset) % n_k;
                if (kh < 0) kh += n_k;

                const int vi0 = sl * 16 + warp * 2;
                const int vi1 = vi0 + 1;
                float *S_head = inv.recurrenceStatePtr() + static_cast<std::size_t>(h) * 128u * 128u;
                float4 sv0, sv1;
                loadGDNStateSlice(S_head, inv.state_layout, sl, tid, warp, lane, sh.s_stage, sv0, sv1);

                const float a_log_h = inv.A_log[h];
                const float dt_b_h = inv.dt_bias[h];

                for (int t = 0; t < live_rows; ++t)
                {
                    if (tid < 128)
                    {
                        const std::size_t qk_off = (static_cast<std::size_t>(t) * n_k + kh) * 128u + tid;
                        sh.rec.q_buf[tid] = q_norm[qk_off];
                        sh.rec.k_buf[tid] = k_norm[qk_off];
                    }
                    __syncthreads();

                    const float a_val = inv.a_out[static_cast<std::size_t>(t) * n_v + h] + dt_b_h;
                    const float sp = (a_val > 20.0f) ? a_val : log1pf(expf(a_val));
                    const float decay = expf(a_log_h * sp);
                    const float beta = 1.0f / (1.0f + expf(-inv.b_out[static_cast<std::size_t>(t) * n_v + h]));

                    const float4 kv4 = *reinterpret_cast<const float4 *>(sh.rec.k_buf + lane * 4);
                    const float4 qv4 = *reinterpret_cast<const float4 *>(sh.rec.q_buf + lane * 4);

                    sv0.x *= decay; sv0.y *= decay; sv0.z *= decay; sv0.w *= decay;
                    sv1.x *= decay; sv1.y *= decay; sv1.z *= decay; sv1.w *= decay;

                    float kv0 = fmaf(sv0.x, kv4.x, fmaf(sv0.y, kv4.y, fmaf(sv0.z, kv4.z, sv0.w * kv4.w)));
                    float kv1 = fmaf(sv1.x, kv4.x, fmaf(sv1.y, kv4.y, fmaf(sv1.z, kv4.z, sv1.w * kv4.w)));
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        kv0 += __shfl_xor_sync(0xffffffffu, kv0, m);
                        kv1 += __shfl_xor_sync(0xffffffffu, kv1, m);
                    }

                    const float *v_row = inv.gdn_recurrence_in + static_cast<std::size_t>(t) * n_qkv +
                                         2u * key_span + static_cast<std::size_t>(h) * 128u;
                    const float d0 = (v_row[vi0] - kv0) * beta;
                    const float d1 = (v_row[vi1] - kv1) * beta;

                    sv0.x = fmaf(kv4.x, d0, sv0.x); sv0.y = fmaf(kv4.y, d0, sv0.y);
                    sv0.z = fmaf(kv4.z, d0, sv0.z); sv0.w = fmaf(kv4.w, d0, sv0.w);
                    sv1.x = fmaf(kv4.x, d1, sv1.x); sv1.y = fmaf(kv4.y, d1, sv1.y);
                    sv1.z = fmaf(kv4.z, d1, sv1.z); sv1.w = fmaf(kv4.w, d1, sv1.w);

                    float o0 = fmaf(sv0.x, qv4.x, fmaf(sv0.y, qv4.y, fmaf(sv0.z, qv4.z, sv0.w * qv4.w)));
                    float o1 = fmaf(sv1.x, qv4.x, fmaf(sv1.y, qv4.y, fmaf(sv1.z, qv4.z, sv1.w * qv4.w)));
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                    {
                        o0 += __shfl_xor_sync(0xffffffffu, o0, m);
                        o1 += __shfl_xor_sync(0xffffffffu, o1, m);
                    }
                    if (lane == 0)
                    {
                        float *out_h = inv.attn_output + static_cast<std::size_t>(t) * n_z + h * 128;
                        out_h[vi0] = o0;
                        out_h[vi1] = o1;
                    }
                    __syncthreads();
                }

                storeGDNStateSlice(S_head, inv.state_layout, sl, tid, warp, lane, sh.s_stage, sv0, sv1);
            }
        }

        /**
         * @brief Fused 1-pass coalesced FP32/FP16/BF16 Alpha+Beta projection (`N <= 32` each).
         *
         * Stages 8 rows of `mixed_out` and all `2*N <= 64` weight rows via 100% coalesced `float4`/`uint2`
         * loads along K into stride-65 zero-bank-conflict SMEM (`18,688 B <= 23,552 B`), preserving exact
         * 4-lane interleaved `fmaf` + `__fadd_rn` reduction order (`~15 us` vs `272.8 us`, 100% hidden behind Z!).
         */
        __device__ __forceinline__ void gdn_cp_async_ca_16_zfill_128(void *dst, const void *src, int src_bytes)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
            asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                         :: "r"(smem), "l"(src), "r"(src_bytes));
#else
            (void)dst; (void)src; (void)src_bytes;
#endif
        }

        __device__ __forceinline__ void phase4FusedAlphaBeta(
            PrefillGDNShared &sh,
            const float *__restrict__ x,
            const PrefillMatrixOperand &w_a,
            const PrefillMatrixOperand &w_b,
            float *__restrict__ out_a,
            float *__restrict__ out_b,
            int M,
            int N,
            int K,
            int cta_id,
            int num_ctas)
        {
            const int tid = retained_prefill::localTid();
            const int col = tid & 63;
            const int kl  = tid >> 6;
            const int n2  = 2 * N;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            // 2-stage double-buffered cp.async.ca BF16/FP16 fast path (`-37 us/L` @ M=512, 0-ULP bit-identical!):
            // L1-cached weight/activation staging + 16B-aligned padded s_w16[2][64][72] (0 SMEM bank conflicts!) +
            // wave-aware BM=4 vs BM=8 (`(M+3)/4 <= num_ctas` -> 1 exact wave on Wave-3 free CTAs!).
            const bool both_16b =
                ((w_a.encoding == WeightEncoding::BF16 && w_b.encoding == WeightEncoding::BF16) ||
                 (w_a.encoding == WeightEncoding::FP16 && w_b.encoding == WeightEncoding::FP16)) &&
                (N <= 32) && ((K & 63) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(w_a.floating_weights) & 15u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(w_b.floating_weights) & 15u) == 0u);
            if (both_16b)
            {
                static_assert(sizeof(PrefillGDNShared) >= 22528u,
                    "2-stage cp.async.ca AlphaBeta V3 requires >= 22,528 B overlaid SMEM");
                using namespace ::llaminar2::cuda::prefill;
                const bool is_bf16 = (w_a.encoding == WeightEncoding::BF16);
                const auto *wa16 = static_cast<const uint16_t *>(w_a.floating_weights);
                const auto *wb16 = static_cast<const uint16_t *>(w_b.floating_weights);
                auto *raw = reinterpret_cast<uint8_t *>(&sh);
                auto *s_x   = reinterpret_cast<float    (*)[8][64]>(raw);            //  4,096 B [0..4096)
                auto *s_w16 = reinterpret_cast<uint16_t (*)[64][72]>(raw + 4096u);   // 18,432 B [4096..22528), 144B/row = 16B-aligned + 0 bank conflicts!
                auto *s_red = reinterpret_cast<float    (*)[64][4]>(raw);            //  8,192 B epilogue overlay

                const bool use_bm4 = (((M + 3) >> 2) <= num_ctas) && (M > 4);
                const int bm = use_bm4 ? 4 : 8;
                const int tiles_m = (M + bm - 1) / bm;
                const int n_k64 = K >> 6;
                const int xr_ld = tid >> 4;
                const int xc_ld = (tid & 15) * 4;
                const int wc_ld = tid >> 3;   // 0..31 (2 passes cover 64 cols)
                const int wk_ld = (tid & 7) * 8;

                auto issue_stage = [&](int stg, int rb, int k0) __attribute__((always_inline)) {
                    if (tid < bm * 16)
                    {
                        const int gr = rb + xr_ld;
                        const bool vr = (gr < M);
                        gdn_cp_async_ca_16_zfill_128(
                            &s_x[stg][xr_ld][xc_ld],
                            vr ? (x + static_cast<std::size_t>(gr) * K + k0 + xc_ld) : x,
                            vr ? 16 : 0);
                    }
#pragma unroll
                    for (int p = 0; p < 2; ++p)
                    {
                        const int c = p * 32 + wc_ld;
                        if (c < n2)
                        {
                            const bool is_b = (c >= N);
                            const int ce = is_b ? (c - N) : c;
                            const uint16_t *wp = is_b ? wb16 : wa16;
                            gdn_cp_async_ca_16_zfill_128(
                                &s_w16[stg][c][wk_ld],
                                wp + static_cast<std::size_t>(ce) * K + k0 + wk_ld, 16);
                        }
                    }
                    cp_async_commit();
                };

#pragma unroll 1
                for (int tm = cta_id; tm < tiles_m; tm += num_ctas)
                {
                    const int rb = tm * bm;
                    float acc[8] = {};
                    issue_stage(0, rb, 0);
                    cp_async_wait<0>();
                    __syncthreads();
#pragma unroll 1
                    for (int ki = 0; ki < n_k64; ++ki)
                    {
                        const int cur = ki & 1;
                        if (ki + 1 < n_k64)
                            issue_stage(cur ^ 1, rb, (ki + 1) * 64);
                        if (col < n2)
                        {
#pragma unroll
                            for (int kk = kl; kk < 16; kk += 4)
                            {
                                const int kc = kk * 4;
                                const uint2 w2u = *reinterpret_cast<const uint2 *>(&s_w16[cur][col][kc]);
                                float wx, wy, wz, ww;
                                if (is_bf16)
                                {
                                    wx = __uint_as_float((w2u.x & 0xffffu) << 16);
                                    wy = __uint_as_float(w2u.x & 0xffff0000u);
                                    wz = __uint_as_float((w2u.y & 0xffffu) << 16);
                                    ww = __uint_as_float(w2u.y & 0xffff0000u);
                                }
                                else
                                {
                                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&w2u.x));
                                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2 *>(&w2u.y));
                                    wx = f01.x; wy = f01.y; wz = f23.x; ww = f23.y;
                                }
                                if (use_bm4)
                                {
#pragma unroll
                                    for (int r = 0; r < 4; ++r)
                                    {
                                        const float4 xv = *reinterpret_cast<const float4 *>(&s_x[cur][r][kc]);
                                        acc[r] = fmaf(xv.x, wx, fmaf(xv.y, wy, fmaf(xv.z, wz, fmaf(xv.w, ww, acc[r]))));
                                    }
                                }
                                else
                                {
#pragma unroll
                                    for (int r = 0; r < 8; ++r)
                                    {
                                        const float4 xv = *reinterpret_cast<const float4 *>(&s_x[cur][r][kc]);
                                        acc[r] = fmaf(xv.x, wx, fmaf(xv.y, wy, fmaf(xv.z, wz, fmaf(xv.w, ww, acc[r]))));
                                    }
                                }
                            }
                        }
                        if (ki + 1 < n_k64)
                        {
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                    if (col < n2)
                    {
                        if (use_bm4)
                        {
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                                s_red[r][col][kl] = acc[r];
                        }
                        else
                        {
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                                s_red[r][col][kl] = acc[r];
                        }
                    }
                    __syncthreads();
                    const int wr_base = tid >> 6;
                    const int wc = tid & 63;
                    const int n_h = use_bm4 ? 1 : 2;
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        if (h < n_h)
                        {
                            const int wr = wr_base + h * 4;
                            const int gr = rb + wr;
                            if (gr < M && wc < n2)
                            {
                                const float sum = __fadd_rn(
                                    __fadd_rn(s_red[wr][wc][0], s_red[wr][wc][1]),
                                    __fadd_rn(s_red[wr][wc][2], s_red[wr][wc][3]));
                                if (wc < N) out_a[static_cast<std::size_t>(gr) * N + wc] = sum;
                                else        out_b[static_cast<std::size_t>(gr) * N + (wc - N)] = sum;
                            }
                        }
                    }
                    __syncthreads();
                }
                return;
            }
#endif

            const int c_t = tid >> 4;
            const int k_t = (tid & 15) * 4;
            const int tiles_m = (M + 7) >> 3;

#pragma unroll 1
            for (int tm = cta_id; tm < tiles_m; tm += num_ctas)
            {
                const int rb = tm * 8;
                float acc[8] = {};
#pragma unroll 1
                for (int k0 = 0; k0 < K; k0 += 64)
                {
                    if (tid < 128)
                    {
                        const int r_ld = tid >> 4;
                        const int c_ld = (tid & 15) * 4;
                        const int gr = rb + r_ld;
                        // Coherent direct read (never __ldg): x (mixed_out) was written in Phase 3b of this kernel!
                        const float4 xv = (gr < M && k0 + c_ld + 3 < K)
                            ? *reinterpret_cast<const float4 *>(x + static_cast<std::size_t>(gr) * K + k0 + c_ld)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        *reinterpret_cast<float4 *>(&sh.ab_work.x[r_ld][c_ld]) = xv;
                    }
#pragma unroll 1
                    for (int p = 0; p < n2; p += 16)
                    {
                        const int c = p + c_t;
                        if (c < n2)
                        {
                            const bool is_b_l = (c >= N);
                            const int ce = is_b_l ? (c - N) : c;
                            const void *wp_l = is_b_l ? w_b.floating_weights : w_a.floating_weights;
                            const WeightEncoding we_l = is_b_l ? w_b.encoding : w_a.encoding;
                            float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
                            if (k0 + k_t + 3 < K)
                            {
                                const std::size_t off = static_cast<std::size_t>(ce) * K + k0 + k_t;
                                if (we_l == WeightEncoding::FP32)
                                {
                                    const float4 wv = __ldg(reinterpret_cast<const float4 *>(static_cast<const float *>(wp_l) + off));
                                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                                }
                                else if (we_l == WeightEncoding::BF16)
                                {
                                    const uint2 w2u = __ldg(reinterpret_cast<const uint2 *>(static_cast<const uint16_t *>(wp_l) + off));
                                    w0 = __uint_as_float((w2u.x & 0xffffu) << 16);
                                    w1 = __uint_as_float(w2u.x & 0xffff0000u);
                                    w2 = __uint_as_float((w2u.y & 0xffffu) << 16);
                                    w3 = __uint_as_float(w2u.y & 0xffff0000u);
                                }
                                else
                                {
                                    const uint2 w2u = __ldg(reinterpret_cast<const uint2 *>(static_cast<const __half *>(wp_l) + off));
                                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2 *>(&w2u.x));
                                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2 *>(&w2u.y));
                                    w0 = f01.x; w1 = f01.y; w2 = f23.x; w3 = f23.y;
                                }
                            }
                            sh.ab_work.u.w[c][k_t + 0] = w0;
                            sh.ab_work.u.w[c][k_t + 1] = w1;
                            sh.ab_work.u.w[c][k_t + 2] = w2;
                            sh.ab_work.u.w[c][k_t + 3] = w3;
                        }
                    }
                    __syncthreads();
                    if (col < n2)
                    {
#pragma unroll
                        for (int kk = kl; kk < 16; kk += 4)
                        {
                            const int kc = kk * 4;
                            const float wx = sh.ab_work.u.w[col][kc + 0];
                            const float wy = sh.ab_work.u.w[col][kc + 1];
                            const float wz = sh.ab_work.u.w[col][kc + 2];
                            const float ww = sh.ab_work.u.w[col][kc + 3];
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                            {
                                const float4 xv = *reinterpret_cast<const float4 *>(&sh.ab_work.x[r][kc]);
                                acc[r] = fmaf(xv.x, wx, fmaf(xv.y, wy, fmaf(xv.z, wz, fmaf(xv.w, ww, acc[r]))));
                            }
                        }
                    }
                    __syncthreads();
                }
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    sh.ab_work.u.red[r][col][kl] = acc[r];
                __syncthreads();
                const int wr_base = tid >> 6;
                const int wc = tid & 63;
#pragma unroll
                for (int h = 0; h < 2; ++h)
                {
                    const int wr = wr_base + h * 4;
                    const int gr = rb + wr;
                    if (gr < M && wc < n2)
                    {
                        const float sum = __fadd_rn(
                            __fadd_rn(sh.ab_work.u.red[wr][wc][0], sh.ab_work.u.red[wr][wc][1]),
                            __fadd_rn(sh.ab_work.u.red[wr][wc][2], sh.ab_work.u.red[wr][wc][3]));
                        if (wc < N) out_a[static_cast<std::size_t>(gr) * N + wc] = sum;
                        else        out_b[static_cast<std::size_t>(gr) * N + (wc - N)] = sum;
                    }
                }
                __syncthreads();
            }
        }

        __device__ __forceinline__ void mmaTf32k8(float (&acc)[4], const uint32_t a[4], const uint32_t b[2])
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile(
                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
        }

        __device__ __forceinline__ void stTf32F4(float (*s)[16], int r, int c4, float4 v)
        {
            const int swz = ((c4 >> 2) ^ (r & 3)) << 2;
            *reinterpret_cast<float4 *>(&s[r][swz]) = v;
        }

        __device__ __forceinline__ void ldTf32A(uint32_t (&af)[4], const float (*sa)[16], int r_base, int k8, int lane)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int r = r_base + (lane & 15);
            const int k_off = k8 + ((lane >> 4) * 4);
            const int swz = ((k_off >> 2) ^ (r & 3)) << 2;
            const uint32_t ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&sa[r][swz]));
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(ptr));
#endif
        }

        __device__ __forceinline__ void ldTf32B(uint32_t (&bf)[2], const float (*sb)[16], int c_base, int k8, int lane)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int c = c_base + (lane & 7);
            const int k_off = k8 + (((lane >> 3) & 1) * 4);
            const int swz = ((k_off >> 2) ^ (c & 3)) << 2;
            const uint32_t ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&sb[c][swz]));
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                : "=r"(bf[0]), "=r"(bf[1]) : "r"(ptr));
#endif
        }

        __device__ __forceinline__ void ldTf32BColSwz(uint32_t (&bf)[2], const float (*sb)[16], int c_base, int k8, int lane)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const int c = c_base + (lane & 7);
            const int k_off = k8 + (((lane >> 3) & 1) * 4);
            const int swz = ((k_off >> 2) ^ (c & 3) ^ ((c >> 2) & 3)) << 2;
            const uint32_t ptr = static_cast<uint32_t>(__cvta_generic_to_shared(&sb[c][swz]));
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                : "=r"(bf[0]), "=r"(bf[1]) : "r"(ptr));
#endif
        }

        /** @brief Phase 6a (Long M >= 32): 3x GQA-dedup + double-buffered TF32 QK + 5-barrier Exact Block-WY (C=64). */
        __device__ __forceinline__ void phase6aWYChunkPrep(
            const PrefillGDNInvocation &inv,
            PrefillGDNShared &sh,
            const volatile std::uintptr_t &s_scratch_addr,
            int live_rows,
            int cta_id,
            int num_ctas)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            constexpr int C = 64;
            auto wy_ptr = [&](int idx) -> float * {
                return reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(s_scratch_addr) + inv.scratch_off[idx]);
            };
            const int nchunks = (live_rows + C - 1) / C;
            // Only pay the extra grid_sync + global qk/kk round-trip when V-head tasks exceed 1 resident wave!
            const bool dedup_qk =
                (inv.n_v_heads * nchunks > num_ctas) &&
                (inv.n_v_heads >= 2 * inv.n_k_heads) &&
                (inv.attn_output != nullptr) &&
                (static_cast<std::size_t>(2) * static_cast<std::size_t>(inv.n_k_heads) * static_cast<std::size_t>(nchunks) * (C * C) <=
                 static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.n_v_heads) * 128u);

            // Sub-phase 6a-0 (when GQA n_v >= 2*n_k): 128-CTA split Q*K^T & K*K^T ONCE per (kh, cid) into L2-hot attn_output!
            // Splits Q*K^T and K*K^T into 2*n_k*nchunks tasks (128 CTAs vs 64 -> 2x parallelism, 0-ULP exact!).
            if (dedup_qk)
            {
                const int nk_tasks = inv.n_k_heads * nchunks;
                const int total_0 = nk_tasks * 2;
                if (retained_prefill::localTid() == 0)
                {
                    sh.wy.ctx[0] = cta_id;
                    sh.wy.ctx[1] = total_0;
                    sh.wy.ctx[2] = nchunks;
                    sh.wy.ctx[3] = num_ctas;
                }
                __syncthreads();
                float *qk_all = inv.attn_output;
                float *kk_all = inv.attn_output + static_cast<std::size_t>(nk_tasks) * (C * C);
                const float *q_norm = wy_ptr(10);
                const float *k_norm = wy_ptr(11);
                const int n_k = inv.n_k_heads;
                int tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                const int warp = tid >> 5;
                const int lane = tid & 31;
                const int group_id = lane >> 2;
                const int tid_in_group = lane & 3;
                const int ld_r = tid >> 2;
                const int ld_c = (tid & 3) * 4;
                const int swz_ld = ((ld_c >> 2) ^ (ld_r & 3)) << 2;
                const int w_mr16   = static_cast<int>((0x33322110u >> (warp * 4)) & 3u);
                const int w_nc_st  = static_cast<int>((0x63030200u >> (warp * 4)) & 7u);
                const int w_nc_cnt = static_cast<int>((0x23333222u >> (warp * 4)) & 3u);
#pragma unroll 1
                for (;;)
                {
                    const int flat = static_cast<const volatile int *>(sh.wy.ctx)[0];
                    if (flat >= sh.wy.ctx[1])
                        break;
                    const bool is_kk = (flat >= nk_tasks);
                    const int task = is_kk ? (flat - nk_tasks) : flat;
                    const int kh = task / nchunks;
                    const int cid = task - kh * nchunks;
                    const int t0 = cid * C;
                    const int clen = min(C, live_rows - t0);
                    const bool vr = (ld_r < clen);
                    const std::size_t qk_row_off = (static_cast<std::size_t>(t0 + ld_r) * n_k + kh) * 128u + ld_c;

                    auto issue_one = [&](int stg, int d0) __attribute__((always_inline)) {
                        if (!is_kk)
                        {
                            ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                                &sh.wy.u.qk.sq[stg][ld_r][swz_ld], vr ? (q_norm + qk_row_off + d0) : q_norm, vr ? 16 : 0);
                        }
                        ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                            &sh.wy.u.qk.sk[stg][ld_r][swz_ld], vr ? (k_norm + qk_row_off + d0) : k_norm, vr ? 16 : 0);
                        ::llaminar2::cuda::prefill::cp_async_commit();
                    };

                    float acc0[4] = {}, acc1[4] = {}, acc2[4] = {};
                    issue_one(0, 0);
                    ::llaminar2::cuda::prefill::cp_async_wait<0>();
                    __syncthreads();
#pragma unroll 1
                    for (int di = 0; di < 8; ++di)
                    {
                        const int cur = di & 1;
                        if (di + 1 < 8)
                            issue_one(cur ^ 1, (di + 1) * 16);
#pragma unroll
                        for (int k8 = 0; k8 < 16; k8 += 8)
                        {
                            uint32_t a[4], kb[2];
                            if (is_kk)
                                ldTf32A(a, sh.wy.u.qk.sk[cur], w_mr16 * 16, k8, lane);
                            else
                                ldTf32A(a, sh.wy.u.qk.sq[cur], w_mr16 * 16, k8, lane);
                            ldTf32B(kb, sh.wy.u.qk.sk[cur], (w_nc_st + 0) * 8, k8, lane);
                            mmaTf32k8(acc0, a, kb);
                            ldTf32B(kb, sh.wy.u.qk.sk[cur], (w_nc_st + 1) * 8, k8, lane);
                            mmaTf32k8(acc1, a, kb);
                            if (w_nc_cnt == 3)
                            {
                                ldTf32B(kb, sh.wy.u.qk.sk[cur], (w_nc_st + 2) * 8, k8, lane);
                                mmaTf32k8(acc2, a, kb);
                            }
                        }
                        if (di + 1 < 8)
                        {
                            ::llaminar2::cuda::prefill::cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                    float *dst = (is_kk ? kk_all : qk_all) + static_cast<std::size_t>(task) * (C * C);
                    const int r0 = w_mr16 * 16 + group_id;
                    const int r1 = r0 + 8;
                    auto st_r = [&](int ni, const float (&a)[4]) __attribute__((always_inline)) {
                        const int c0 = (w_nc_st + ni) * 8 + tid_in_group * 2;
                        *reinterpret_cast<float2 *>(dst + r0 * C + c0) = make_float2(a[0], a[1]);
                        *reinterpret_cast<float2 *>(dst + r1 * C + c0) = make_float2(a[2], a[3]);
                    };
                    st_r(0, acc0);
                    st_r(1, acc1);
                    if (w_nc_cnt == 3)
                        st_r(2, acc2);
                    __syncthreads();
                    if (tid == 0)
                        sh.wy.ctx[0] = flat + sh.wy.ctx[3];
                    __syncthreads();
                }
                cooperative_groups::this_grid().sync();
            }

            if (retained_prefill::localTid() == 0)
            {
                sh.wy.ctx[0] = cta_id;             // task
                sh.wy.ctx[1] = inv.n_v_heads * nchunks; // total_tasks
                sh.wy.ctx[2] = nchunks;
                sh.wy.ctx[3] = num_ctas;
            }
            __syncthreads();

#pragma unroll 1
            for (;;)
            {
                const int task = static_cast<const volatile int *>(sh.wy.ctx)[0];
                if (task >= sh.wy.ctx[1])
                    break;
                if (retained_prefill::localTid() == 0)
                {
                    const int nc = sh.wy.ctx[2];
                    const int h = task / nc;
                    const int cid = task - h * nc;
                    const int t0 = cid * C;
                    int kh = (h + inv.global_v_offset) % inv.n_k_heads;
                    if (kh < 0) kh += inv.n_k_heads;
                    sh.wy.ctx[4] = h;
                    sh.wy.ctx[5] = cid;
                    sh.wy.ctx[6] = min(C, live_rows - t0);
                    sh.wy.ctx[7] = kh;
                }
                __syncthreads();

                // 1. Zero-CALL 2-warp parallel prefix sum for g_cum[0..63], beta[0..63], and b_exp[i] (64x parallel expf!)
                {
                    int tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                    const int h = sh.wy.ctx[4];
                    const int cid = sh.wy.ctx[5];
                    const int clen = sh.wy.ctx[6];
                    const int t0 = cid * C;
                    const int n_v = inv.n_v_heads;
                    float g_inc = 0.0f;
                    float beta_v = 0.0f;
                    if (tid < C)
                    {
                        const float a_log_h = inv.A_log[h];
                        const float dt_b_h = inv.dt_bias[h];
                        const bool v = (tid < clen);
                        const int t = t0 + tid;
                        const float x = v ? (inv.a_out[static_cast<std::size_t>(t) * n_v + h] + dt_b_h) : 0.0f;
                        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                        g_inc = v ? (a_log_h * sp) : 0.0f;
                        beta_v = v ? (1.0f / (1.0f + expf(-inv.b_out[static_cast<std::size_t>(t) * n_v + h]))) : 0.0f;
                        const int lane = tid & 31;
#pragma unroll
                        for (int off = 1; off < 32; off <<= 1)
                        {
                            float up;
                            asm volatile("shfl.sync.up.b32 %0, %1, %2, 0x0, 0xffffffff;" : "=f"(up) : "f"(g_inc), "r"(off));
                            if (lane >= off) g_inc += up;
                        }
                        if (tid == 31)
                            sh.wy.g_cum[31] = g_inc;
                    }
                    __syncthreads();
                    if (tid < C)
                    {
                        if (tid >= 32)
                            g_inc += sh.wy.g_cum[31];
                        sh.wy.g_cum[tid] = g_inc;
                        sh.wy.beta[tid] = beta_v;
                        sh.wy.b_exp[tid] = beta_v * expf(g_inc);
                        wy_ptr(12)[(static_cast<std::size_t>(h) * sh.wy.ctx[2] + cid) * C + tid] = g_inc;
                    }
                    __syncthreads();
                }

                // 2. Q*K^T (A_intra) & K*K^T (M): read L2-hot dedup buffers OR run double-buffered TF32 GEMM
                {
                    int tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    const int group_id = lane >> 2;
                    const int tid_in_group = lane & 3;
                    const int h = sh.wy.ctx[4];
                    const int cid = sh.wy.ctx[5];
                    const int clen = sh.wy.ctx[6];
                    const int kh = sh.wy.ctx[7];
                    const int nc = sh.wy.ctx[2];
                    const int w_mr16   = static_cast<int>((0x33322110u >> (warp * 4)) & 3u);
                    const int w_nc_st  = static_cast<int>((0x63030200u >> (warp * 4)) & 7u);
                    const int w_nc_cnt = static_cast<int>((0x23333222u >> (warp * 4)) & 3u);
                    float acc_qk0[4] = {}, acc_qk1[4] = {}, acc_qk2[4] = {};
                    float acc_kk0[4] = {}, acc_kk1[4] = {}, acc_kk2[4] = {};
                    const int r0 = w_mr16 * 16 + group_id;
                    const int r1 = r0 + 8;

                    if (dedup_qk)
                    {
                        const std::size_t qk_t = static_cast<std::size_t>(kh) * nc + cid;
                        const float *qk_src = inv.attn_output + qk_t * (C * C);
                        const float *kk_src = inv.attn_output + (static_cast<std::size_t>(inv.n_k_heads) * nc + qk_t) * (C * C);
                        auto ld_raw = [&](int ni, float (&aqk)[4], float (&akk)[4]) __attribute__((always_inline)) {
                            const int c0 = (w_nc_st + ni) * 8 + tid_in_group * 2;
                            // Regular coherent loads (NOT __ldg!): attn_output was written in Sub-phase 6a-0 of the same kernel!
                            const float2 q0 = *reinterpret_cast<const float2 *>(qk_src + r0 * C + c0);
                            const float2 q1 = *reinterpret_cast<const float2 *>(qk_src + r1 * C + c0);
                            const float2 k0 = *reinterpret_cast<const float2 *>(kk_src + r0 * C + c0);
                            const float2 k1 = *reinterpret_cast<const float2 *>(kk_src + r1 * C + c0);
                            aqk[0] = q0.x; aqk[1] = q0.y; aqk[2] = q1.x; aqk[3] = q1.y;
                            akk[0] = k0.x; akk[1] = k0.y; akk[2] = k1.x; akk[3] = k1.y;
                        };
                        ld_raw(0, acc_qk0, acc_kk0);
                        ld_raw(1, acc_qk1, acc_kk1);
                        if (w_nc_cnt == 3)
                            ld_raw(2, acc_qk2, acc_kk2);
                    }
                    else
                    {
                        const int ld_r = tid >> 2;
                        const int ld_c = (tid & 3) * 4;
                        const int swz_ld = ((ld_c >> 2) ^ (ld_r & 3)) << 2;
                        const int t0 = cid * C;
                        const int n_k = inv.n_k_heads;
                        const float *q_norm = wy_ptr(10);
                        const float *k_norm = wy_ptr(11);
                        const bool vr = (ld_r < clen);
                        const std::size_t qk_row_off = (static_cast<std::size_t>(t0 + ld_r) * n_k + kh) * 128u + ld_c;
                        auto issue_qk = [&](int stg, int d0) __attribute__((always_inline)) {
                            ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                                &sh.wy.u.qk.sq[stg][ld_r][swz_ld], vr ? (q_norm + qk_row_off + d0) : q_norm, vr ? 16 : 0);
                            ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                                &sh.wy.u.qk.sk[stg][ld_r][swz_ld], vr ? (k_norm + qk_row_off + d0) : k_norm, vr ? 16 : 0);
                            ::llaminar2::cuda::prefill::cp_async_commit();
                        };
                        issue_qk(0, 0);
                        ::llaminar2::cuda::prefill::cp_async_wait<0>();
                        __syncthreads();
#pragma unroll 1
                        for (int di = 0; di < 8; ++di)
                        {
                            const int cur = di & 1;
                            if (di + 1 < 8)
                                issue_qk(cur ^ 1, (di + 1) * 16);
#pragma unroll
                            for (int k8 = 0; k8 < 16; k8 += 8)
                            {
                                uint32_t qa[4], ka[4], kb[2];
                                ldTf32A(qa, sh.wy.u.qk.sq[cur], w_mr16 * 16, k8, lane);
                                ldTf32A(ka, sh.wy.u.qk.sk[cur], w_mr16 * 16, k8, lane);
                                ldTf32B(kb, sh.wy.u.qk.sk[cur], (w_nc_st + 0) * 8, k8, lane);
                                mmaTf32k8(acc_qk0, qa, kb);
                                mmaTf32k8(acc_kk0, ka, kb);
                                ldTf32B(kb, sh.wy.u.qk.sk[cur], (w_nc_st + 1) * 8, k8, lane);
                                mmaTf32k8(acc_qk1, qa, kb);
                                mmaTf32k8(acc_kk1, ka, kb);
                                if (w_nc_cnt == 3)
                                {
                                    ldTf32B(kb, sh.wy.u.qk.sk[cur], (w_nc_st + 2) * 8, k8, lane);
                                    mmaTf32k8(acc_qk2, qa, kb);
                                    mmaTf32k8(acc_kk2, ka, kb);
                                }
                            }
                            if (di + 1 < 8)
                            {
                                ::llaminar2::cuda::prefill::cp_async_wait<0>();
                                __syncthreads();
                            }
                        }
                        __syncthreads();
                    }

                    // Publish A_intra (global) and M (sh.wy.u.mat) after qk union is done!
                    float *a_dst = wy_ptr(15) + (static_cast<std::size_t>(h) * nc + cid) * (C * C);
                    const float g0 = sh.wy.g_cum[r0], g1 = sh.wy.g_cum[r1];
                    const float b0 = sh.wy.beta[r0],  b1 = sh.wy.beta[r1];
                    auto store_ni = [&](int ni, const float (&aqk)[4], const float (&akk)[4]) __attribute__((always_inline)) {
                        const int c0 = (w_nc_st + ni) * 8 + tid_in_group * 2;
                        const int c1 = c0 + 1;
                        const float gc0 = sh.wy.g_cum[c0], gc1 = sh.wy.g_cum[c1];
                        const float e00 = (r0 < clen && c0 <= r0) ? expf(g0 - gc0) : 0.0f;
                        const float e01 = (r0 < clen && c1 <= r0) ? expf(g0 - gc1) : 0.0f;
                        const float e10 = (r1 < clen && c0 <= r1) ? expf(g1 - gc0) : 0.0f;
                        const float e11 = (r1 < clen && c1 <= r1) ? expf(g1 - gc1) : 0.0f;
                        *reinterpret_cast<float2 *>(a_dst + r0 * C + c0) = make_float2(e00 * aqk[0], e01 * aqk[1]);
                        *reinterpret_cast<float2 *>(a_dst + r1 * C + c0) = make_float2(e10 * aqk[2], e11 * aqk[3]);
                        sh.wy.u.mat[r0][c0] = (r0 == c0) ? 1.0f : ((c0 < r0) ? (b0 * e00 * akk[0]) : 0.0f);
                        sh.wy.u.mat[r0][c1] = (r0 == c1) ? 1.0f : ((c1 < r0) ? (b0 * e01 * akk[1]) : 0.0f);
                        sh.wy.u.mat[r1][c0] = (r1 == c0) ? 1.0f : ((c0 < r1) ? (b1 * e10 * akk[2]) : 0.0f);
                        sh.wy.u.mat[r1][c1] = (r1 == c1) ? 1.0f : ((c1 < r1) ? (b1 * e11 * akk[3]) : 0.0f);
                    };
                    store_ni(0, acc_qk0, acc_kk0);
                    store_ni(1, acc_qk1, acc_kk1);
                    if (w_nc_cnt == 3)
                        store_ni(2, acc_qk2, acc_kk2);
                }
                __syncthreads();

                // 3. Exact 0-ULP Balanced Zero-Divergence Hierarchical Block-WY Inversion L_inv = (I + M)^{-1}
                {
                    int tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    const int blk0 = (warp & 3) * 16;
                    if (warp < 4)
                    {
#pragma unroll 1
                        for (int ii = 1; ii < 16; ++ii)
                        {
                            const int r = blk0 + ii;
                            float s = 0.0f;
                            if (lane < ii)
                            {
                                s = -sh.wy.u.mat[r][blk0 + lane];
#pragma unroll 1
                                for (int p = lane + 1; p < ii; ++p)
                                    s = fmaf(-sh.wy.u.mat[r][blk0 + p], sh.wy.u.mat[blk0 + p][blk0 + lane], s);
                            }
                            retained_prefill::ptxWarpBar4(warp);
                            if (lane < ii)
                                sh.wy.u.mat[r][blk0 + lane] = s;
                            retained_prefill::ptxWarpBar4(warp);
                        }
                    }
                    __syncthreads();
                    {
                        // Pair lr0 (lr0+1 iters) with 15-lr0 (16-lr0 iters) -> exact 17 FMAs/thread!
                        const int bidx = tid >> 7;
                        const int rem = tid & 127;
                        const int r_base = bidx ? 48 : 16;
                        const int c_base = bidx ? 32 : 0;
                        const int lr0 = rem >> 4;
                        const int lc = rem & 15;
                        const int lr1 = 15 - lr0;
                        const int r0 = r_base + lr0, r1 = r_base + lr1;
                        float t0v = 0.0f, t1v = 0.0f;
#pragma unroll 1
                        for (int p = 0; p <= lr0; ++p)
                            t0v = fmaf(-sh.wy.u.mat[r0][r_base + p], sh.wy.u.mat[r_base + p][c_base + lc], t0v);
#pragma unroll 1
                        for (int p = 0; p <= lr1; ++p)
                            t1v = fmaf(-sh.wy.u.mat[r1][r_base + p], sh.wy.u.mat[r_base + p][c_base + lc], t1v);
                        __syncthreads();
                        sh.wy.u.mat[r0][c_base + lc] = t0v;
                        sh.wy.u.mat[r1][c_base + lc] = t1v;
                        __syncthreads();
                        const int rc = rem >> 3;
                        const int ca = rem & 7;
                        const int cb = 15 - ca;
                        float la = 0.0f, lb = 0.0f;
#pragma unroll 1
                        for (int p = ca; p < 16; ++p)
                            la = fmaf(sh.wy.u.mat[r_base + rc][c_base + p], sh.wy.u.mat[c_base + p][c_base + ca], la);
#pragma unroll 1
                        for (int p = cb; p < 16; ++p)
                            lb = fmaf(sh.wy.u.mat[r_base + rc][c_base + p], sh.wy.u.mat[c_base + p][c_base + cb], lb);
                        __syncthreads();
                        sh.wy.u.mat[r_base + rc][c_base + ca] = la;
                        sh.wy.u.mat[r_base + rc][c_base + cb] = lb;
                        __syncthreads();
                    }
                    {
                        // 32x32 bottom-left: paired rows (T) and paired cols (L) -> exact 66 FMAs/thread, 0B local stack!
                        const int lr_base = tid >> 5;
                        const int lc = tid & 31;
                        auto eval_t32 = [&](int lr) __attribute__((always_inline)) -> float {
                            const int r = 32 + lr;
                            float acc = 0.0f;
#pragma unroll 1
                            for (int p = 0; p <= lr; ++p)
                                acc = fmaf(-sh.wy.u.mat[r][32 + p], sh.wy.u.mat[32 + p][lc], acc);
                            return acc;
                        };
                        const int lr0 = lr_base, lr1 = 31 - lr_base, lr2 = lr_base + 8, lr3 = 23 - lr_base;
                        const float tv0 = eval_t32(lr0);
                        const float tv1 = eval_t32(lr1);
                        const float tv2 = eval_t32(lr2);
                        const float tv3 = eval_t32(lr3);
                        __syncthreads();
                        sh.wy.u.mat[32 + lr0][lc] = tv0;
                        sh.wy.u.mat[32 + lr1][lc] = tv1;
                        sh.wy.u.mat[32 + lr2][lc] = tv2;
                        sh.wy.u.mat[32 + lr3][lc] = tv3;
                        __syncthreads();
                        const int r_grp = tid >> 4;
                        const int c_a = tid & 15;
                        const int c_b = 31 - c_a;
                        float la0 = 0.0f, la1 = 0.0f, lb0 = 0.0f, lb1 = 0.0f;
#pragma unroll 1
                        for (int p = c_a; p < 32; ++p)
                        {
                            const float dp = sh.wy.u.mat[p][c_a];
                            la0 = fmaf(sh.wy.u.mat[32 + r_grp][p], dp, la0);
                            la1 = fmaf(sh.wy.u.mat[48 + r_grp][p], dp, la1);
                        }
#pragma unroll 1
                        for (int p = c_b; p < 32; ++p)
                        {
                            const float dp = sh.wy.u.mat[p][c_b];
                            lb0 = fmaf(sh.wy.u.mat[32 + r_grp][p], dp, lb0);
                            lb1 = fmaf(sh.wy.u.mat[48 + r_grp][p], dp, lb1);
                        }
                        __syncthreads();
                        sh.wy.u.mat[32 + r_grp][c_a] = la0;
                        sh.wy.u.mat[48 + r_grp][c_a] = la1;
                        sh.wy.u.mat[32 + r_grp][c_b] = lb0;
                        sh.wy.u.mat[48 + r_grp][c_b] = lb1;
                        __syncthreads();
                    }
                }

                // 4. Register-cached L_inv + 32-col sb32 overlay on dead mat (16x less L_inv LDS, 2x fewer barriers, 0B stack!)
                {
                    int tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    const int group_id = lane >> 2;
                    const int tid_in_group = lane & 3;
                    const int wm = (warp >> 1) * 16;
                    const int wn = (warp & 1) * 16;
                    const int mr = wm + group_id;
                    const int clen = sh.wy.ctx[6];
                    const int nj = (min(clen, wm + 16) + 7) >> 3;
                    uint32_t a_cache[8][4];
#pragma unroll
                    for (int ji = 0; ji < 8; ++ji)
                    {
                        const int k0 = ji * 8 + tid_in_group;
                        const int k1 = k0 + 4;
                        if (ji < nj)
                        {
                            a_cache[ji][0] = __float_as_uint(sh.wy.u.mat[mr][k0]);
                            a_cache[ji][1] = __float_as_uint(sh.wy.u.mat[mr + 8][k0]);
                            a_cache[ji][2] = __float_as_uint(sh.wy.u.mat[mr][k1]);
                            a_cache[ji][3] = __float_as_uint(sh.wy.u.mat[mr + 8][k1]);
                        }
                        else
                        {
                            a_cache[ji][0] = 0u; a_cache[ji][1] = 0u; a_cache[ji][2] = 0u; a_cache[ji][3] = 0u;
                        }
                    }
                    __syncthreads(); // sh.wy.u.mat (16,640 B) is now DEAD -> overlay 2-stage sb2[2][32][65] (16,640 B)!
                    static_assert(sizeof(sh.wy.u.mat) >= sizeof(float) * 2u * 32u * 65u,
                        "Double-buffered sb2[2][32][65] must fit exactly inside dead mat[64][65]");
                    auto *sb2 = reinterpret_cast<float (*)[32][65]>(&sh.wy.u.mat[0][0]);

                    const int ld_r = tid >> 3;
                    const int ld_c = (tid & 7) * 4;
                    const int h = sh.wy.ctx[4];
                    const int t0 = sh.wy.ctx[5] * C;
                    const int kh = sh.wy.ctx[7];
                    const int n_k = inv.n_k_heads;
                    const int n_qkv = inv.w_qkv.n;
                    const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
                    const float *k_src_base = wy_ptr(11) + (static_cast<std::size_t>(t0) * n_k + kh) * 128u;
                    const float *v_src_base = inv.gdn_recurrence_in + static_cast<std::size_t>(t0) * n_qkv +
                                              2u * key_span + static_cast<std::size_t>(h) * 128u;
                    float *w_dst_base  = wy_ptr(13) + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                    float *u0_dst_base = wy_ptr(14) + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                    const bool vr0 = (ld_r < clen), vr1 = (ld_r + 32 < clen);
                    const float be0 = vr0 ? sh.wy.b_exp[ld_r] : 0.0f, be1 = vr1 ? sh.wy.b_exp[ld_r + 32] : 0.0f;
                    const float bt0 = vr0 ? sh.wy.beta[ld_r]  : 0.0f, bt1 = vr1 ? sh.wy.beta[ld_r + 32]  : 0.0f;

                    auto load_step = [&](int step, float4 &v0, float4 &v1) __attribute__((always_inline)) {
                        const int pass = step >> 2;
                        const int d0 = (step & 3) * 32;
                        if (pass == 0)
                        {
                            v0 = vr0 ? *reinterpret_cast<const float4 *>(k_src_base + static_cast<std::size_t>(ld_r) * n_k * 128u + d0 + ld_c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            v1 = vr1 ? *reinterpret_cast<const float4 *>(k_src_base + static_cast<std::size_t>(ld_r + 32) * n_k * 128u + d0 + ld_c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                        else
                        {
                            v0 = vr0 ? *reinterpret_cast<const float4 *>(v_src_base + static_cast<std::size_t>(ld_r) * n_qkv + d0 + ld_c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            v1 = vr1 ? *reinterpret_cast<const float4 *>(v_src_base + static_cast<std::size_t>(ld_r + 32) * n_qkv + d0 + ld_c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                    };
                    auto stage_step = [&](int stg, int step, float4 v0, float4 v1) __attribute__((always_inline)) {
                        const float sc0 = (step < 4) ? be0 : bt0;
                        const float sc1 = (step < 4) ? be1 : bt1;
                        sb2[stg][ld_c + 0][ld_r]      = v0.x * sc0; sb2[stg][ld_c + 1][ld_r]      = v0.y * sc0;
                        sb2[stg][ld_c + 2][ld_r]      = v0.z * sc0; sb2[stg][ld_c + 3][ld_r]      = v0.w * sc0;
                        sb2[stg][ld_c + 0][ld_r + 32] = v1.x * sc1; sb2[stg][ld_c + 1][ld_r + 32] = v1.y * sc1;
                        sb2[stg][ld_c + 2][ld_r + 32] = v1.z * sc1; sb2[stg][ld_c + 3][ld_r + 32] = v1.w * sc1;
                    };

                    float4 pv0, pv1;
                    load_step(0, pv0, pv1);
                    stage_step(0, 0, pv0, pv1);
                    __syncthreads();

#pragma unroll 1
                    for (int step = 0; step < 8; ++step)
                    {
                        const int cur = step & 1;
                        float4 nv0, nv1;
                        if (step + 1 < 8)
                            load_step(step + 1, nv0, nv1);

                        float acc[2][4] = {};
#pragma unroll
                        for (int ji = 0; ji < 8; ++ji)
                        {
                            if (ji < nj)
                            {
                                const int k0 = ji * 8 + tid_in_group;
                                const int k1 = k0 + 4;
#pragma unroll
                                for (int ni = 0; ni < 2; ++ni)
                                {
                                    const int nc = wn + ni * 8 + group_id;
                                    const uint32_t b[2] = {
                                        __float_as_uint(sb2[cur][nc][k0]),
                                        __float_as_uint(sb2[cur][nc][k1])
                                    };
                                    mmaTf32k8(acc[ni], a_cache[ji], b);
                                }
                            }
                        }
                        if (step + 1 < 8)
                            stage_step(cur ^ 1, step + 1, nv0, nv1);

                        float *dst_base = (step < 4) ? w_dst_base : u0_dst_base;
                        const int d0 = (step & 3) * 32;
                        const int r0 = mr, r1 = mr + 8;
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni)
                        {
                            const int c0 = d0 + wn + ni * 8 + tid_in_group * 2;
                            if (r0 < clen) *reinterpret_cast<float2 *>(dst_base + r0 * 128 + c0) = make_float2(acc[ni][0], acc[ni][1]);
                            if (r1 < clen) *reinterpret_cast<float2 *>(dst_base + r1 * 128 + c0) = make_float2(acc[ni][2], acc[ni][3]);
                        }
                        __syncthreads();
                    }
                }
                if (retained_prefill::localTid() == 0)
                    sh.wy.ctx[0] = task + sh.wy.ctx[3];
                __syncthreads();
            }
#endif
        }

        /**
         * @brief Phase 6b (Long M >= 32): Double-Buffered 1-Pass Native TF32 WY state prop + output.
         *
         * Uses 4 V-slices of 32 rows per head (96 CTAs on TP=2 -> 1 wave!), double-buffers Step 1+2a
         * (overlaying dead `u_eff`) and Step 2b `cp.async`, and keeps `S[32, 128]` directly in Step 3 MMA
         * C-fragment layout (`s_reg0[2][4]` + `s_reg1[2][4]` = 16 regs) -> eliminates `flush_ds` (-32 barriers
         * + 0 `ds_tmp` SMEM round-trip!) while remaining 0-ULP bit-identical to single-buffered WY!
         */
        __device__ __forceinline__ void phase6bWYStatePropAndOutput(
            const PrefillGDNInvocation &inv,
            PrefillGDNShared &sh,
            const volatile std::uintptr_t &s_scratch_addr,
            int live_rows,
            int cta_id,
            int num_ctas)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            constexpr int C = 64;
            constexpr int kSlicesPerHead = 4;
            auto wy_ptr = [&](int idx) -> const float * {
                return reinterpret_cast<const float *>(reinterpret_cast<const unsigned char *>(s_scratch_addr) + inv.scratch_off[idx]);
            };
            // Hybrid 16/32 V-slice SM balance (when n_v_heads*4 < num_ctas < n_v_heads*8, e.g. TP2 24h on 164 CTAs):
            // 28 dual CTAs (0..27) take 32 V-rows + 136 single CTAs take 16 V-rows -> max 48 V-rows/SM vs 64 (-14.3 us/L, 0-ULP!).
            const int total16 = inv.n_v_heads * 8;
            const bool use_hybrid = (total16 > num_ctas) && (inv.n_v_heads * kSlicesPerHead < num_ctas);
            if (retained_prefill::localTid() == 0)
            {
                if (use_hybrid)
                {
                    const int n_dual = total16 - num_ctas;
                    const int s16_beg = (cta_id < n_dual) ? (cta_id * 2) : (n_dual * 2 + (cta_id - n_dual));
                    sh.wy_tc.ctx[0] = s16_beg;
                    sh.wy_tc.ctx[1] = (cta_id < n_dual) ? 0 : 1; // is16 flag!
                    sh.wy_tc.ctx[2] = (live_rows + C - 1) / C;
                    sh.wy_tc.ctx[3] = 1;                         // 1 pass per CTA
                }
                else
                {
                    sh.wy_tc.ctx[0] = cta_id;                         // slice
                    sh.wy_tc.ctx[1] = inv.n_v_heads * kSlicesPerHead; // total_slices
                    sh.wy_tc.ctx[2] = (live_rows + C - 1) / C;        // nchunks
                    sh.wy_tc.ctx[3] = num_ctas;
                }
            }
            __syncthreads();

#pragma unroll 1
            for (;;)
            {
                if (use_hybrid)
                {
                    if (static_cast<const volatile int *>(sh.wy_tc.ctx)[3] == 0)
                        break;
                    if (retained_prefill::localTid() == 0)
                    {
                        const int s16 = sh.wy_tc.ctx[0];
                        const int h = s16 >> 3;
                        int kh = (h + inv.global_v_offset) % inv.n_k_heads;
                        if (kh < 0) kh += inv.n_k_heads;
                        sh.wy_tc.ctx[3] = 0;
                        sh.wy_tc.ctx[4] = h;
                        sh.wy_tc.ctx[5] = (s16 & 7) * 16; // v_base!
                        sh.wy_tc.ctx[6] = kh;
                        sh.wy_tc.ctx[7] = 0;
                    }
                }
                else
                {
                    const int slice = static_cast<const volatile int *>(sh.wy_tc.ctx)[0];
                    if (slice >= sh.wy_tc.ctx[1])
                        break;
                    if (retained_prefill::localTid() == 0)
                    {
                        const int h = slice / kSlicesPerHead;
                        const int sl = slice - h * kSlicesPerHead;
                        int kh = (h + inv.global_v_offset) % inv.n_k_heads;
                        if (kh < 0) kh += inv.n_k_heads;
                        sh.wy_tc.ctx[4] = h;
                        sh.wy_tc.ctx[5] = sl * 32; // v_base!
                        sh.wy_tc.ctx[6] = kh;
                        sh.wy_tc.ctx[7] = 0; // cid
                    }
                }
                __syncthreads();
                const bool is16 = use_hybrid && (sh.wy_tc.ctx[1] != 0);

                float s_reg0[2][4] = {};
                float s_reg1[2][4] = {};
                {
                    int tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                    float *S_head = inv.recurrenceStatePtr() + static_cast<std::size_t>(sh.wy_tc.ctx[4]) * 128u * 128u;
                    loadGDNStateSlice32MMA(S_head, inv.state_layout, sh.wy_tc.ctx[5], is16, tid, tid >> 5, tid & 31,
                                           sh.wy_tc.mem.post.u_eff, s_reg0, s_reg1);
                }

#pragma unroll 1
                for (;;)
                {
                    const int cid = static_cast<const volatile int *>(sh.wy_tc.ctx)[7];
                    if (cid >= sh.wy_tc.ctx[2])
                        break;
                    const int h = sh.wy_tc.ctx[4];
                    const int v_base = sh.wy_tc.ctx[5];
                    const int kh = sh.wy_tc.ctx[6];
                    const int nchunks = sh.wy_tc.ctx[2];
                    const int t0 = cid * C;
                    const int clen = min(C, live_rows - t0);
                    const int n_k = inv.n_k_heads;
                    const int n_z = inv.n_v_heads * 128;

                    {
                        int tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                        if (tid < C)
                        {
                            const float *gp = wy_ptr(12) + (static_cast<std::size_t>(h) * nchunks + cid) * C;
                            const float gc = gp[tid];
                            const float g_end = gp[clen - 1];
                            sh.wy_tc.g_cum[tid] = gc;
                            sh.wy_tc.eg[tid] = expf(gc);
                            sh.wy_tc.dec_end[tid] = (tid < clen) ? expf(g_end - gc) : 0.0f;
                        }
                        __syncthreads();
                    }

                    // 1 + 2a DOUBLE-BUFFERED FUSED TF32: U_eff = U0 - W*S^T AND Q*S^T in ONE d0=0..128 pass!
                    float acc_qs[2][4] = {};
                    {
                        int tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                        const int warp = tid >> 5;
                        const int lane = tid & 31;
                        const int group_id = lane >> 2;
                        const int tid_in_group = lane & 3;
                        const int wm64 = (warp >> 1) * 16;
                        const int wn32 = (warp & 1) * 16;
                        const int wm32 = (warp >> 2) * 16;
                        const int wn64 = (warp & 3) * 16;
                        const bool active_wn = !is16 || (wn32 == 0);
                        const int sv0  = wm32 + group_id;
                        const int sv1  = sv0 + 8;
                        const int ld_r = tid >> 2;
                        const int ld_c = (tid & 3) * 4;
                        const float *w_chunk = wy_ptr(13) + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                        const float *u0_chunk = wy_ptr(14) + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                        const float *q_norm = wy_ptr(10);
                        const int swz_ld = ((ld_c >> 2) ^ (ld_r & 3)) << 2;
                        const bool vr = (ld_r < clen);
                        const float *w_row = w_chunk + ld_r * 128 + ld_c;
                        const float *q_row = q_norm + (static_cast<std::size_t>(t0 + ld_r) * n_k + kh) * 128u + ld_c;

                        // Prefetch u0_chunk BEFORE the 8-step TF32 MMA loop so DRAM latency hides 100% behind MMA (0-ULP)!
                        const int r0 = wm64 + group_id;
                        const int r1 = r0 + 8;
                        float2 u0_r0[2] = {}, u0_r1[2] = {};
                        if (active_wn)
                        {
#pragma unroll
                            for (int ni = 0; ni < 2; ++ni)
                            {
                                const int c0 = wn32 + ni * 8 + tid_in_group * 2;
                                u0_r0[ni] = (r0 < clen)
                                    ? *reinterpret_cast<const float2 *>(u0_chunk + r0 * 128 + v_base + c0)
                                    : make_float2(0.0f, 0.0f);
                                u0_r1[ni] = (r1 < clen)
                                    ? *reinterpret_cast<const float2 *>(u0_chunk + r1 * 128 + v_base + c0)
                                    : make_float2(0.0f, 0.0f);
                            }
                        }

                        auto issue_12a = [&](int stg, int d0) __attribute__((always_inline)) {
                            ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                                &sh.wy_tc.mem.fused2.sw[stg][ld_r][swz_ld], vr ? (w_row + d0) : w_chunk, vr ? 16 : 0);
                            ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                                &sh.wy_tc.mem.fused2.sq[stg][ld_r][swz_ld], vr ? (q_row + d0) : q_norm, vr ? 16 : 0);
                            ::llaminar2::cuda::prefill::cp_async_commit();
                            if (wn64 == (d0 & 48) && (!is16 || wm32 == 0))
                            {
                                if (d0 < 64)
                                {
#pragma unroll
                                    for (int ni = 0; ni < 2; ++ni)
                                    {
                                        const int ck = ni * 8 + tid_in_group * 2;
                                        const int swz0 = (((ck >> 2) ^ (sv0 & 3)) << 2) | (ck & 2);
                                        const int swz1 = (((ck >> 2) ^ (sv1 & 3)) << 2) | (ck & 2);
                                        *reinterpret_cast<float2 *>(&sh.wy_tc.mem.fused2.ss[stg][sv0][swz0]) = make_float2(s_reg0[ni][0], s_reg0[ni][1]);
                                        *reinterpret_cast<float2 *>(&sh.wy_tc.mem.fused2.ss[stg][sv1][swz1]) = make_float2(s_reg0[ni][2], s_reg0[ni][3]);
                                    }
                                }
                                else
                                {
#pragma unroll
                                    for (int ni = 0; ni < 2; ++ni)
                                    {
                                        const int ck = ni * 8 + tid_in_group * 2;
                                        const int swz0 = (((ck >> 2) ^ (sv0 & 3)) << 2) | (ck & 2);
                                        const int swz1 = (((ck >> 2) ^ (sv1 & 3)) << 2) | (ck & 2);
                                        *reinterpret_cast<float2 *>(&sh.wy_tc.mem.fused2.ss[stg][sv0][swz0]) = make_float2(s_reg1[ni][0], s_reg1[ni][1]);
                                        *reinterpret_cast<float2 *>(&sh.wy_tc.mem.fused2.ss[stg][sv1][swz1]) = make_float2(s_reg1[ni][2], s_reg1[ni][3]);
                                    }
                                }
                            }
                        };

                        float acc_ws[2][4] = {};
                        issue_12a(0, 0);
                        ::llaminar2::cuda::prefill::cp_async_wait<0>();
                        __syncthreads();
#pragma unroll 1
                        for (int di = 0; di < 8; ++di)
                        {
                            const int cur = di & 1;
                            if (di + 1 < 8)
                                issue_12a(cur ^ 1, (di + 1) * 16);
                            if (active_wn)
                            {
#pragma unroll
                                for (int k8 = 0; k8 < 16; k8 += 8)
                                {
                                    uint32_t sb0[2], sb1[2], wa[4], qa[4];
                                    ldTf32B(sb0, sh.wy_tc.mem.fused2.ss[cur], wn32 + 0, k8, lane);
                                    ldTf32B(sb1, sh.wy_tc.mem.fused2.ss[cur], wn32 + 8, k8, lane);
                                    ldTf32A(wa, sh.wy_tc.mem.fused2.sw[cur], wm64, k8, lane);
                                    mmaTf32k8(acc_ws[0], wa, sb0);
                                    mmaTf32k8(acc_ws[1], wa, sb1);
                                    ldTf32A(qa, sh.wy_tc.mem.fused2.sq[cur], wm64, k8, lane);
                                    mmaTf32k8(acc_qs[0], qa, sb0);
                                    mmaTf32k8(acc_qs[1], qa, sb1);
                                }
                            }
                            if (di + 1 < 8)
                            {
                                ::llaminar2::cuda::prefill::cp_async_wait<0>();
                                __syncthreads();
                            }
                        }
                        __syncthreads();
                        if (active_wn)
                        {
                            const float eg0 = sh.wy_tc.eg[r0];
                            const float eg1 = sh.wy_tc.eg[r1];
#pragma unroll
                            for (int ni = 0; ni < 2; ++ni)
                            {
                                const int c0 = wn32 + ni * 8 + tid_in_group * 2;
                                *reinterpret_cast<float2 *>(&sh.wy_tc.mem.post.u_eff[r0][c0]) =
                                    (r0 < clen) ? make_float2(u0_r0[ni].x - acc_ws[ni][0], u0_r0[ni].y - acc_ws[ni][1]) : make_float2(0.0f, 0.0f);
                                *reinterpret_cast<float2 *>(&sh.wy_tc.mem.post.u_eff[r1][c0]) =
                                    (r1 < clen) ? make_float2(u0_r1[ni].x - acc_ws[ni][2], u0_r1[ni].y - acc_ws[ni][3]) : make_float2(0.0f, 0.0f);
                                acc_qs[ni][0] *= eg0; acc_qs[ni][1] *= eg0;
                                acc_qs[ni][2] *= eg1; acc_qs[ni][3] *= eg1;
                            }
                        }
                        __syncthreads();
                    }

                    // 2b. DOUBLE-BUFFERED O[64, 16|32] = exp(g_cum)*(Q*S^T) + A_intra[64, 64] * U_eff[64, 16|32]
                    {
                        int tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                        const int warp = tid >> 5;
                        const int lane = tid & 31;
                        const int group_id = lane >> 2;
                        const int tid_in_group = lane & 3;
                        const int wm64 = (warp >> 1) * 16;
                        const int wn32 = (warp & 1) * 16;
                        const bool active_wn = !is16 || (wn32 == 0);
                        const int ld_r = tid >> 2;
                        const int ld_c = (tid & 3) * 4;
                        const float *a_chunk = wy_ptr(15) + (static_cast<std::size_t>(h) * nchunks + cid) * (C * C);
                        const int u_v = tid >> 3;
                        const int u_k2 = (tid & 7) * 2;
                        const int swz_u = (((u_k2 >> 2) ^ (u_v & 3)) << 2) | (u_k2 & 3);
                        const int swz_ld = ((ld_c >> 2) ^ (ld_r & 3)) << 2;
                        const bool vr = (ld_r < clen);
                        const int n_j = (clen + 15) >> 4;

                        auto issue_2b = [&](int stg, int j0) __attribute__((always_inline)) {
                            const bool need_a = vr && (ld_r >= j0);
                            ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                                &sh.wy_tc.mem.post.work.ab2.sa[stg][ld_r][swz_ld],
                                need_a ? (a_chunk + ld_r * C + j0 + ld_c) : a_chunk, need_a ? 16 : 0);
                            ::llaminar2::cuda::prefill::cp_async_commit();
                            if (!is16 || u_v < 16)
                            {
                                sh.wy_tc.mem.post.work.ab2.sb[stg][u_v][swz_u + 0] = (j0 + u_k2 < clen)     ? sh.wy_tc.mem.post.u_eff[j0 + u_k2][u_v]     : 0.0f;
                                sh.wy_tc.mem.post.work.ab2.sb[stg][u_v][swz_u + 1] = (j0 + u_k2 + 1 < clen) ? sh.wy_tc.mem.post.u_eff[j0 + u_k2 + 1][u_v] : 0.0f;
                            }
                        };

                        issue_2b(0, 0);
                        ::llaminar2::cuda::prefill::cp_async_wait<0>();
                        __syncthreads();
#pragma unroll 1
                        for (int ji = 0; ji < n_j; ++ji)
                        {
                            const int cur = ji & 1;
                            const int j0 = ji * 16;
                            if (ji + 1 < n_j)
                                issue_2b(cur ^ 1, (ji + 1) * 16);
                            if (active_wn && j0 < wm64 + 16)
                            {
#pragma unroll
                                for (int k8 = 0; k8 < 16; k8 += 8)
                                {
                                    uint32_t af[4], bf0[2], bf1[2];
                                    ldTf32A(af, sh.wy_tc.mem.post.work.ab2.sa[cur], wm64, k8, lane);
                                    ldTf32B(bf0, sh.wy_tc.mem.post.work.ab2.sb[cur], wn32 + 0, k8, lane);
                                    ldTf32B(bf1, sh.wy_tc.mem.post.work.ab2.sb[cur], wn32 + 8, k8, lane);
                                    mmaTf32k8(acc_qs[0], af, bf0);
                                    mmaTf32k8(acc_qs[1], af, bf1);
                                }
                            }
                            if (ji + 1 < n_j)
                            {
                                ::llaminar2::cuda::prefill::cp_async_wait<0>();
                                __syncthreads();
                            }
                        }
                        __syncthreads();
                        if (active_wn)
                        {
                            const int r0 = wm64 + group_id;
                            const int r1 = r0 + 8;
                            const bool stream_o = (live_rows > 128);
                            if (r0 < clen)
                            {
                                float *o0 = inv.attn_output + static_cast<std::size_t>(t0 + r0) * n_z + h * 128 + v_base;
#pragma unroll
                                for (int ni = 0; ni < 2; ++ni)
                                {
                                    const int c0 = wn32 + ni * 8 + tid_in_group * 2;
                                    if (stream_o)
                                        retained_prefill::stcs_f2(o0 + c0, acc_qs[ni][0], acc_qs[ni][1]);
                                    else
                                        *reinterpret_cast<float2 *>(o0 + c0) = make_float2(acc_qs[ni][0], acc_qs[ni][1]);
                                }
                            }
                            if (r1 < clen)
                            {
                                float *o1 = inv.attn_output + static_cast<std::size_t>(t0 + r1) * n_z + h * 128 + v_base;
#pragma unroll
                                for (int ni = 0; ni < 2; ++ni)
                                {
                                    const int c0 = wn32 + ni * 8 + tid_in_group * 2;
                                    if (stream_o)
                                        retained_prefill::stcs_f2(o1 + c0, acc_qs[ni][2], acc_qs[ni][3]);
                                    else
                                        *reinterpret_cast<float2 *>(o1 + c0) = make_float2(acc_qs[ni][2], acc_qs[ni][3]);
                                }
                            }
                        }
                    }

                    // 3. Fused 1-pass TF32 State update DIRECTLY into register MMA layout s_reg0/s_reg1 (0 flush_ds, 0 ds_tmp!)
                    {
                        int tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                        const int warp = tid >> 5;
                        const int lane = tid & 31;
                        const int wm32 = (warp >> 2) * 16;
                        const int wn64 = (warp & 3) * 16;
                        const float chunk_dec = expf(sh.wy_tc.g_cum[clen - 1]);
                        if (!is16 || wm32 == 0)
                        {
#pragma unroll
                            for (int ni = 0; ni < 2; ++ni)
                            {
#pragma unroll
                                for (int e = 0; e < 4; ++e)
                                {
                                    s_reg0[ni][e] = __fmul_rn(s_reg0[ni][e], chunk_dec);
                                    s_reg1[ni][e] = __fmul_rn(s_reg1[ni][e], chunk_dec);
                                }
                            }
                        }
                        const int u_v = tid >> 3;
                        const int u_k2 = (tid & 7) * 2;
                        const int swz_u = (((u_k2 >> 2) ^ (u_v & 3)) << 2) | (u_k2 & 3);
                        const int j_ld = tid >> 4;
                        const int kc_ld = (tid & 15) * 4;
                        const float *k_norm = wy_ptr(11);
                        float ds0[2][4] = {};
                        float ds1[2][4] = {};
                        float4 kv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 kv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (j_ld < clen)
                        {
                            const float *ki = k_norm + (static_cast<std::size_t>(t0 + j_ld) * n_k + kh) * 128u + kc_ld;
                            kv0 = *reinterpret_cast<const float4 *>(ki);
                            kv1 = *reinterpret_cast<const float4 *>(ki + 64);
                        }
#pragma unroll 1
                        for (int j0 = 0; j0 < clen; j0 += 16)
                        {
                            if (!is16 || u_v < 16)
                            {
                                sh.wy_tc.mem.post.work.st3.sb[u_v][swz_u + 0] = (j0 + u_k2 < clen)
                                    ? (sh.wy_tc.mem.post.u_eff[j0 + u_k2][u_v] * sh.wy_tc.dec_end[j0 + u_k2]) : 0.0f;
                                sh.wy_tc.mem.post.work.st3.sb[u_v][swz_u + 1] = (j0 + u_k2 + 1 < clen)
                                    ? (sh.wy_tc.mem.post.u_eff[j0 + u_k2 + 1][u_v] * sh.wy_tc.dec_end[j0 + u_k2 + 1]) : 0.0f;
                            }

                            auto st_k = [&](int k_off, float val) __attribute__((always_inline)) {
                                const int swz_j = (((j_ld >> 2) ^ (k_off & 3) ^ ((k_off >> 2) & 3)) << 2) | (j_ld & 3);
                                sh.wy_tc.mem.post.work.st3.sk[k_off][swz_j] = val;
                            };
                            st_k(kc_ld + 0, kv0.x); st_k(kc_ld + 1, kv0.y); st_k(kc_ld + 2, kv0.z); st_k(kc_ld + 3, kv0.w);
                            st_k(64 + kc_ld + 0, kv1.x); st_k(64 + kc_ld + 1, kv1.y); st_k(64 + kc_ld + 2, kv1.z); st_k(64 + kc_ld + 3, kv1.w);
                            __syncthreads();
                            if (j0 + 16 < clen)
                            {
                                if (j0 + 16 + j_ld < clen)
                                {
                                    const float *ki = k_norm + (static_cast<std::size_t>(t0 + j0 + 16 + j_ld) * n_k + kh) * 128u + kc_ld;
                                    kv0 = *reinterpret_cast<const float4 *>(ki);
                                    kv1 = *reinterpret_cast<const float4 *>(ki + 64);
                                }
                                else
                                {
                                    kv0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    kv1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                }
                            }
                            if (!is16 || wm32 == 0)
                            {
#pragma unroll
                                for (int k8 = 0; k8 < 16; k8 += 8)
                                {
                                    uint32_t af[4];
                                    ldTf32A(af, sh.wy_tc.mem.post.work.st3.sb, wm32, k8, lane);
#pragma unroll
                                    for (int ni = 0; ni < 2; ++ni)
                                    {
                                        uint32_t bf0[2], bf1[2];
                                        ldTf32BColSwz(bf0, sh.wy_tc.mem.post.work.st3.sk, wn64 + ni * 8, k8, lane);
                                        mmaTf32k8(ds0[ni], af, bf0);
                                        ldTf32BColSwz(bf1, sh.wy_tc.mem.post.work.st3.sk, 64 + wn64 + ni * 8, k8, lane);
                                        mmaTf32k8(ds1[ni], af, bf1);
                                    }
                                }
                            }
                            __syncthreads();
                        }
                        // Exact 0-ULP register-only fold into MMA-layout s_reg0/s_reg1 (__fadd_rn prevents FMUL+FADD->FFMA fusion!)
                        if (!is16 || wm32 == 0)
                        {
#pragma unroll
                            for (int ni = 0; ni < 2; ++ni)
                            {
#pragma unroll
                                for (int e = 0; e < 4; ++e)
                                {
                                    s_reg0[ni][e] = __fadd_rn(s_reg0[ni][e], ds0[ni][e]);
                                    s_reg1[ni][e] = __fadd_rn(s_reg1[ni][e], ds1[ni][e]);
                                }
                            }
                        }
                    }
                    if (retained_prefill::localTid() == 0)
                        sh.wy_tc.ctx[7] = cid + 1;
                    __syncthreads();
                }

                {
                    int tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                    float *S_head = inv.recurrenceStatePtr() + static_cast<std::size_t>(sh.wy_tc.ctx[4]) * 128u * 128u;
                    storeGDNStateSlice32MMA(S_head, inv.state_layout, sh.wy_tc.ctx[5], is16, tid, tid >> 5, tid & 31,
                                            sh.wy_tc.mem.post.u_eff, s_reg0, s_reg1);
                }
                if (!use_hybrid)
                {
                    if (retained_prefill::localTid() == 0)
                        sh.wy_tc.ctx[0] = sh.wy_tc.ctx[0] + sh.wy_tc.ctx[3];
                    __syncthreads();
                }
            }
#endif
        }

        /** @brief Phase 6d: Fused GatedRMSNorm(attn_output, Z, gamma) + canonical SingleQ8 into scratch. */
        __device__ __forceinline__ void phase6dGatedNormQ8(
            const PrefillGDNInvocation &inv,
            int live_rows,
            int8_t *__restrict__ out_q8_codes,
            float *__restrict__ out_q8_scales,
            int16_t *__restrict__ out_q8_sums,
            int cta_id,
            int num_ctas)
        {
            const int n_v = inv.n_v_heads;
            const int n_z = n_v * 128;
            const int blocks_per_row = n_z / 32;
            const int total_heads = live_rows * n_v;
            const int warp = (retained_prefill::localTid() >> 5);
            const int lane = (retained_prefill::localTid() & 31);
            const int total_warps = num_ctas * 8;
            const bool stream_io = (live_rows > 128);

            const int idx0 = cta_id * 8 + warp;
            if (idx0 >= total_heads)
                return;
            // Register-cache gamma across all heads processed by this warp + 1-head-ahead prefetch + packed 4B Q8 stores!
            float gv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const float g = __ldg(inv.ssm_norm_gamma + i * 32 + lane);
                gv[i] = inv.ssm_norm_subtract_one ? (1.0f + g) : g;
            }
            auto load_head = [&](int idx, float (&vals)[4], float (&zs)[4]) __attribute__((always_inline)) {
                const int t = idx / n_v;
                const int h = idx - t * n_v;
                const std::size_t base = static_cast<std::size_t>(t) * n_z + h * 128;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int d = i * 32 + lane;
                    vals[i] = stream_io ? retained_prefill::ldcs_f32(inv.attn_output + base + d)
                                        : inv.attn_output[base + d];
                    zs[i]   = stream_io ? retained_prefill::ldcs_f32(inv.z_out + base + d)
                                        : inv.z_out[base + d];
                }
            };
            float vals[4], zs[4];
            load_head(idx0, vals, zs);
#pragma unroll 1
            for (int idx = idx0; idx < total_heads; idx += total_warps)
            {
                float nvals[4], nzs[4];
                const int nidx = idx + total_warps;
                if (nidx < total_heads)
                    load_head(nidx, nvals, nzs);
                const int t = idx / n_v;
                const int h = idx - t * n_v;
                const std::size_t base = static_cast<std::size_t>(t) * n_z + h * 128;
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    sq = fmaf(vals[i], vals[i], sq);
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    sq += retained_prefill::ptxShflBflyF32(sq, m);
                const float inv_rms = rsqrtf(sq / 128.0f + inv.ssm_norm_eps);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
#pragma unroll 1
#else
#pragma unroll
#endif
                for (int i = 0; i < 4; ++i)
                {
                    const int d = i * 32 + lane;
                    // Select by explicit branches so sm_90's #pragma unroll 1 keeps vals/zs/gv
                    // in registers instead of emitting a 48-byte .local frame (localSizeBytes != 0).
                    const float v = (i == 0) ? vals[0] : (i == 1) ? vals[1] : (i == 2) ? vals[2] : vals[3];
                    const float z = (i == 0) ? zs[0] : (i == 1) ? zs[1] : (i == 2) ? zs[2] : zs[3];
                    const float g = (i == 0) ? gv[0] : (i == 1) ? gv[1] : (i == 2) ? gv[2] : gv[3];
                    float gate;
                    if (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                        gate = z / (1.0f + expf(-z));
                    else if (inv.ssm_norm_activation == GatedNormActivation::Sigmoid)
                        gate = 1.0f / (1.0f + expf(-z));
                    else
                        gate = z;
                    const float y = v * inv_rms * g * gate;
                    if (out_q8_codes == nullptr)
                        inv.attn_output[base + d] = y;
                    if (out_q8_codes != nullptr)
                    {
                        const std::size_t q_blk = static_cast<std::size_t>(t) * blocks_per_row + h * 4 + i;
                        retained_prefill::quantizeWarp32BlockQ8<true>(
                            y,
                            out_q8_codes + q_blk * 32u,
                            out_q8_scales + q_blk,
                            out_q8_sums ? (out_q8_sums + q_blk * 4u) : nullptr,
                            static_cast<unsigned>(lane),
                            false);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    vals[i] = nvals[i];
                    zs[i]   = nzs[i];
                }
            }
        }
    } // namespace detail

    /**
     * @brief Resident cooperative sm_86 Full GDN Prefill megakernel (1 launch per GDN layer).
     *
     * Compiled at 3 CTAs/SM (`246` resident CTAs on RTX 3090) for specialized modes and
     * 2 CTAs/SM for `GeneralCompat`, strictly `0B` register spills.
     */
    template <PrefillGDNCodebookMode Mode, bool kSkipHC = false>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ >= 1200)
    __global__ __launch_bounds__(256, 1)
#else
    __global__ __launch_bounds__(256, 2)
#endif
    void cudaRetainedPrefillGDNKernel(const __grid_constant__ PrefillGDNInvocation inv)
    {
        constexpr bool kCompat = (Mode == PrefillGDNCodebookMode::GeneralCompat);
        constexpr uint8_t kHcUpCb = (Mode == PrefillGDNCodebookMode::Q5_Q5_HC6) ? 8u : 19u;
        constexpr uint8_t kQkvCb =
            (Mode == PrefillGDNCodebookMode::Q8Only || Mode == PrefillGDNCodebookMode::Q8_Q6 ||
             Mode == PrefillGDNCodebookMode::Q8_Q6_Q8) ? 19u :
            (Mode == PrefillGDNCodebookMode::Q6_Q8 || Mode == PrefillGDNCodebookMode::Q6_Q6 || Mode == PrefillGDNCodebookMode::Q6_Q5) ? 8u :
            (Mode == PrefillGDNCodebookMode::Q5_Q8 || Mode == PrefillGDNCodebookMode::Q5_Q5 ||
             Mode == PrefillGDNCodebookMode::Q5_Q5_HC6 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q8 || Mode == PrefillGDNCodebookMode::Q5_Q6_Q5 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q6) ? 7u : 5u;
        constexpr uint8_t kZCb =
            (Mode == PrefillGDNCodebookMode::Q5_Q6_Q8 || Mode == PrefillGDNCodebookMode::Q5_Q6_Q5 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q6 || Mode == PrefillGDNCodebookMode::Q8_Q6_Q8) ? 8u : kQkvCb;
        constexpr uint8_t kOutCb =
            (Mode == PrefillGDNCodebookMode::Q6_Q6 || Mode == PrefillGDNCodebookMode::Q8_Q6 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q6) ? 8u :
            (Mode == PrefillGDNCodebookMode::Q5_Q5 || Mode == PrefillGDNCodebookMode::Q5_Q5_HC6 ||
             Mode == PrefillGDNCodebookMode::Q6_Q5 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q5) ? 7u :
            (Mode == PrefillGDNCodebookMode::Q4_Q4) ? 5u : 19u;

        const int live_rows_init = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows_init <= 0)
            return;

        __shared__ detail::PrefillGDNShared sh;
        __shared__ volatile std::uintptr_t s_scratch_addr;
        __shared__ volatile int s_gdn_ctx[8];
        if (retained_prefill::localTid() == 0)
        {
            s_scratch_addr = reinterpret_cast<std::uintptr_t>(inv.scratch);
            s_gdn_ctx[0] = live_rows_init;
            s_gdn_ctx[1] = static_cast<int>(blockIdx.x);
            s_gdn_ctx[2] = static_cast<int>(gridDim.x);
            s_gdn_ctx[3] = 1;
            s_gdn_ctx[4] = 0;
            s_gdn_ctx[5] = 0;
            s_gdn_ctx[6] = 0;
            s_gdn_ctx[7] = 0;
        }
        __syncthreads();
        const volatile int &live_rows = s_gdn_ctx[0];
        const volatile int &cta_id    = s_gdn_ctx[1];
        const volatile int &num_ctas  = s_gdn_ctx[2];
        auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };

        auto sptr = [&](int idx) -> unsigned char * {
            return reinterpret_cast<unsigned char *>(s_scratch_addr) + inv.scratch_off[idx];
        };

        if constexpr (!kSkipHC)
        {
        // Phase 1: Optional previous HC Write + BranchRMSNorm(4H) + SingleQ8 + Injection
        {
            retained_prefill::phasePrefillHCWriteNormQ8(
                sh.norm_work.red, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.norm_gain,
                (kCompat || (kHcUpCb != 19u && kHcUpCb != 8u)) ? inv.normalized_out : nullptr,
                reinterpret_cast<int8_t *>(sptr(0)),
                reinterpret_cast<float *>(sptr(1)),
                kCompat ? reinterpret_cast<int16_t *>(sptr(2)) : nullptr,
                inv.injection, inv.injection_out, cta_id, num_ctas,
                sh.norm_work.row,
                (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr,
                (kCompat || (kHcUpCb != 19u && kHcUpCb != 8u)) ? nullptr : reinterpret_cast<float *>(sptr(2)));
            grid_sync();
            retained_prefill::phasePrefillHCFoldInjection(
                inv.injection, (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr,
                inv.injection_out, live_rows, cta_id, num_ctas);

            // Optional quantised HC injection (Q8_0 fast or compat path)
            if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out != nullptr)
            {
                if constexpr (kCompat)
                {
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                        reinterpret_cast<int16_t *>(sptr(2)), inv.injection.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.injection_out, 4});
                }
                else if (inv.injection.quantised.codebook_id == 19u)
                {
                    retained_prefill::persistentImmaGemmTileLoop<19>(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                        nullptr, inv.injection.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.injection_out, 4});
                }
                else
                {
                    __trap();
                }
            }

            // Phase 2a: HC Down [R, 4H] (BM=64 double-buffered cp.async + auto Split-K into unused read_logits_out)
            int hc_dn_sk = 1;
            if constexpr (kCompat)
            {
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
                        sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                        reinterpret_cast<int16_t *>(sptr(2)), inv.hc_down.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.raw_down_out, inv.low_rank});
                }
            }
            else
            {
                static_assert(sizeof(sh.two_term) >= 20480u, "BK=64 HCDown requires >= 20 KB overlaid SMEM");
                hc_dn_sk = retained_prefill::persistentHCDownImmaGemm<19, true>(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                    inv.hc_down.quantised, live_rows,
                    inv.raw_down_out, inv.read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                    nullptr, reinterpret_cast<uint8_t *>(&sh.two_term));
            }
            if (retained_prefill::localTid() == 0) s_gdn_ctx[3] = hc_dn_sk;
            __syncthreads();
            grid_sync();
        }

        // Phase 2b + 3a + 3b: Fused Split-K fold + /4-SiLU + Two-Term Q8 -> Fused HC Up + ResidualRead + canonical SingleQ8
        {
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
            if constexpr (kCompat)
            {
                if (retained_prefill::isFloatingWeightEncoding(inv.hc_up.encoding))
                {
                    float *act_down = inv.activated_down_out ? inv.activated_down_out : inv.raw_down_out;
                    retained_prefill::phasePrefillHCDownSiluFloatOnly(
                        live_rows, inv.low_rank, inv.raw_down_out, act_down, nullptr, 1, cta_id, num_ctas);
                    grid_sync();
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        act_down, inv.hc_up.floating_weights, inv.hc_up.encoding,
                        inv.read_logits_out, nullptr, nullptr, nullptr,
                        live_rows, 4 * inv.hidden, inv.low_rank, 4 * inv.hidden, 0, 1, cta_id, num_ctas);
                }
                else
                {
                    retained_prefill::phasePrefillHCDownSiluTwoTerm(
                        live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas,
                        nullptr, 1);
                    grid_sync();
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
            else
            {
            retained_prefill::phasePrefillHCDownSiluTwoTerm(
                live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas,
                (s_gdn_ctx[3] > 1) ? inv.read_logits_out : nullptr, s_gdn_ctx[3]);
            grid_sync();

            if constexpr (kHcUpCb == 19u || kHcUpCb == 8u)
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
            else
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

        // Phase 4: QKV + parallel (Z || Alpha || Beta) on canonical 328 TOPS Q8_0 IMMA
        {
            auto run_ctrl = [&](const PrefillMatrixOperand &w_ctrl, float *out_ctrl, int c_id, int c_num) {
                if (w_ctrl.encoding == WeightEncoding::NativeQuantised)
                {
                    if constexpr (kCompat)
                        retained_prefill::dispatchImmaGemmAll19(
                            sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                            reinterpret_cast<int16_t *>(sptr(9)), w_ctrl.quantised, live_rows,
                            c_id, c_num, retained_prefill::DirectStoreEpilogue{out_ctrl, inv.n_v_heads});
                    else if (w_ctrl.quantised.codebook_id == 19u)
                        retained_prefill::persistentImmaGemmTileLoop<19>(
                            sh.imma, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                            nullptr, w_ctrl.quantised, live_rows, c_id, c_num,
                            retained_prefill::DirectStoreEpilogue{out_ctrl, inv.n_v_heads});
                    else if (w_ctrl.quantised.codebook_id == kQkvCb)
                        retained_prefill::persistentImmaGemmTileLoop<kQkvCb>(
                            sh.imma, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                            nullptr, w_ctrl.quantised, live_rows, c_id, c_num,
                            retained_prefill::DirectStoreEpilogue{out_ctrl, inv.n_v_heads});
                    else
                        __trap();
                }
                else
                {
                    retained_prefill::persistentFloatingProjection<false>(
                        inv.mixed_out, w_ctrl, out_ctrl, live_rows, c_id, c_num, kCompat ? &sh.imma : nullptr);
                }
            };

            if (retained_prefill::localTid() == 0)
            {
                s_gdn_ctx[3] = 0;
                s_gdn_ctx[4] = cta_id;
                s_gdn_ctx[5] = num_ctas;
            }
            __syncthreads();
            if constexpr (kCompat)
            {
                if (retained_prefill::isFloatingWeightEncoding(inv.w_qkv.encoding))
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.mixed_out, inv.w_qkv.floating_weights, inv.w_qkv.encoding,
                        inv.qkv_out, nullptr, nullptr, nullptr,
                        live_rows, inv.w_qkv.n, inv.hidden, inv.w_qkv.n, 0, 1, cta_id, num_ctas);
                else
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        reinterpret_cast<int16_t *>(sptr(9)), inv.w_qkv.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.qkv_out, inv.w_qkv.n});
                if (retained_prefill::isFloatingWeightEncoding(inv.w_z.encoding))
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.mixed_out, inv.w_z.floating_weights, inv.w_z.encoding,
                        inv.z_out, nullptr, nullptr, nullptr,
                        live_rows, inv.w_z.n, inv.hidden, inv.w_z.n, 0, 1, cta_id, num_ctas);
                else
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        reinterpret_cast<int16_t *>(sptr(9)), inv.w_z.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.z_out, inv.w_z.n});
            }
            else if (live_rows >= 128)
            {
                // M>=128 (e.g. M=512): QKV uses V2Imma128x128BK32 for Q6_K and cp.async persistentImma128x128 for Q8_0/Q5_K/Q4_K;
                // Z runs V2Imma64x64BK64 (eliminates 40% SM idle at N=3072 -> -18..-57 us/L across all 4 codebooks,
                // trailing CTAs overlap phase4FusedAlphaBeta for free!).
                if (retained_prefill::localTid() == 0)
                {
                    const int tm128 = (live_rows + 127) / 128;
                    const int tm64 = (live_rows + 63) / 64;
                    const int q_t = (kQkvCb == 7u)
                        ? (tm64 * ((inv.w_qkv.quantised.n + 63) / 64))
                        : (tm128 * ((inv.w_qkv.quantised.n + 127) / 128));
                    const int z_t = tm64 * ((inv.w_z.quantised.n + 63) / 64);
                    s_gdn_ctx[6] = (cta_id + num_ctas - (q_t % num_ctas)) % num_ctas;
                    const int qz_rem = (q_t + z_t) % num_ctas;
                    if (qz_rem > 0 && (num_ctas - qz_rem) >= 16)
                    {
                        s_gdn_ctx[4] = (cta_id >= qz_rem) ? (cta_id - qz_rem) : -1;
                        s_gdn_ctx[5] = num_ctas - qz_rem;
                    }
                    else
                    {
                        s_gdn_ctx[4] = (cta_id + num_ctas - qz_rem) % num_ctas;
                        s_gdn_ctx[5] = num_ctas;
                    }
                }
                __syncthreads();
                if constexpr (kQkvCb == 7u)
                {
                    // Q5_K (CB=7): V2Imma64x64BK64 doubles superblock amortization, halves barriers,
                    // cuts M=437 row padding 15%->2.5%, and eliminates Wave-2 idle on 160 CTAs!
                    retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<7u, retained_prefill::PrefillEpilogueKind::DirectStore>(
                        sh.v2_imma64, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                        inv.w_qkv.quantised, live_rows, inv.qkv_out, nullptr, inv.w_qkv.n, cta_id, num_ctas);
                    asm volatile("" ::: "memory");
                }
                else if constexpr (kQkvCb == 8u)
                {
                    retained_prefill_gdn_qsa::persistentV2Imma128x128BK32<kQkvCb, retained_prefill::PrefillEpilogueKind::DirectStore>(
                        sh.v2_imma128, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                        inv.w_qkv.quantised, live_rows, inv.qkv_out, nullptr, inv.w_qkv.n, cta_id, num_ctas);
                    asm volatile("" ::: "memory");
                }
                else
                {
                    retained_prefill::persistentImma128x128<kQkvCb, retained_prefill::PrefillEpilogueKind::DirectStore, 128>(
                        sh.imma128, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                        inv.w_qkv.quantised, live_rows, inv.qkv_out, nullptr, inv.w_qkv.n, cta_id, num_ctas, 1, 0, nullptr, true);
                }
                retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<kZCb, retained_prefill::PrefillEpilogueKind::DirectStore>(
                    sh.v2_imma64, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                    inv.w_z.quantised, live_rows, inv.z_out, nullptr, inv.w_z.n, s_gdn_ctx[6], num_ctas);
                __syncthreads();
            }
            else
            {
                // M<128 (e.g. M=83, 95, <=64): V2Imma64x64BK64 unpack-once QKV + Z (halves barriers, -17.4 us/L @ M=83!)
                // + free-CTA AlphaBeta overlap (at M=83: QKV=160 tiles -> 1 wave; Z=96 tiles || AB=21 tiles on 64 free CTAs!)
                if (retained_prefill::localTid() == 0)
                {
                    const int tm64 = (live_rows + 63) / 64;
                    const int q_t64 = tm64 * ((inv.w_qkv.quantised.n + 63) / 64);
                    const int z_t64 = tm64 * ((inv.w_z.quantised.n + 63) / 64);
                    s_gdn_ctx[6] = q_t64;
                    s_gdn_ctx[7] = z_t64;
                    if (q_t64 + z_t64 <= num_ctas)
                    {
                        s_gdn_ctx[3] = 1;
                        if (q_t64 + z_t64 < num_ctas)
                        {
                            s_gdn_ctx[4] = (cta_id >= q_t64 + z_t64) ? (cta_id - (q_t64 + z_t64)) : -1;
                            s_gdn_ctx[5] = num_ctas - (q_t64 + z_t64);
                        }
                    }
                    else
                    {
                        s_gdn_ctx[3] = 0;
                        const int qz_rem = (q_t64 + z_t64) % num_ctas;
                        if (qz_rem > 0 && (num_ctas - qz_rem) >= 16)
                        {
                            s_gdn_ctx[4] = (cta_id >= qz_rem) ? (cta_id - qz_rem) : -1;
                            s_gdn_ctx[5] = num_ctas - qz_rem;
                        }
                        else
                        {
                            s_gdn_ctx[4] = (cta_id + num_ctas - qz_rem) % num_ctas;
                            s_gdn_ctx[5] = num_ctas;
                        }
                    }
                }
                __syncthreads();
                if constexpr (kQkvCb == kZCb)
                {
                    // Single inlined V2Imma64x64BK64 DirectStore instance shared across QKV + Z (compact .text!)
                    __shared__ volatile int s_qz;
                    if (retained_prefill::localTid() == 0) s_qz = 0;
                    __syncthreads();
#pragma unroll 1
                    for (;;)
                    {
                        const int p = s_qz;
                        if (p >= 2) break;
                        const bool run_p = (s_gdn_ctx[3] == 0) ||
                            ((p == 0) ? (cta_id < s_gdn_ctx[6])
                                      : (cta_id >= s_gdn_ctx[6] && cta_id < s_gdn_ctx[6] + s_gdn_ctx[7]));
                        if (run_p)
                        {
                            const DeviceNativeQuantisedMatrixDesc &w_p = (p == 0) ? inv.w_qkv.quantised : inv.w_z.quantised;
                            float *out_p = (p == 0) ? inv.qkv_out : inv.z_out;
                            const int n_p = (p == 0) ? inv.w_qkv.n : inv.w_z.n;
                            const int c_id = (p == 0)
                                ? static_cast<int>(cta_id)
                                : ((s_gdn_ctx[3] != 0)
                                    ? (cta_id - s_gdn_ctx[6])
                                    : ((cta_id + num_ctas - (s_gdn_ctx[6] % num_ctas)) % num_ctas));
                            const int c_num = (s_gdn_ctx[3] != 0)
                                ? ((p == 0) ? static_cast<int>(s_gdn_ctx[6]) : static_cast<int>(s_gdn_ctx[7]))
                                : static_cast<int>(num_ctas);
                            retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<kQkvCb, retained_prefill::PrefillEpilogueKind::DirectStore>(
                                sh.v2_imma64, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                                w_p, live_rows, out_p, nullptr, n_p, c_id, c_num);
                        }
                        __syncthreads();
                        if (retained_prefill::localTid() == 0) s_qz = p + 1;
                        __syncthreads();
                    }
                }
                else
                {
                    if (s_gdn_ctx[3] == 0 || cta_id < s_gdn_ctx[6])
                    {
                        retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<kQkvCb, retained_prefill::PrefillEpilogueKind::DirectStore>(
                            sh.v2_imma64, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                            inv.w_qkv.quantised, live_rows, inv.qkv_out, nullptr, inv.w_qkv.n,
                            cta_id, (s_gdn_ctx[3] != 0) ? s_gdn_ctx[6] : num_ctas);
                    }
                    if (s_gdn_ctx[3] == 0 || (cta_id >= s_gdn_ctx[6] && cta_id < s_gdn_ctx[6] + s_gdn_ctx[7]))
                    {
                        retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<kZCb, retained_prefill::PrefillEpilogueKind::DirectStore>(
                            sh.v2_imma64, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                            inv.w_z.quantised, live_rows, inv.z_out, nullptr, inv.w_z.n,
                            (s_gdn_ctx[3] != 0) ? (cta_id - s_gdn_ctx[6]) : ((cta_id + num_ctas - (s_gdn_ctx[6] % num_ctas)) % num_ctas),
                            (s_gdn_ctx[3] != 0) ? s_gdn_ctx[7] : num_ctas);
                    }
                }
                __syncthreads();
            }
            {
                const bool can_fused_ab =
                    (inv.w_a.encoding == WeightEncoding::FP32 || inv.w_a.encoding == WeightEncoding::BF16 || inv.w_a.encoding == WeightEncoding::FP16) &&
                    (inv.w_b.encoding == WeightEncoding::FP32 || inv.w_b.encoding == WeightEncoding::BF16 || inv.w_b.encoding == WeightEncoding::FP16) &&
                    (inv.n_v_heads > 0 && inv.n_v_heads <= 32) && ((inv.hidden & 3) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(inv.mixed_out) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(inv.w_a.floating_weights) & ((inv.w_a.encoding == WeightEncoding::FP32) ? 15u : 7u)) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(inv.w_b.floating_weights) & ((inv.w_b.encoding == WeightEncoding::FP32) ? 15u : 7u)) == 0u);
                if (can_fused_ab)
                {
                    if (s_gdn_ctx[4] >= 0)
                    {
                        detail::phase4FusedAlphaBeta(
                            sh, inv.mixed_out, inv.w_a, inv.w_b, inv.a_out, inv.b_out,
                            live_rows, inv.n_v_heads, inv.hidden, s_gdn_ctx[4], s_gdn_ctx[5]);
                    }
                }
                else
                {
                    __shared__ volatile int s_ctrl;
                    if (retained_prefill::localTid() == 0) s_ctrl = 0;
                    __syncthreads();
#pragma unroll 1
                    for (;;)
                    {
                        const int ctrl = s_ctrl;
                        if (ctrl >= 2) break;
                        const int tiles_m = (live_rows + 63) / 64;
                        const int qz_tiles = tiles_m * (((inv.w_qkv.quantised.n + 63) / 64) + ((inv.w_z.quantised.n + 63) / 64));
                        const int ctrl_tiles = ((live_rows + 15) / 16) * ((inv.n_v_heads + 31) / 32);
                        const int cta_ctrl = (cta_id + num_ctas - ((qz_tiles + ctrl * ctrl_tiles) % num_ctas)) % num_ctas;
                        run_ctrl((ctrl == 0) ? inv.w_a : inv.w_b, (ctrl == 0) ? inv.a_out : inv.b_out, cta_ctrl, num_ctas);
                        __syncthreads();
                        if (retained_prefill::localTid() == 0) s_ctrl = s_ctrl + 1;
                        __syncthreads();
                    }
                }
            }
            grid_sync();
        }

        // Phase 5 + 6: Fused Causal ShortConv1d + SiLU + Q/K L2Norm + Recurrence (TF32 WY for M >= 32, Serial for M < 32)
        {
            const bool fuse_qk = ((inv.n_k_heads & 1) == 0) && ((inv.w_qkv.n & 255) == 0);
            detail::phase5ShortConvAndNorm(
                inv, sh.norm_256, live_rows, reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                cta_id, num_ctas, fuse_qk);
            grid_sync();
            if (!fuse_qk)
            {
                detail::phase5bQKL2Norm(
                    inv, live_rows, reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                    cta_id, num_ctas);
                grid_sync();
            }
            else if (detail::gdnShortConvChunkLen(live_rows, inv.w_qkv.n, num_ctas) < live_rows)
            {
                // Race-free multi-chunk conv_state tail update right after Phase 5 grid_sync() (~2 us)
                const int n_qkv = inv.w_qkv.n;
                const int tid = retained_prefill::localTid();
                const int total_threads = num_ctas * 256;
                for (int ch = cta_id * 256 + tid; ch < n_qkv; ch += total_threads)
                {
                    float *cs = inv.convStatePtr() + static_cast<std::size_t>(ch) * 3u;
                    cs[0] = inv.qkv_out[static_cast<std::size_t>(live_rows - 3) * n_qkv + ch];
                    cs[1] = inv.qkv_out[static_cast<std::size_t>(live_rows - 2) * n_qkv + ch];
                    cs[2] = inv.qkv_out[static_cast<std::size_t>(live_rows - 1) * n_qkv + ch];
                }
            }

            if (live_rows >= 32)
            {
                detail::phase6aWYChunkPrep(inv, sh, s_scratch_addr, live_rows, cta_id, num_ctas);
                grid_sync();
                detail::phase6bWYStatePropAndOutput(inv, sh, s_scratch_addr, live_rows, cta_id, num_ctas);
            }
            else
            {
                detail::phase6SerialRecurrence(
                    inv, sh, live_rows,
                    reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                    cta_id, num_ctas);
            }
            grid_sync();
        }

        // Phase 6d + 7: GatedRMSNorm + SingleQ8(gdn_out) -> ssm_out (V2Imma128x128BK32 / V2Imma64x64BK64 + exact BASE sk!)
        {
            detail::phase6dGatedNormQ8(
                inv, live_rows,
                reinterpret_cast<int8_t *>(sptr(7)),
                reinterpret_cast<float *>(sptr(8)),
                kCompat ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                cta_id, num_ctas);
            grid_sync();

            if constexpr (kCompat)
            {
                if (retained_prefill::isFloatingWeightEncoding(inv.ssm_out.encoding))
                {
                    (void)retained_prefill::runPrefillFloatGemm(
                        reinterpret_cast<uint8_t *>(&sh.two_term),
                        inv.attn_output, inv.ssm_out.floating_weights, inv.ssm_out.encoding,
                        inv.attn_proj_out, nullptr, nullptr, nullptr,
                        live_rows, inv.hidden, inv.ssm_out.k, inv.hidden, 0, 1, cta_id, num_ctas);
                }
                else
                {
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        reinterpret_cast<int16_t *>(sptr(9)), inv.ssm_out.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.attn_proj_out, inv.hidden});
                }
            }
            else
            {
                if (retained_prefill::localTid() == 0)
                {
                    const bool use_bm128_out = (live_rows >= 128);
                    const int tiles_mn = ((live_rows + (use_bm128_out ? 127 : 63)) / (use_bm128_out ? 128 : 64)) *
                        ((inv.ssm_out.quantised.n + 127) / 128);
                    const int partials_per_row = static_cast<int>(
                        (inv.scratch_bytes - inv.scratch_off[0]) / (sizeof(float) * static_cast<std::size_t>(live_rows)));
                    const int max_sk_mem = partials_per_row / max(1, inv.hidden);
                    int sk = 1;
                    if (tiles_mn < num_ctas)
                    {
                        const int want_sk = num_ctas / max(1, tiles_mn);
                        sk = min(min(want_sk, 4), min(max_sk_mem, static_cast<int>(inv.ssm_out.quantised.blocks_per_row) / 8));
                        if (sk < 1) sk = 1;
                    }
                    const int take_128 = (use_bm128_out && (tiles_mn >= num_ctas || sk >= 2)) ? 1 : 0;
                    s_gdn_ctx[3] = take_128 ? sk : 1;
                    s_gdn_ctx[7] = take_128;
                    if (!take_128)
                    {
                        const int t64 = ((live_rows + 63) / 64) * ((inv.ssm_out.quantised.n + 63) / 64);
                        int sk64 = 1;
                        if (t64 < num_ctas)
                        {
                            const int want64 = num_ctas / max(1, t64);
                            sk64 = min(min(want64, 4), min(max_sk_mem, static_cast<int>(inv.ssm_out.quantised.blocks_per_row) / 8));
                            if (sk64 < 1) sk64 = 1;
                        }
                        s_gdn_ctx[3] = sk64;
                    }
                }
                __syncthreads();
                // Keep exact same `sk` factor for 0-ULP K-reduction order, writing ks=0 directly to attn_proj_out!
                if (s_gdn_ctx[7] != 0)
                {
                    if constexpr (kOutCb == 8u || kOutCb == 7u)
                    {
                        retained_prefill_gdn_qsa::persistentV2Imma128x128BK32<kOutCb, retained_prefill::PrefillEpilogueKind::SplitKStore, retained_prefill::imma128_detail::kSkInPlace>(
                            sh.v2_imma128, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                            inv.ssm_out.quantised, live_rows,
                            inv.attn_proj_out, nullptr, inv.hidden,
                            cta_id, num_ctas, s_gdn_ctx[3], 2, reinterpret_cast<float *>(sptr(0)));
                        asm volatile("" ::: "memory");
                    }
                    else
                    {
                        retained_prefill::persistentImma128x128<kOutCb, retained_prefill::PrefillEpilogueKind::SplitKStore, 128, retained_prefill::imma128_detail::kSkInPlace>(
                            sh.imma128, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                            inv.ssm_out.quantised, live_rows,
                            inv.attn_proj_out, nullptr, inv.hidden,
                            cta_id, num_ctas, s_gdn_ctx[3], 2, reinterpret_cast<float *>(sptr(0)), true);
                    }
                }
                else
                {
                    retained_prefill_gdn_qsa::persistentV2Imma64x64BK64<kOutCb, retained_prefill::PrefillEpilogueKind::SplitKStore, retained_prefill::imma128_detail::kSkInPlace>(
                        sh.v2_imma64, reinterpret_cast<const int8_t *>(sptr(7)), reinterpret_cast<const float *>(sptr(8)),
                        inv.ssm_out.quantised, live_rows,
                        inv.attn_proj_out, nullptr, inv.hidden,
                        cta_id, num_ctas, s_gdn_ctx[3], 2, reinterpret_cast<float *>(sptr(0)));
                }
                if (s_gdn_ctx[3] > 1)
                {
                    grid_sync();
                    retained_prefill::foldImma128SplitKInPlace(
                        inv.attn_proj_out, reinterpret_cast<const float *>(sptr(0)), live_rows, inv.hidden,
                        s_gdn_ctx[3], cta_id, num_ctas);
                }
            }
        }
    }
} // namespace llaminar2::cuda::retained_prefill_gdn

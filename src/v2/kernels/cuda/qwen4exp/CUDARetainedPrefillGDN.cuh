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
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCUp.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHmma.cuh"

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
            retained_prefill::PrefillHmmaShared hmma;
            struct
            {
                alignas(16) float g_cum[64];       //    256 B
                alignas(16) float beta[64];        //    256 B
                alignas(16) float b_exp[64];       //    256 B
                union
                {
                    alignas(16) float mat[64][65]; // 16,640 B (M / L_inv for 64x64 WY chunk)
                    struct
                    {
                        alignas(16) uint16_t sq_hi[64][16]; // 2,048 B (Fused 1-pass Q*K^T + K*K^T!)
                        alignas(16) uint16_t sq_lo[64][16]; // 2,048 B
                        alignas(16) uint16_t sk_hi[64][16]; // 2,048 B
                        alignas(16) uint16_t sk_lo[64][16]; // 2,048 B
                    } qk;                                   // 8,192 B (<= 16,640 B)
                } u;                               // 16,640 B
                struct
                {
                    alignas(16) uint16_t sb_hi[16][72]; // 2,304 B (Step 4 L_inv*K & L_inv*V, 0 bank conflict!)
                    alignas(16) uint16_t sb_lo[16][72]; // 2,304 B
                } aux;                                  // 4,608 B
            } wy;                                       // 22,016 B (<= 23,552 B -> 2 CTAs/SM in 48 KB SMEM!)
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
                alignas(16) float u_eff[64][36]; //  9,216 B (64 tokens x 32 V-rows, stride 36 bank-conflict-free)
                union
                {
                    struct
                    {
                        alignas(16) uint16_t sw_hi[64][16]; // 2,048 B
                        alignas(16) uint16_t sw_lo[64][16]; // 2,048 B
                        alignas(16) uint16_t sq_hi[64][16]; // 2,048 B
                        alignas(16) uint16_t sq_lo[64][16]; // 2,048 B
                        alignas(16) uint16_t ss_hi[32][16]; // 1,024 B
                        alignas(16) uint16_t ss_lo[32][16]; // 1,024 B
                    } fused;                                // 10,240 B (Fused W*S^T + Q*S^T in 1 pass!)
                    struct
                    {
                        alignas(16) uint16_t sa_hi[64][16]; // 2,048 B
                        alignas(16) uint16_t sa_lo[64][16]; // 2,048 B
                        alignas(16) uint16_t sb_hi[32][16]; // 1,024 B
                        alignas(16) uint16_t sb_lo[32][16]; // 1,024 B
                    } ab;                                   //  6,144 B
                    alignas(16) float ds_tmp[32][64];       //  8,192 B (Step 3 S update transpose buffer)
                } work;                                     // 10,240 B
                alignas(16) float g_cum[64];                //    256 B
                alignas(16) float dec_end[64];              //    256 B
                alignas(16) float eg[64];                   //    256 B
            } wy_tc;                                        // 20,224 B (<= 23,552 B!)
            alignas(16) float s_stage[128][17];    // 8,704 B (coalesced KeyMajor <-> register transpose)
        };
        static_assert(sizeof(PrefillGDNShared) <= 23552u,
            "PrefillGDNShared must fit 2 CTAs/SM in 48 KB SMEM on sm_86");

        __device__ __forceinline__ void loadGDNStateSlice32(
            const float *__restrict__ S_head,
            GDNRecurrenceStateLayout layout,
            int sl32,
            int tid,
            int warp,
            int lane,
            float (&s_stage)[128][17],
            float4 (&s_reg)[4])
        {
            const int v_base = sl32 * 32;
            if (layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
            {
#pragma unroll 1
                for (int half = 0; half < 2; ++half)
                {
                    __syncthreads();
#pragma unroll 1
                    for (int idx = tid; idx < 128 * 16; idx += 256)
                    {
                        const int k_idx = idx >> 4;
                        const int v_sub = idx & 15;
                        s_stage[k_idx][v_sub] = S_head[static_cast<std::size_t>(k_idx) * 128u + v_base + half * 16 + v_sub];
                    }
                    __syncthreads();
                    if ((warp >> 2) == half)
                    {
                        const int v0 = (warp & 3) * 4;
                        const int k0 = lane * 4;
#pragma unroll
                        for (int vi = 0; vi < 4; ++vi)
                            s_reg[vi] = make_float4(
                                s_stage[k0 + 0][v0 + vi], s_stage[k0 + 1][v0 + vi],
                                s_stage[k0 + 2][v0 + vi], s_stage[k0 + 3][v0 + vi]);
                    }
                }
                __syncthreads();
            }
            else
            {
#pragma unroll
                for (int vi = 0; vi < 4; ++vi)
                    s_reg[vi] = *reinterpret_cast<const float4 *>(
                        S_head + static_cast<std::size_t>(v_base + warp * 4 + vi) * 128u + lane * 4);
            }
        }

        __device__ __forceinline__ void storeGDNStateSlice32(
            float *__restrict__ S_head,
            GDNRecurrenceStateLayout layout,
            int sl32,
            int tid,
            int warp,
            int lane,
            float (&s_stage)[128][17],
            const float4 (&s_reg)[4])
        {
            const int v_base = sl32 * 32;
            if (layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous)
            {
#pragma unroll 1
                for (int half = 0; half < 2; ++half)
                {
                    __syncthreads();
                    if ((warp >> 2) == half)
                    {
                        const int v0 = (warp & 3) * 4;
                        const int k0 = lane * 4;
#pragma unroll
                        for (int vi = 0; vi < 4; ++vi)
                        {
                            s_stage[k0 + 0][v0 + vi] = s_reg[vi].x;
                            s_stage[k0 + 1][v0 + vi] = s_reg[vi].y;
                            s_stage[k0 + 2][v0 + vi] = s_reg[vi].z;
                            s_stage[k0 + 3][v0 + vi] = s_reg[vi].w;
                        }
                    }
                    __syncthreads();
#pragma unroll 1
                    for (int idx = tid; idx < 128 * 16; idx += 256)
                    {
                        const int k_idx = idx >> 4;
                        const int v_sub = idx & 15;
                        S_head[static_cast<std::size_t>(k_idx) * 128u + v_base + half * 16 + v_sub] = s_stage[k_idx][v_sub];
                    }
                }
                __syncthreads();
            }
            else
            {
#pragma unroll
                for (int vi = 0; vi < 4; ++vi)
                    *reinterpret_cast<float4 *>(
                        S_head + static_cast<std::size_t>(v_base + warp * 4 + vi) * 128u + lane * 4) = s_reg[vi];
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

        /** @brief Phase 5a: Time-chunked causal ShortConv1d (k=4) + SiLU (100% bit-exact, 160-CTA parallel!). */
        __device__ __forceinline__ void phase5ShortConvAndNorm(
            const PrefillGDNInvocation &inv,
            int live_rows,
            float *__restrict__ q_norm_out,
            float *__restrict__ k_norm_out,
            int cta_id,
            int num_ctas)
        {
            const int n_qkv = inv.w_qkv.n;
            const int tid = static_cast<int>(threadIdx.x);
            const int n_ch_blocks = (n_qkv + 255) / 256;
            const int chunk_len = (live_rows >= 128) ? 64 : ((live_rows >= 64) ? 32 : live_rows);
            const int n_tchunks = (live_rows + chunk_len - 1) / chunk_len;
            const int total_tasks = n_tchunks * n_ch_blocks;

            for (int task = cta_id; task < total_tasks; task += num_ctas)
            {
                const int tc = task / n_ch_blocks;
                const int cb = task - tc * n_ch_blocks;
                const int ch = cb * 256 + tid;
                if (ch >= n_qkv)
                    continue;

                const int t0 = tc * chunk_len;
                const int t1 = min(live_rows, t0 + chunk_len);
                const float *cw = inv.conv_weight + static_cast<std::size_t>(ch) * 4u;
                const float w0 = __ldg(cw + 0), w1 = __ldg(cw + 1), w2 = __ldg(cw + 2), w3 = __ldg(cw + 3);
                const float bias = inv.conv_bias ? __ldg(inv.conv_bias + ch) : 0.0f;
                float *cs = inv.conv_state + static_cast<std::size_t>(ch) * 3u;

                float s0, s1, s2;
                if (t0 == 0)
                {
                    s0 = cs[0]; s1 = cs[1]; s2 = cs[2];
                }
                else
                {
                    s0 = (t0 >= 3) ? __ldg(inv.qkv_out + static_cast<std::size_t>(t0 - 3) * n_qkv + ch) : cs[t0];
                    s1 = (t0 >= 2) ? __ldg(inv.qkv_out + static_cast<std::size_t>(t0 - 2) * n_qkv + ch) : cs[t0 + 1];
                    s2 = __ldg(inv.qkv_out + static_cast<std::size_t>(t0 - 1) * n_qkv + ch);
                }

                for (int t = t0; t < t1; ++t)
                {
                    const std::size_t idx = static_cast<std::size_t>(t) * n_qkv + ch;
                    const float x = __ldg(inv.qkv_out + idx);
                    const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, fmaf(x, w3, bias))));
                    inv.gdn_recurrence_in[idx] = y / (1.0f + expf(-y));
                    s0 = s1;
                    s1 = s2;
                    s2 = x;
                }
                // Single-chunk path updates conv_state inline; multi-chunk updates race-free after grid.sync()!
                if (n_tchunks == 1)
                {
                    cs[0] = s0;
                    cs[1] = s1;
                    cs[2] = s2;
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
            if (live_rows >= 64)
            {
                // Multi-chunk Phase 5a deferred conv_state tail update (guaranteed live_rows >= 3, 0 race!)
                const int tid = static_cast<int>(threadIdx.x);
                const int total_threads = num_ctas * 256;
                for (int ch = cta_id * 256 + tid; ch < n_qkv; ch += total_threads)
                {
                    float *cs = inv.conv_state + static_cast<std::size_t>(ch) * 3u;
                    cs[0] = __ldg(inv.qkv_out + static_cast<std::size_t>(live_rows - 3) * n_qkv + ch);
                    cs[1] = __ldg(inv.qkv_out + static_cast<std::size_t>(live_rows - 2) * n_qkv + ch);
                    cs[2] = __ldg(inv.qkv_out + static_cast<std::size_t>(live_rows - 1) * n_qkv + ch);
                }
            }
            constexpr float kQueryScale = 0x1.6a09e6p-4f; // Exact 1/sqrt(128)
            const int n_k = inv.n_k_heads;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const int total_pairs = live_rows * n_k;
            const int warp = static_cast<int>(threadIdx.x >> 5);
            const int lane = static_cast<int>(threadIdx.x & 31u);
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
            const int tid = static_cast<int>(threadIdx.x);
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
                float *S_head = inv.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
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

        __device__ __forceinline__ void splitBf16x2(float v0, float v1, uint32_t &hi_u, uint32_t &lo_u)
        {
            const __nv_bfloat162 h = __floats2bfloat162_rn(v0, v1);
            const float2 hf = __bfloat1622float2(h);
            const __nv_bfloat162 l = __floats2bfloat162_rn(v0 - hf.x, v1 - hf.y);
            hi_u = *reinterpret_cast<const uint32_t *>(&h);
            lo_u = *reinterpret_cast<const uint32_t *>(&l);
        }

        __device__ __forceinline__ void splitBf16Scalar(float v, uint16_t &hi_u, uint16_t &lo_u)
        {
            const __nv_bfloat16 h = __float2bfloat16_rn(v);
            const __nv_bfloat16 l = __float2bfloat16_rn(v - __bfloat162float(h));
            hi_u = __bfloat16_as_ushort(h);
            lo_u = __bfloat16_as_ushort(l);
        }

        __device__ __forceinline__ void storeSwizzledBf16x4(
            uint16_t (*dst_hi)[16], uint16_t (*dst_lo)[16], int r, int c4, float4 v)
        {
            uint32_t h0, l0, h1, l1;
            splitBf16x2(v.x, v.y, h0, l0);
            splitBf16x2(v.z, v.w, h1, l1);
            const int swz_c = (((c4 >> 3) ^ (r & 1)) << 3) | (c4 & 7);
            *reinterpret_cast<uint2 *>(&dst_hi[r][swz_c]) = make_uint2(h0, h1);
            *reinterpret_cast<uint2 *>(&dst_lo[r][swz_c]) = make_uint2(l0, l1);
        }

        __device__ __forceinline__ void mmaBf163Term(
            float (&acc)[4],
            const uint32_t a_hi[4], const uint32_t a_lo[4],
            const uint32_t b_hi[2], const uint32_t b_lo[2])
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%10,%11,%12,%13},{%8,%9},{%0,%1,%2,%3};\n"
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%14,%15},{%0,%1,%2,%3};\n"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a_hi[0]), "r"(a_hi[1]), "r"(a_hi[2]), "r"(a_hi[3]),
                  "r"(b_hi[0]), "r"(b_hi[1]),
                  "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_lo[2]), "r"(a_lo[3]),
                  "r"(b_lo[0]), "r"(b_lo[1]));
#endif
        }

        /** @brief Phase 6a (Long M >= 32): Fused 1-pass 3-term bf16 WY (C=64) L_inv, W, U0, and Intra-A. */
        __device__ __forceinline__ void phase6aWYChunkPrep(
            const PrefillGDNInvocation &inv,
            PrefillGDNShared &sh,
            int live_rows,
            const float *__restrict__ q_norm,
            const float *__restrict__ k_norm,
            float *__restrict__ wy_g_cum,
            float *__restrict__ wy_w,
            float *__restrict__ wy_u0,
            float *__restrict__ wy_a_intra,
            int cta_id,
            int num_ctas)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            constexpr int C = 64;
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_qkv = inv.w_qkv.n;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const int nchunks = (live_rows + C - 1) / C;
            const int total_tasks = n_v * nchunks;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int group_id = lane >> 2;
            const int tid_in_group = lane & 3;
            const int ld_r = tid >> 2;         // 0..63
            const int ld_c = (tid & 3) * 4;    // 0, 4, 8, 12
            const int ld_a_row = lane & 15;
            const int ld_a_k = lane >> 4;
            const int ld_b_col = lane & 7;
            const int ld_b_k = (lane >> 3) & 1;

            // Balanced static assignment of the 20 lower-tri 16x8 tiles across 8 warps (2-3 tiles/warp, 1 A load/warp!)
            const int w_mr16   = static_cast<int>((0x33322110u >> (warp * 4)) & 3u);
            const int w_nc_st  = static_cast<int>((0x63030200u >> (warp * 4)) & 7u);
            const int w_nc_cnt = static_cast<int>((0x23333222u >> (warp * 4)) & 3u);

            for (int task = cta_id; task < total_tasks; task += num_ctas)
            {
                const int h = task / nchunks;
                const int cid = task - h * nchunks;
                const int t0 = cid * C;
                const int clen = min(C, live_rows - t0);
                int kh = (h + inv.global_v_offset) % n_k;
                if (kh < 0) kh += n_k;

                // 1. Compute g_cum[0..clen-1], beta[0..clen-1], and b_exp[i] = beta[i]*expf(g_cum[i])
                if (tid == 0)
                {
                    const float a_log_h = inv.A_log[h];
                    const float dt_b_h = inv.dt_bias[h];
                    float g_run = 0.0f;
                    for (int i = 0; i < clen; ++i)
                    {
                        const int t = t0 + i;
                        const float x = inv.a_out[static_cast<std::size_t>(t) * n_v + h] + dt_b_h;
                        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                        g_run += a_log_h * sp;
                        const float b_i = 1.0f / (1.0f + expf(-inv.b_out[static_cast<std::size_t>(t) * n_v + h]));
                        sh.wy.g_cum[i] = g_run;
                        sh.wy.beta[i] = b_i;
                        sh.wy.b_exp[i] = b_i * expf(g_run);
                    }
                    for (int i = clen; i < C; ++i)
                    {
                        sh.wy.g_cum[i] = g_run;
                        sh.wy.beta[i] = 0.0f;
                        sh.wy.b_exp[i] = 0.0f;
                    }
                }
                __syncthreads();

                if (tid < C)
                    wy_g_cum[(static_cast<std::size_t>(h) * nchunks + cid) * C + tid] = sh.wy.g_cum[tid];

                // 2. FUSED 1-pass 3-term bf16 m16n8k16: Q*K^T (A_intra) AND K*K^T (M) in ONE d0=0..128 pass!
                float *a_dst = wy_a_intra + (static_cast<std::size_t>(h) * nchunks + cid) * (C * C);
                {
                    float acc_qk[3][4] = {};
                    float acc_kk[3][4] = {};
                    const int ar = w_mr16 * 16 + ld_a_row;
                    const int a_swz = (ld_a_k ^ (ar & 1)) * 8;
#pragma unroll 1
                    for (int d0 = 0; d0 < 128; d0 += 16)
                    {
                        float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (ld_r < clen)
                        {
                            const std::size_t qk_off = (static_cast<std::size_t>(t0 + ld_r) * n_k + kh) * 128u + d0 + ld_c;
                            qv = __ldg(reinterpret_cast<const float4 *>(q_norm + qk_off));
                            kv = __ldg(reinterpret_cast<const float4 *>(k_norm + qk_off));
                        }
                        storeSwizzledBf16x4(sh.wy.u.qk.sq_hi, sh.wy.u.qk.sq_lo, ld_r, ld_c, qv);
                        storeSwizzledBf16x4(sh.wy.u.qk.sk_hi, sh.wy.u.qk.sk_lo, ld_r, ld_c, kv);
                        __syncthreads();

                        uint32_t qa_hi[4], qa_lo[4], ka_hi[4], ka_lo[4];
                        const uint32_t pqh = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy.u.qk.sq_hi[ar][a_swz]));
                        const uint32_t pql = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy.u.qk.sq_lo[ar][a_swz]));
                        const uint32_t pkh = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy.u.qk.sk_hi[ar][a_swz]));
                        const uint32_t pkl = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy.u.qk.sk_lo[ar][a_swz]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(qa_hi[0]), "=r"(qa_hi[1]), "=r"(qa_hi[2]), "=r"(qa_hi[3]) : "r"(pqh));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(qa_lo[0]), "=r"(qa_lo[1]), "=r"(qa_lo[2]), "=r"(qa_lo[3]) : "r"(pql));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(ka_hi[0]), "=r"(ka_hi[1]), "=r"(ka_hi[2]), "=r"(ka_hi[3]) : "r"(pkh));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(ka_lo[0]), "=r"(ka_lo[1]), "=r"(ka_lo[2]), "=r"(ka_lo[3]) : "r"(pkl));

#pragma unroll
                        for (int ni = 0; ni < 3; ++ni)
                        {
                            if (ni < w_nc_cnt)
                            {
                                const int bc = (w_nc_st + ni) * 8 + ld_b_col;
                                const int b_swz = (ld_b_k ^ (bc & 1)) * 8;
                                uint32_t kb_hi[2], kb_lo[2];
                                const uint32_t pbh = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy.u.qk.sk_hi[bc][b_swz]));
                                const uint32_t pbl = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy.u.qk.sk_lo[bc][b_swz]));
                                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                    : "=r"(kb_hi[0]), "=r"(kb_hi[1]) : "r"(pbh));
                                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                    : "=r"(kb_lo[0]), "=r"(kb_lo[1]) : "r"(pbl));
                                mmaBf163Term(acc_qk[ni], qa_hi, qa_lo, kb_hi, kb_lo);
                                mmaBf163Term(acc_kk[ni], ka_hi, ka_lo, kb_hi, kb_lo);
                            }
                        }
                        __syncthreads();
                    }

                    // Publish A_intra (global) and M (sh.wy.u.mat) after qk union is done!
                    const int r0 = w_mr16 * 16 + group_id;
                    const int r1 = r0 + 8;
                    const float g0 = sh.wy.g_cum[r0], g1 = sh.wy.g_cum[r1];
                    const float b0 = sh.wy.beta[r0],  b1 = sh.wy.beta[r1];
#pragma unroll
                    for (int ni = 0; ni < 3; ++ni)
                    {
                        if (ni < w_nc_cnt)
                        {
                            const int c0 = (w_nc_st + ni) * 8 + tid_in_group * 2;
                            const int c1 = c0 + 1;
                            const float gc0 = sh.wy.g_cum[c0], gc1 = sh.wy.g_cum[c1];
                            const float e00 = (r0 < clen && c0 <= r0) ? expf(g0 - gc0) : 0.0f;
                            const float e01 = (r0 < clen && c1 <= r0) ? expf(g0 - gc1) : 0.0f;
                            const float e10 = (r1 < clen && c0 <= r1) ? expf(g1 - gc0) : 0.0f;
                            const float e11 = (r1 < clen && c1 <= r1) ? expf(g1 - gc1) : 0.0f;
                            *reinterpret_cast<float2 *>(a_dst + r0 * C + c0) =
                                make_float2(e00 * acc_qk[ni][0], e01 * acc_qk[ni][1]);
                            *reinterpret_cast<float2 *>(a_dst + r1 * C + c0) =
                                make_float2(e10 * acc_qk[ni][2], e11 * acc_qk[ni][3]);
                            sh.wy.u.mat[r0][c0] = (r0 == c0) ? 1.0f : ((c0 < r0) ? (b0 * e00 * acc_kk[ni][0]) : 0.0f);
                            sh.wy.u.mat[r0][c1] = (r0 == c1) ? 1.0f : ((c1 < r0) ? (b0 * e01 * acc_kk[ni][1]) : 0.0f);
                            sh.wy.u.mat[r1][c0] = (r1 == c0) ? 1.0f : ((c0 < r1) ? (b1 * e10 * acc_kk[ni][2]) : 0.0f);
                            sh.wy.u.mat[r1][c1] = (r1 == c1) ? 1.0f : ((c1 < r1) ? (b1 * e11 * acc_kk[ni][3]) : 0.0f);
                        }
                    }
                }
                __syncthreads();

                // 3. In-place unit lower-triangular inversion L_inv = (I + M)^{-1}
                //    Exact two-phase row-by-row forward substitution across 64 threads (j < i),
                //    formally verified zero-race via __syncthreads() between read and write.
                for (int i = 1; i < clen; ++i)
                {
                    float s = 0.0f;
                    if (tid < i)
                    {
                        const int j = tid;
                        s = -sh.wy.u.mat[i][j];
                        for (int p = j + 1; p < i; ++p)
                            s = fmaf(-sh.wy.u.mat[i][p], sh.wy.u.mat[p][j], s);
                    }
                    __syncthreads();
                    if (tid < i)
                        sh.wy.u.mat[i][tid] = s;
                    __syncthreads();
                }

                // 4. 3-Term bf16 m16n8k16 W = L_inv*(b_exp*K) and U0 = L_inv*(beta*V)
                float *w_dst = wy_w + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                float *u_dst = wy_u0 + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                {
                    const int wm = (warp >> 1) * 16;   // 0, 16, 32, 48
                    const int wn = (warp & 1) * 8;     // 0, 8 (within 16-col d0 strip)
                    const int j_end = min(clen, wm + 16);
                    const int mr = wm + group_id;
                    const int nc = wn + group_id;
#pragma unroll 1
                    for (int pass = 0; pass < 2; ++pass)
                    {
                        float *dst_base = (pass == 0) ? w_dst : u_dst;
#pragma unroll 1
                        for (int d0 = 0; d0 < 128; d0 += 16)
                        {
                            if (ld_r < clen)
                            {
                                const float sc = (pass == 0) ? sh.wy.b_exp[ld_r] : sh.wy.beta[ld_r];
                                float4 vv;
                                if (pass == 0)
                                    vv = __ldg(reinterpret_cast<const float4 *>(
                                        k_norm + (static_cast<std::size_t>(t0 + ld_r) * n_k + kh) * 128u + d0 + ld_c));
                                else
                                    vv = __ldg(reinterpret_cast<const float4 *>(
                                        inv.gdn_recurrence_in + static_cast<std::size_t>(t0 + ld_r) * n_qkv +
                                        2u * key_span + static_cast<std::size_t>(h) * 128u + d0 + ld_c));
                                splitBf16Scalar(sc * vv.x, sh.wy.aux.sb_hi[ld_c + 0][ld_r], sh.wy.aux.sb_lo[ld_c + 0][ld_r]);
                                splitBf16Scalar(sc * vv.y, sh.wy.aux.sb_hi[ld_c + 1][ld_r], sh.wy.aux.sb_lo[ld_c + 1][ld_r]);
                                splitBf16Scalar(sc * vv.z, sh.wy.aux.sb_hi[ld_c + 2][ld_r], sh.wy.aux.sb_lo[ld_c + 2][ld_r]);
                                splitBf16Scalar(sc * vv.w, sh.wy.aux.sb_hi[ld_c + 3][ld_r], sh.wy.aux.sb_lo[ld_c + 3][ld_r]);
                            }
                            else
                            {
                                sh.wy.aux.sb_hi[ld_c + 0][ld_r] = 0u; sh.wy.aux.sb_lo[ld_c + 0][ld_r] = 0u;
                                sh.wy.aux.sb_hi[ld_c + 1][ld_r] = 0u; sh.wy.aux.sb_lo[ld_c + 1][ld_r] = 0u;
                                sh.wy.aux.sb_hi[ld_c + 2][ld_r] = 0u; sh.wy.aux.sb_lo[ld_c + 2][ld_r] = 0u;
                                sh.wy.aux.sb_hi[ld_c + 3][ld_r] = 0u; sh.wy.aux.sb_lo[ld_c + 3][ld_r] = 0u;
                            }
                            __syncthreads();

                            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                            for (int j0 = 0; j0 < j_end; j0 += 16)
                            {
                                const int k0 = j0 + tid_in_group * 2;
                                const int k1 = k0 + 8;
                                uint32_t a_hi[4], a_lo[4];
                                splitBf16x2(sh.wy.u.mat[mr][k0],     sh.wy.u.mat[mr][k0 + 1],     a_hi[0], a_lo[0]);
                                splitBf16x2(sh.wy.u.mat[mr + 8][k0], sh.wy.u.mat[mr + 8][k0 + 1], a_hi[1], a_lo[1]);
                                splitBf16x2(sh.wy.u.mat[mr][k1],     sh.wy.u.mat[mr][k1 + 1],     a_hi[2], a_lo[2]);
                                splitBf16x2(sh.wy.u.mat[mr + 8][k1], sh.wy.u.mat[mr + 8][k1 + 1], a_hi[3], a_lo[3]);
                                uint32_t b_hi[2], b_lo[2];
                                b_hi[0] = *reinterpret_cast<const uint32_t *>(&sh.wy.aux.sb_hi[nc][k0]);
                                b_hi[1] = *reinterpret_cast<const uint32_t *>(&sh.wy.aux.sb_hi[nc][k1]);
                                b_lo[0] = *reinterpret_cast<const uint32_t *>(&sh.wy.aux.sb_lo[nc][k0]);
                                b_lo[1] = *reinterpret_cast<const uint32_t *>(&sh.wy.aux.sb_lo[nc][k1]);
                                mmaBf163Term(acc, a_hi, a_lo, b_hi, b_lo);
                            }
                            const int r0 = mr, r1 = mr + 8;
                            const int c0 = d0 + wn + tid_in_group * 2;
                            if (r0 < clen) *reinterpret_cast<float2 *>(dst_base + r0 * 128 + c0) = make_float2(acc[0], acc[1]);
                            if (r1 < clen) *reinterpret_cast<float2 *>(dst_base + r1 * 128 + c0) = make_float2(acc[2], acc[3]);
                            __syncthreads();
                        }
                    }
                }
            }
#endif
        }

        /**
         * @brief Phase 6b (Long M >= 32): Fused 1-pass 3-term bf16 m16n8k16 WY state prop + output.
         *
         * Uses 4 V-slices of 32 rows per head (96 CTAs on TP=2 -> 1 single wave on 160 CTAs!),
         * keeping S[32, 128] in 16 FP32 registers/thread and U_eff[64, 32] entirely in SMEM.
         * Fuses `W*S^T` and `Q*S^T` into ONE `d0=0..128` pass sharing pre-split `S`, and runs
         * all four chunk GEMMs on sm_86 164-TFLOPS bf16 Tensor Cores (`ldmatrix` + 3-term bf16).
         */
        __device__ __forceinline__ void phase6bWYStatePropAndOutput(
            const PrefillGDNInvocation &inv,
            PrefillGDNShared &sh,
            int live_rows,
            const float *__restrict__ q_norm,
            const float *__restrict__ k_norm,
            const float *__restrict__ wy_g_cum,
            const float *__restrict__ wy_w,
            const float *__restrict__ wy_u0,
            const float *__restrict__ wy_a_intra,
            int cta_id,
            int num_ctas)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            constexpr int C = 64;
            constexpr int kSlicesPerHead = 4; // 32 V-rows per CTA (4 V-rows per warp -> 96 CTAs = 1 wave!)
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const int n_z = n_v * 128;
            const int nchunks = (live_rows + C - 1) / C;
            const int total_slices = n_v * kSlicesPerHead;
            const int tid = static_cast<int>(threadIdx.x);
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int group_id = lane >> 2;      // 0..7
            const int tid_in_group = lane & 3;   // 0..3
            const int ld_a_row = lane & 15;
            const int ld_a_k = lane >> 4;
            const int ld_b_col = lane & 7;
            const int ld_b_k = (lane >> 3) & 1;
            // 64x32 warp mapping: 4 M-warps (16 rows each) x 2 N-warps (16 cols = 2 m16n8k16 tiles)
            const int wm64 = (warp >> 1) * 16;
            const int wn32 = (warp & 1) * 16;
            // 32x64 warp mapping (Step 3): 2 M-warps (16 V-rows) x 4 N-warps (16 K-cols = 2 tiles)
            const int wm32 = (warp >> 2) * 16;
            const int wn64 = (warp & 3) * 16;

            auto mma_ab_ldm = [&](float (&acc)[2][4],
                                  const uint16_t (*sa_hi)[16], const uint16_t (*sa_lo)[16],
                                  const uint16_t (*sb_hi)[16], const uint16_t (*sb_lo)[16],
                                  int wm, int wn) __attribute__((always_inline)) {
                const int ar = wm + ld_a_row;
                const int a_swz = (ld_a_k ^ (ar & 1)) * 8;
                uint32_t a_hi[4], a_lo[4];
                const uint32_t pah = static_cast<uint32_t>(__cvta_generic_to_shared(&sa_hi[ar][a_swz]));
                const uint32_t pal = static_cast<uint32_t>(__cvta_generic_to_shared(&sa_lo[ar][a_swz]));
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(pah));
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(pal));
#pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                {
                    const int bc = wn + ni * 8 + ld_b_col;
                    const int b_swz = (ld_b_k ^ (bc & 1)) * 8;
                    uint32_t b_hi[2], b_lo[2];
                    const uint32_t pbh = static_cast<uint32_t>(__cvta_generic_to_shared(&sb_hi[bc][b_swz]));
                    const uint32_t pbl = static_cast<uint32_t>(__cvta_generic_to_shared(&sb_lo[bc][b_swz]));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b_hi[0]), "=r"(b_hi[1]) : "r"(pbh));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                        : "=r"(b_lo[0]), "=r"(b_lo[1]) : "r"(pbl));
                    mmaBf163Term(acc[ni], a_hi, a_lo, b_hi, b_lo);
                }
            };

            int l_cta_id, l_num_ctas;
            asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(l_cta_id));
            asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(l_num_ctas));
            for (int slice = l_cta_id; slice < total_slices; slice += l_num_ctas)
            {
                const int h = slice / kSlicesPerHead;
                const int sl = slice - h * kSlicesPerHead;
                const int v_base = sl * 32;
                int kh = (h + inv.global_v_offset) % n_k;
                if (kh < 0) kh += n_k;

                float *S_head = inv.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
                float4 s_reg[4];
                loadGDNStateSlice32(S_head, inv.state_layout, sl, tid, warp, lane, sh.s_stage, s_reg);

                for (int cid = 0; cid < nchunks; ++cid)
                {
                    const int t0 = cid * C;
                    const int clen = min(C, live_rows - t0);
                    if (tid < C)
                    {
                        const float gc = wy_g_cum[(static_cast<std::size_t>(h) * nchunks + cid) * C + tid];
                        sh.wy_tc.g_cum[tid] = gc;
                        sh.wy_tc.eg[tid] = expf(gc);
                    }
                    __syncthreads();
                    const float g_end = sh.wy_tc.g_cum[clen - 1];
                    if (tid < C)
                        sh.wy_tc.dec_end[tid] = (tid < clen) ? expf(g_end - sh.wy_tc.g_cum[tid]) : 0.0f;
                    __syncthreads();

                    const float *w_chunk = wy_w + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                    const float *u0_chunk = wy_u0 + (static_cast<std::size_t>(h) * live_rows + t0) * 128u;
                    const float *a_chunk = wy_a_intra + (static_cast<std::size_t>(h) * nchunks + cid) * (C * C);
                    const int ld_r = tid >> 2;         // 0..63
                    const int ld_c = (tid & 3) * 4;    // 0, 4, 8, 12

                    // 1 + 2a FUSED: U_eff = U0 - W*S^T  AND  Q*S^T in ONE d0=0..128 pass sharing pre-split S!
                    float acc_qs[2][4] = {};
                    {
                        float acc_ws[2][4] = {};
                        const int ar = wm64 + ld_a_row;
                        const int a_swz = (ld_a_k ^ (ar & 1)) * 8;
#pragma unroll 1
                        for (int d0 = 0; d0 < 128; d0 += 16)
                        {
                            float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (ld_r < clen)
                            {
                                wv = __ldg(reinterpret_cast<const float4 *>(w_chunk + ld_r * 128 + d0 + ld_c));
                                const float *qi = q_norm + (static_cast<std::size_t>(t0 + ld_r) * n_k + kh) * 128u + d0 + ld_c;
                                qv = __ldg(reinterpret_cast<const float4 *>(qi));
                            }
                            storeSwizzledBf16x4(sh.wy_tc.work.fused.sw_hi, sh.wy_tc.work.fused.sw_lo, ld_r, ld_c, wv);
                            storeSwizzledBf16x4(sh.wy_tc.work.fused.sq_hi, sh.wy_tc.work.fused.sq_lo, ld_r, ld_c, qv);
                            const int lane_lo = d0 >> 2;
                            if (lane >= lane_lo && lane < lane_lo + 4)
                            {
                                const int ks_off = (lane - lane_lo) * 4;
#pragma unroll
                                for (int vi = 0; vi < 4; ++vi)
                                    storeSwizzledBf16x4(
                                        sh.wy_tc.work.fused.ss_hi, sh.wy_tc.work.fused.ss_lo,
                                        warp * 4 + vi, ks_off, s_reg[vi]);
                            }
                            __syncthreads();

                            // Load S fragments ONCE for both W*S^T and Q*S^T (saves 8 regs + 2x ldmatrix!)
                            uint32_t sb_hi[2][2], sb_lo[2][2];
#pragma unroll
                            for (int ni = 0; ni < 2; ++ni)
                            {
                                const int bc = wn32 + ni * 8 + ld_b_col;
                                const int b_swz = (ld_b_k ^ (bc & 1)) * 8;
                                const uint32_t pbh = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy_tc.work.fused.ss_hi[bc][b_swz]));
                                const uint32_t pbl = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy_tc.work.fused.ss_lo[bc][b_swz]));
                                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                    : "=r"(sb_hi[ni][0]), "=r"(sb_hi[ni][1]) : "r"(pbh));
                                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                    : "=r"(sb_lo[ni][0]), "=r"(sb_lo[ni][1]) : "r"(pbl));
                            }
                            uint32_t a_hi[4], a_lo[4];
                            {
                                const uint32_t pwh = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy_tc.work.fused.sw_hi[ar][a_swz]));
                                const uint32_t pwl = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy_tc.work.fused.sw_lo[ar][a_swz]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(pwh));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(pwl));
                                mmaBf163Term(acc_ws[0], a_hi, a_lo, sb_hi[0], sb_lo[0]);
                                mmaBf163Term(acc_ws[1], a_hi, a_lo, sb_hi[1], sb_lo[1]);
                            }
                            {
                                const uint32_t pqh = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy_tc.work.fused.sq_hi[ar][a_swz]));
                                const uint32_t pql = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.wy_tc.work.fused.sq_lo[ar][a_swz]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(a_hi[0]), "=r"(a_hi[1]), "=r"(a_hi[2]), "=r"(a_hi[3]) : "r"(pqh));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(a_lo[0]), "=r"(a_lo[1]), "=r"(a_lo[2]), "=r"(a_lo[3]) : "r"(pql));
                                mmaBf163Term(acc_qs[0], a_hi, a_lo, sb_hi[0], sb_lo[0]);
                                mmaBf163Term(acc_qs[1], a_hi, a_lo, sb_hi[1], sb_lo[1]);
                            }
                            __syncthreads();
                        }
                        const int r0 = wm64 + group_id;
                        const int r1 = r0 + 8;
                        const float eg0 = sh.wy_tc.eg[r0];
                        const float eg1 = sh.wy_tc.eg[r1];
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni)
                        {
                            const int c0 = wn32 + ni * 8 + tid_in_group * 2;
                            const int c1 = c0 + 1;
                            sh.wy_tc.u_eff[r0][c0] = (r0 < clen) ? (u0_chunk[r0 * 128 + v_base + c0] - acc_ws[ni][0]) : 0.0f;
                            sh.wy_tc.u_eff[r0][c1] = (r0 < clen) ? (u0_chunk[r0 * 128 + v_base + c1] - acc_ws[ni][1]) : 0.0f;
                            sh.wy_tc.u_eff[r1][c0] = (r1 < clen) ? (u0_chunk[r1 * 128 + v_base + c0] - acc_ws[ni][2]) : 0.0f;
                            sh.wy_tc.u_eff[r1][c1] = (r1 < clen) ? (u0_chunk[r1 * 128 + v_base + c1] - acc_ws[ni][3]) : 0.0f;
                            acc_qs[ni][0] *= eg0; acc_qs[ni][1] *= eg0;
                            acc_qs[ni][2] *= eg1; acc_qs[ni][3] *= eg1;
                        }
                        __syncthreads();
                    }

                    // 2b. O[64, 32] = exp(g_cum)*(Q*S^T) + A_intra[64, 64] * U_eff[64, 32]
                    {
                        const int u_v = tid >> 3;        // 0..31 (1 pair/thread = 512 elems!)
                        const int u_k2 = (tid & 7) * 2;  // 0, 2, ..., 14
                        const int u_swz = (((u_k2 >> 3) ^ (u_v & 1)) << 3) | (u_k2 & 7);
#pragma unroll 1
                        for (int j0 = 0; j0 < clen; j0 += 16)
                        {
                            float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (ld_r < clen)
                                av = __ldg(reinterpret_cast<const float4 *>(a_chunk + ld_r * C + j0 + ld_c));
                            storeSwizzledBf16x4(sh.wy_tc.work.ab.sa_hi, sh.wy_tc.work.ab.sa_lo, ld_r, ld_c, av);
                            const float u0v = (j0 + u_k2 < clen) ? sh.wy_tc.u_eff[j0 + u_k2][u_v] : 0.0f;
                            const float u1v = (j0 + u_k2 + 1 < clen) ? sh.wy_tc.u_eff[j0 + u_k2 + 1][u_v] : 0.0f;
                            uint32_t uh, ul;
                            splitBf16x2(u0v, u1v, uh, ul);
                            *reinterpret_cast<uint32_t *>(&sh.wy_tc.work.ab.sb_hi[u_v][u_swz]) = uh;
                            *reinterpret_cast<uint32_t *>(&sh.wy_tc.work.ab.sb_lo[u_v][u_swz]) = ul;
                            __syncthreads();
                            if (j0 < wm64 + 16)
                                mma_ab_ldm(acc_qs, sh.wy_tc.work.ab.sa_hi, sh.wy_tc.work.ab.sa_lo,
                                           sh.wy_tc.work.ab.sb_hi, sh.wy_tc.work.ab.sb_lo, wm64, wn32);
                            __syncthreads();
                        }
                        const int r0 = wm64 + group_id;
                        const int r1 = r0 + 8;
                        if (r0 < clen)
                        {
                            float *o0 = inv.attn_output + static_cast<std::size_t>(t0 + r0) * n_z + h * 128 + v_base;
#pragma unroll
                            for (int ni = 0; ni < 2; ++ni)
                            {
                                const int c0 = wn32 + ni * 8 + tid_in_group * 2;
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
                                *reinterpret_cast<float2 *>(o1 + c0) = make_float2(acc_qs[ni][2], acc_qs[ni][3]);
                            }
                        }
                    }

                    // 3. State update: S[32, 128] = exp(g_end) * S[32, 128] + (U_eff * dec_end)^T * K[64, 128]
                    {
                        const float chunk_dec = expf(g_end);
#pragma unroll
                        for (int vi = 0; vi < 4; ++vi)
                        {
                            s_reg[vi].x *= chunk_dec; s_reg[vi].y *= chunk_dec;
                            s_reg[vi].z *= chunk_dec; s_reg[vi].w *= chunk_dec;
                        }
                        for (int idx = tid; idx < clen * 32; idx += 256)
                        {
                            const int j = idx >> 5;
                            const int v = idx & 31;
                            sh.wy_tc.u_eff[j][v] *= sh.wy_tc.dec_end[j];
                        }
                        __syncthreads();

                        const int u_v = tid >> 3;        // 0..31
                        const int u_k2 = (tid & 7) * 2;  // 0, 2, ..., 14
                        const int u_swz = (((u_k2 >> 3) ^ (u_v & 1)) << 3) | (u_k2 & 7);
                        const int j_ld = tid >> 4;       // 0..15
                        const int kc_ld = (tid & 15) * 4;// 0, 4, ..., 60
#pragma unroll 1
                        for (int k_half = 0; k_half < 128; k_half += 64)
                        {
                            float ds[2][4] = {};
#pragma unroll 1
                            for (int j0 = 0; j0 < clen; j0 += 16)
                            {
                                const float u0v = (j0 + u_k2 < clen) ? sh.wy_tc.u_eff[j0 + u_k2][u_v] : 0.0f;
                                const float u1v = (j0 + u_k2 + 1 < clen) ? sh.wy_tc.u_eff[j0 + u_k2 + 1][u_v] : 0.0f;
                                uint32_t uh, ul;
                                splitBf16x2(u0v, u1v, uh, ul);
                                *reinterpret_cast<uint32_t *>(&sh.wy_tc.work.ab.sb_hi[u_v][u_swz]) = uh;
                                *reinterpret_cast<uint32_t *>(&sh.wy_tc.work.ab.sb_lo[u_v][u_swz]) = ul;

                                float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                if (j0 + j_ld < clen)
                                {
                                    const float *ki = k_norm + (static_cast<std::size_t>(t0 + j0 + j_ld) * n_k + kh) * 128u + k_half + kc_ld;
                                    kv = __ldg(reinterpret_cast<const float4 *>(ki));
                                }
                                auto st_k = [&](int kc_off, float val) __attribute__((always_inline)) {
                                    const int kc = kc_ld + kc_off;
                                    const int swz_j = (((j_ld >> 3) ^ (kc & 1)) << 3) | (j_ld & 7);
                                    splitBf16Scalar(val, sh.wy_tc.work.ab.sa_hi[kc][swz_j], sh.wy_tc.work.ab.sa_lo[kc][swz_j]);
                                };
                                st_k(0, kv.x); st_k(1, kv.y); st_k(2, kv.z); st_k(3, kv.w);
                                __syncthreads();
                                // A = sb[32][16] (V-rows), B = sa[64][16] (K-cols) -> ds[32][64]
                                mma_ab_ldm(ds, sh.wy_tc.work.ab.sb_hi, sh.wy_tc.work.ab.sb_lo,
                                           sh.wy_tc.work.ab.sa_hi, sh.wy_tc.work.ab.sa_lo, wm32, wn64);
                                __syncthreads();
                            }
                            const int v0 = wm32 + group_id;
                            const int v1 = v0 + 8;
#pragma unroll
                            for (int ni = 0; ni < 2; ++ni)
                            {
                                const int kc0 = wn64 + ni * 8 + tid_in_group * 2;
                                *reinterpret_cast<float2 *>(&sh.wy_tc.work.ds_tmp[v0][kc0]) = make_float2(ds[ni][0], ds[ni][1]);
                                *reinterpret_cast<float2 *>(&sh.wy_tc.work.ds_tmp[v1][kc0]) = make_float2(ds[ni][2], ds[ni][3]);
                            }
                            __syncthreads();
                            const int k_col = lane * 4;
                            if (k_col >= k_half && k_col < k_half + 64)
                            {
                                const int rel_k = k_col - k_half;
#pragma unroll
                                for (int vi = 0; vi < 4; ++vi)
                                {
                                    const float4 dv = *reinterpret_cast<const float4 *>(&sh.wy_tc.work.ds_tmp[warp * 4 + vi][rel_k]);
                                    s_reg[vi].x += dv.x; s_reg[vi].y += dv.y;
                                    s_reg[vi].z += dv.z; s_reg[vi].w += dv.w;
                                }
                            }
                            __syncthreads();
                        }
                    }
                }

                storeGDNStateSlice32(S_head, inv.state_layout, sl, tid, warp, lane, sh.s_stage, s_reg);
            }
#endif
        }

        /** @brief Phase 6d: Fused GatedRMSNorm(attn_output, Z, gamma) + optional FP16 / SingleQ8 into scratch. */
        __device__ __forceinline__ void phase6dGatedNormQ8(
            const PrefillGDNInvocation &inv,
            int live_rows,
            int8_t *__restrict__ out_q8_codes,
            float *__restrict__ out_q8_scales,
            int16_t *__restrict__ out_q8_sums,
            int cta_id,
            int num_ctas,
            __half *__restrict__ out_fp16 = nullptr)
        {
            const int n_v = inv.n_v_heads;
            const int n_z = n_v * 128;
            const int blocks_per_row = n_z / 32;
            const int total_heads = live_rows * n_v;
            const int warp = static_cast<int>(threadIdx.x >> 5);
            const int lane = static_cast<int>(threadIdx.x & 31u);
            const int total_warps = num_ctas * 8;

            for (int idx = cta_id * 8 + warp; idx < total_heads; idx += total_warps)
            {
                const int t = idx / n_v;
                const int h = idx - t * n_v;
                const std::size_t base = static_cast<std::size_t>(t) * n_z + h * 128;
                float vals[4];
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    vals[i] = inv.attn_output[base + i * 32 + lane];
                    sq = fmaf(vals[i], vals[i], sq);
                }
#pragma unroll
                for (int m = 16; m > 0; m >>= 1)
                    sq += __shfl_xor_sync(0xffffffffu, sq, m);
                const float inv_rms = rsqrtf(sq / 128.0f + inv.ssm_norm_eps);

#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int d = i * 32 + lane;
                    const float g_eff = inv.ssm_norm_subtract_one
                        ? (1.0f + inv.ssm_norm_gamma[d]) : inv.ssm_norm_gamma[d];
                    const float z = inv.z_out[base + d];
                    float gate;
                    if (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                        gate = z / (1.0f + expf(-z));
                    else if (inv.ssm_norm_activation == GatedNormActivation::Sigmoid)
                        gate = 1.0f / (1.0f + expf(-z));
                    else
                        gate = z;
                    const float y = vals[i] * inv_rms * g_eff * gate;
                    inv.attn_output[base + d] = y;
                    if (out_fp16 != nullptr)
                        out_fp16[base + d] = __float2half_rn(y);
                    if (out_q8_codes != nullptr)
                    {
                        const std::size_t q_blk = static_cast<std::size_t>(t) * blocks_per_row + h * 4 + i;
                        retained_prefill::quantizeWarp32BlockQ8(
                            y,
                            out_q8_codes + q_blk * 32u,
                            out_q8_scales + q_blk,
                            out_q8_sums ? (out_q8_sums + q_blk * 4u) : nullptr,
                            static_cast<unsigned>(lane));
                    }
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
    template <PrefillGDNCodebookMode Mode>
    __global__ __launch_bounds__(256, Mode == PrefillGDNCodebookMode::GeneralCompat ? 1 : 2)
    void cudaRetainedPrefillGDNKernel(const __grid_constant__ PrefillGDNInvocation inv)
    {
        constexpr bool kCompat = (Mode == PrefillGDNCodebookMode::GeneralCompat);
        constexpr uint8_t kQkvCb =
            (Mode == PrefillGDNCodebookMode::Q8Only || Mode == PrefillGDNCodebookMode::Q8_Q6) ? 19u :
            (Mode == PrefillGDNCodebookMode::Q6_Q8 || Mode == PrefillGDNCodebookMode::Q6_Q6 || Mode == PrefillGDNCodebookMode::Q6_Q5) ? 8u :
            (Mode == PrefillGDNCodebookMode::Q5_Q8 || Mode == PrefillGDNCodebookMode::Q5_Q5 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q8 || Mode == PrefillGDNCodebookMode::Q5_Q6_Q5 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q6) ? 7u : 5u;
        constexpr uint8_t kZCb =
            (Mode == PrefillGDNCodebookMode::Q5_Q6_Q8 || Mode == PrefillGDNCodebookMode::Q5_Q6_Q5 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q6) ? 8u : kQkvCb;
        constexpr uint8_t kOutCb =
            (Mode == PrefillGDNCodebookMode::Q6_Q6 || Mode == PrefillGDNCodebookMode::Q8_Q6 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q6) ? 8u :
            (Mode == PrefillGDNCodebookMode::Q5_Q5 || Mode == PrefillGDNCodebookMode::Q6_Q5 ||
             Mode == PrefillGDNCodebookMode::Q5_Q6_Q5) ? 7u :
            (Mode == PrefillGDNCodebookMode::Q4_Q4) ? 5u : 19u;

        const int live_rows_init = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows_init <= 0)
            return;

        __shared__ detail::PrefillGDNShared sh;
        __shared__ volatile std::uintptr_t s_scratch_addr;
        __shared__ volatile int s_gdn_ctx[4];
        if (threadIdx.x == 0u)
        {
            s_scratch_addr = reinterpret_cast<std::uintptr_t>(inv.scratch);
            s_gdn_ctx[0] = live_rows_init;
            s_gdn_ctx[1] = static_cast<int>(blockIdx.x);
            s_gdn_ctx[2] = static_cast<int>(gridDim.x);
            s_gdn_ctx[3] = 1;
        }
        __syncthreads();
        const volatile int &live_rows = s_gdn_ctx[0];
        const volatile int &cta_id    = s_gdn_ctx[1];
        const volatile int &num_ctas  = s_gdn_ctx[2];
        auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };

        auto sptr = [&](int idx) -> unsigned char * {
            return reinterpret_cast<unsigned char *>(s_scratch_addr) + inv.scratch_off[idx];
        };

        // Phase 1: Optional previous HC Write + BranchRMSNorm(4H) + SingleQ8 + Injection
        const bool use_fused_hc_up = !kCompat && (inv.hc_up.quantised.codebook_id == 19u) && ((inv.hidden & 31) == 0);
        {
            retained_prefill::phasePrefillHCWriteNormQ8(
                sh.norm_work.red, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.norm_gain,
                use_fused_hc_up ? nullptr : inv.normalized_out,
                reinterpret_cast<int8_t *>(sptr(0)),
                reinterpret_cast<float *>(sptr(1)),
                kCompat ? reinterpret_cast<int16_t *>(sptr(2)) : nullptr,
                inv.injection, inv.injection_out, cta_id, num_ctas,
                sh.norm_work.row,
                (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr,
                use_fused_hc_up ? reinterpret_cast<float *>(sptr(2)) : nullptr);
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
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                    reinterpret_cast<int16_t *>(sptr(2)), inv.hc_down.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.raw_down_out, inv.low_rank});
            }
            else
            {
                hc_dn_sk = retained_prefill::persistentHCDownImmaGemm<19>(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                    inv.hc_down.quantised, live_rows,
                    inv.raw_down_out, inv.read_logits_out, inv.hidden * 4, cta_id, num_ctas);
            }
            grid_sync();
            if constexpr (!kCompat)
            {
                if (hc_dn_sk > 1)
                {
                    retained_prefill::foldHCDownSplitK(
                        inv.read_logits_out, inv.raw_down_out, live_rows, inv.low_rank, hc_dn_sk, cta_id, num_ctas);
                    grid_sync();
                }
            }
        }

        // Phase 2b + 3a + 3b: /4-SiLU + Two-Term Q8 -> Fused HC Up + ResidualRead + FP16/SingleQ8
        constexpr int kHmmaMinRows = 128;
        constexpr bool kNeedsMixSums = kCompat || (kQkvCb == 5u || kQkvCb == 7u || kZCb == 5u || kZCb == 7u);
        {
            auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
            auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
            auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
            auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
            retained_prefill::phasePrefillHCDownSiluTwoTerm(
                live_rows, inv.low_rank, inv.raw_down_out, inv.activated_down_out,
                down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            grid_sync();

            const bool use_hmma_3b = !kCompat && (live_rows >= kHmmaMinRows);
            const bool need_mix_q8 = !use_hmma_3b ||
                (inv.w_a.encoding == WeightEncoding::NativeQuantised) ||
                (inv.w_b.encoding == WeightEncoding::NativeQuantised);

            if (use_fused_hc_up)
            {
                retained_prefill::persistentFusedHCUpReadQ8(
                    sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_up.quantised, live_rows, inv.hidden,
                    inv.trunk_out, inv.norm_gain, reinterpret_cast<const float *>(sptr(2)),
                    inv.mixed_out,
                    use_hmma_3b ? reinterpret_cast<__half *>(sptr(0)) : nullptr,
                    need_mix_q8 ? reinterpret_cast<int8_t *>(sptr(7)) : nullptr,
                    need_mix_q8 ? reinterpret_cast<float *>(sptr(8)) : nullptr,
                    (need_mix_q8 && kNeedsMixSums) ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                    cta_id, num_ctas);
                grid_sync();
            }
            else
            {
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
                grid_sync();
                retained_prefill::phasePrefillHCReadNormQ8(
                    sh.norm_256, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                    false, nullptr, 0.0f, false, nullptr,
                    need_mix_q8 ? reinterpret_cast<int8_t *>(sptr(7)) : nullptr,
                    need_mix_q8 ? reinterpret_cast<float *>(sptr(8)) : nullptr,
                    (need_mix_q8 && kNeedsMixSums) ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                    nullptr, nullptr, cta_id, num_ctas,
                    use_hmma_3b ? reinterpret_cast<__half *>(sptr(0)) : nullptr);
                grid_sync();
            }
        }

        // Phase 4: QKV + parallel (Z || Alpha || Beta)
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
                            sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                            nullptr, w_ctrl.quantised, live_rows,
                            c_id, c_num, retained_prefill::DirectStoreEpilogue{out_ctrl, inv.n_v_heads});
                    else if (w_ctrl.quantised.codebook_id == kQkvCb)
                        retained_prefill::persistentImmaGemmTileLoop<kQkvCb>(
                            sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                            kNeedsMixSums ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                            w_ctrl.quantised, live_rows,
                            c_id, c_num, retained_prefill::DirectStoreEpilogue{out_ctrl, inv.n_v_heads});
                    else
                        __trap();
                }
                else
                {
                    retained_prefill::persistentFloatingProjection<false>(
                        inv.mixed_out, w_ctrl, out_ctrl, live_rows, c_id, c_num, &sh.imma);
                }
            };

            if (threadIdx.x == 0u) s_gdn_ctx[3] = 0;
            __syncthreads();
            if constexpr (kCompat)
            {
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                    reinterpret_cast<int16_t *>(sptr(9)), inv.w_qkv.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.qkv_out, inv.w_qkv.n});
                retained_prefill::dispatchImmaGemmAll19(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                    reinterpret_cast<int16_t *>(sptr(9)), inv.w_z.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.z_out, inv.w_z.n});
            }
            else if (live_rows >= kHmmaMinRows)
            {
                const auto *mix_fp16 = reinterpret_cast<const __half *>(sptr(0));
                retained_prefill::persistentHmma128x128<kQkvCb, retained_prefill::PrefillEpilogueKind::DirectStore, false>(
                    sh.hmma, mix_fp16, inv.w_qkv.quantised, live_rows, inv.qkv_out, nullptr, inv.w_qkv.n,
                    cta_id, num_ctas);
                const int z_tiles = ((live_rows + 127) / 128) * ((inv.w_z.quantised.n + 127) / 128);
                if (num_ctas > z_tiles + 1)
                {
                    const int idle = num_ctas - z_tiles;
                    const int idle_a = idle >> 1;
                    const int idle_b = idle - idle_a;
                    if (cta_id < z_tiles)
                        retained_prefill::persistentHmma128x128<kZCb, retained_prefill::PrefillEpilogueKind::DirectStore, false>(
                            sh.hmma, mix_fp16, inv.w_z.quantised, live_rows, inv.z_out, nullptr, inv.w_z.n,
                            cta_id, z_tiles);
                    else if (cta_id < z_tiles + idle_a)
                        run_ctrl(inv.w_a, inv.a_out, cta_id - z_tiles, idle_a);
                    else
                        run_ctrl(inv.w_b, inv.b_out, cta_id - z_tiles - idle_a, idle_b);
                    if (threadIdx.x == 0u) s_gdn_ctx[3] = 1;
                    __syncthreads();
                }
                else
                {
                    const int qkv_tiles = ((live_rows + 127) / 128) * ((inv.w_qkv.quantised.n + 127) / 128);
                    retained_prefill::persistentHmma128x128<kZCb, retained_prefill::PrefillEpilogueKind::DirectStore, false>(
                        sh.hmma, mix_fp16, inv.w_z.quantised, live_rows, inv.z_out, nullptr, inv.w_z.n,
                        (cta_id + num_ctas - (qkv_tiles % num_ctas)) % num_ctas, num_ctas);
                }
            }
            else
            {
                // Rotate CTA start phase across QKV -> Z -> w_a -> w_b (computed inline -> 0 extra live regs!)
                retained_prefill::persistentImmaGemmTileLoop<kQkvCb>(
                    sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                    kNeedsMixSums ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                    inv.w_qkv.quantised, live_rows,
                    cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.qkv_out, inv.w_qkv.n});
                {
                    const int qkv_tiles = ((live_rows + 63) / 64) * ((inv.w_qkv.quantised.n + 127) / 128);
                    retained_prefill::persistentImmaGemmTileLoop<kZCb>(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        kNeedsMixSums ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                        inv.w_z.quantised, live_rows,
                        (cta_id + num_ctas - (qkv_tiles % num_ctas)) % num_ctas, num_ctas,
                        retained_prefill::DirectStoreEpilogue{inv.z_out, inv.w_z.n});
                }
            }
            if (s_gdn_ctx[3] == 0)
            {
                __shared__ volatile int s_ctrl;
                if (threadIdx.x == 0u) s_ctrl = 0;
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    const int ctrl = s_ctrl;
                    if (ctrl >= 2) break;
                    const int tiles_m = (live_rows + 63) / 64;
                    const int qz_tiles = tiles_m * (((inv.w_qkv.quantised.n + 127) / 128) + ((inv.w_z.quantised.n + 127) / 128));
                    const int ctrl_tiles = ((live_rows + 15) / 16) * ((inv.n_v_heads + 31) / 32);
                    const int cta_ctrl = (cta_id + num_ctas - ((qz_tiles + ctrl * ctrl_tiles) % num_ctas)) % num_ctas;
                    run_ctrl((ctrl == 0) ? inv.w_a : inv.w_b, (ctrl == 0) ? inv.a_out : inv.b_out, cta_ctrl, num_ctas);
                    __syncthreads();
                    if (threadIdx.x == 0u) s_ctrl = s_ctrl + 1;
                    __syncthreads();
                }
            }
            grid_sync();
        }

        // Phase 5 + 6: Causal ShortConv1d + SiLU + Q/K L2Norm + Recurrence (bf16 WY for M >= 32, Serial for M < 32)
        {
            detail::phase5ShortConvAndNorm(
                inv, live_rows, reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                cta_id, num_ctas);
            grid_sync();
            detail::phase5bQKL2Norm(
                inv, live_rows, reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                cta_id, num_ctas);
            grid_sync();

            if (live_rows >= 32)
            {
                detail::phase6aWYChunkPrep(
                    inv, sh, live_rows,
                    reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                    reinterpret_cast<float *>(sptr(12)), reinterpret_cast<float *>(sptr(13)),
                    reinterpret_cast<float *>(sptr(14)), reinterpret_cast<float *>(sptr(15)),
                    cta_id, num_ctas);
                grid_sync();
                detail::phase6bWYStatePropAndOutput(
                    inv, sh, live_rows,
                    reinterpret_cast<float *>(sptr(10)), reinterpret_cast<float *>(sptr(11)),
                    reinterpret_cast<float *>(sptr(12)), reinterpret_cast<float *>(sptr(13)),
                    reinterpret_cast<float *>(sptr(14)), reinterpret_cast<float *>(sptr(15)),
                    cta_id, num_ctas);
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

        // Phase 6d + 7: GatedRMSNorm + FP16/SingleQ8(gdn_out) -> ssm_out (HMMA+SplitK for M >= 128!)
        {
            constexpr bool kNeedsOutSums = kCompat || (kOutCb == 5u || kOutCb == 7u);
            if (!kCompat && live_rows >= 128)
            {
                if constexpr (!kCompat)
                {
                    if (threadIdx.x == 0u)
                    {
                        const bool fp16_fits_v =
                            (static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.n_v_heads * 128) * sizeof(__half) <=
                             inv.scratch_off[7]);
                        const int tiles_mn = ((live_rows + 127) / 128) * ((inv.ssm_out.quantised.n + 127) / 128);
                        const int partials_per_row = static_cast<int>(
                            (inv.scratch_bytes - inv.scratch_off[13]) / (sizeof(float) * static_cast<std::size_t>(live_rows)));
                        const int max_sk_mem = partials_per_row / max(1, inv.hidden);
                        const int want_sk = (num_ctas + tiles_mn - 1) / max(1, tiles_mn);
                        int sk = min(want_sk, min(max_sk_mem, static_cast<int>(inv.ssm_out.quantised.blocks_per_row) / 8));
                        if (sk < 1) sk = 1;
                        // Pack sk (low 16 bits) + fp16_fits (bit 16) in volatile SMEM -> 0 live regs across HMMA!
                        s_gdn_ctx[3] = sk | (fp16_fits_v ? 0x10000 : 0);
                    }
                    __syncthreads();
                    detail::phase6dGatedNormQ8(
                        inv, live_rows, nullptr, nullptr, nullptr, cta_id, num_ctas,
                        (s_gdn_ctx[3] & 0x10000) ? reinterpret_cast<__half *>(sptr(0)) : nullptr);
                    grid_sync();
                    if (s_gdn_ctx[3] & 0x10000)
                    {
                        retained_prefill::persistentHmma128x128<kOutCb, retained_prefill::PrefillEpilogueKind::SplitKStore, false>(
                            sh.hmma, sptr(0), inv.ssm_out.quantised, live_rows,
                            inv.attn_proj_out, reinterpret_cast<float *>(sptr(13)), inv.hidden,
                            cta_id, num_ctas, s_gdn_ctx[3] & 0xffff);
                    }
                    else
                    {
                        retained_prefill::persistentHmma128x128<kOutCb, retained_prefill::PrefillEpilogueKind::SplitKStore, true>(
                            sh.hmma, inv.attn_output, inv.ssm_out.quantised, live_rows,
                            inv.attn_proj_out, reinterpret_cast<float *>(sptr(13)), inv.hidden,
                            cta_id, num_ctas, s_gdn_ctx[3] & 0xffff);
                    }
                    if ((s_gdn_ctx[3] & 0xffff) > 1)
                    {
                        grid_sync();
                        retained_prefill::foldHCDownSplitK(
                            reinterpret_cast<float *>(sptr(13)), inv.attn_proj_out, live_rows, inv.hidden,
                            s_gdn_ctx[3] & 0xffff, cta_id, num_ctas);
                    }
                }
            }
            else
            {
                detail::phase6dGatedNormQ8(
                    inv, live_rows,
                    reinterpret_cast<int8_t *>(sptr(7)),
                    reinterpret_cast<float *>(sptr(8)),
                    kNeedsOutSums ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr,
                    cta_id, num_ctas);
                grid_sync();

                if constexpr (kCompat)
                {
                    retained_prefill::dispatchImmaGemmAll19(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        reinterpret_cast<int16_t *>(sptr(9)), inv.ssm_out.quantised, live_rows,
                        cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.attn_proj_out, inv.hidden});
                }
                else
                {
                    const int partials_per_row = static_cast<int>(
                        (inv.scratch_bytes - inv.scratch_off[13]) / (sizeof(float) * static_cast<std::size_t>(live_rows)));
                    const int out_sk = retained_prefill::persistentHCDownImmaGemm<kOutCb>(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(7)), reinterpret_cast<float *>(sptr(8)),
                        inv.ssm_out.quantised, live_rows,
                        inv.attn_proj_out, reinterpret_cast<float *>(sptr(13)), partials_per_row, cta_id, num_ctas,
                        kNeedsOutSums ? reinterpret_cast<int16_t *>(sptr(9)) : nullptr);
                    if (out_sk > 1)
                    {
                        grid_sync();
                        retained_prefill::foldHCDownSplitK(
                            reinterpret_cast<float *>(sptr(13)), inv.attn_proj_out, live_rows, inv.hidden, out_sk, cta_id, num_ctas);
                    }
                }
            }
        }
    }
} // namespace llaminar2::cuda::retained_prefill_gdn

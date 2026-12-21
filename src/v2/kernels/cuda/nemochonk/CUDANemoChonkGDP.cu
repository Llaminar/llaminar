/**
 * @file CUDANemoChonkGDP.cu
 * @brief Persistent cooperative CUDA megakernel for NemoChonk Gated DeltaProduct (P=3).
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "CUDANemoChonkMegakernels.h"
#include "CUDANemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::cuda::nemochonk
{
    namespace
    {
        constexpr int kGDPThreads = 256;

        /**
         * @brief Zero-barrier warp32 (`hl * dv` warps) register-resident 3-step Householder GDP recurrence,
         *        (prefill uses the CTA-coalesced SMEM-staged B=8 timestep recurrence below).
         */
        template <bool kPrefill = false>
        __device__ __forceinline__ void cooperativeGDPRecurrence(
            cg::grid_group &grid,
            const GDPMegakernelInvocation &inv,
            int M,
            NemoChonkCUDAPrefillShared *s_gemm = nullptr)
        {
            const int hl = inv.h_local;
            const int dk = inv.d_k; // 128
            const int H = inv.d_model;

            // 1. Single flat float4 L2-normalization across all 4 contiguous buffers (q, k0, k1, k2)
            //    PLUS parallel precomputation of decay `exp(g)` & sigmoid(beta[0..2])
            //    (sm_86 measurement: the serial SMEM-staged recurrence below beats chunkwise WY at TP=2, hl=12:
            //     2.20 vs 2.71 ms/layer at M=512, so CUDA keeps the zero-barrier serial path.)
            {
                float *q_base = static_cast<float *>(inv.scratch) + static_cast<size_t>(M) * H;
                const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
                const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
                const int warp_id = gtid >> 5;
                const int total_warps = gstride >> 5;
                const int lane = static_cast<int>(threadIdx.x) & 31;
                const float q_scale = rsqrtf(static_cast<float>(dk));
                const int total_vecs = M * hl;
                const int total_4 = 4 * total_vecs;
#pragma unroll 1
                for (int idx = warp_id; idx < total_4; idx += total_warps)
                {
                    const int b = idx / total_vecs;
                    float4 *v4 = reinterpret_cast<float4 *>(q_base + static_cast<size_t>(idx) * dk);
                    const float4 x = v4[lane];
                    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
                    ss = warpReduceSum(ss);
                    const float inv_n = ((b == 0) ? q_scale : 1.0f) * rsqrtf(fmaxf(ss, 1e-12f));
                    v4[lane] = make_float4(x.x * inv_n, x.y * inv_n, x.z * inv_n, x.w * inv_n);
                }
                const int alpha_off = M * (4 * hl * dk + 4 * hl * inv.d_v);
#pragma unroll 1
                for (int idx = gtid; idx < total_vecs; idx += gstride)
                {
                    const int head = idx % hl;
                    float g = softplusExact(q_base[alpha_off + idx] + __ldg(inv.ssm_dt_bias + head)) * __ldg(inv.ssm_a + head);
                    if (inv.decay_min < 0.0f)
                        g = fmaxf(inv.decay_min, fminf(0.0f, g));
                    q_base[alpha_off + idx] = expf(g);
                }
                const int total_b3 = 3 * total_vecs;
                float *beta_base = q_base + alpha_off + total_vecs;
#pragma unroll 1
                for (int idx = gtid; idx < total_b3; idx += gstride)
                {
                    beta_base[idx] = 1.0f / (1.0f + expf(-beta_base[idx]));
                }
            }
            grid.sync();

            // 2a. CTA-coalesced SMEM-staged B=8 timestep recurrence for Prefill (16x less q/k0..2 DRAM traffic, 1-wave, 2x warp ILP, 0-ULP!)
            if constexpr (kPrefill)
            {
                if (s_gemm != nullptr && M >= 8 && inv.d_k == 128 && inv.d_v == 64)
                {
                    // Overlay [8 timesteps][4 buffers (q,k0,k1,k2)][128 floats] = 16 KB inside dead s_gemm!
                    float (*s_qk)[4][128] = reinterpret_cast<float (*)[4][128]>(s_gemm);
                    const int tid = static_cast<int>(threadIdx.x);
                    const int warp = tid >> 5;      // 0..7
                    const int lane = tid & 31;      // 0..31
                    const int d0 = lane << 2;
                    const int qd = hl * 128;
                    const int vd = hl * 64;
                    const int alpha_off = M * (4 * qd + 4 * vd);
                    float *q_base = static_cast<float *>(inv.scratch) + static_cast<size_t>(M) * H;
                    const int total_tiles = hl * 4; // 4 CTAs/head x 16 v_idx/CTA = 48 CTAs on TP=2 (1 wave!)

#pragma unroll 1
                    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x))
                    {
                        const int head = tile >> 2;
                        const int v_base = (tile & 3) * 16;
                        const int vA = v_base + warp * 2;
                        const int vB = vA + 1;
                        const int s_head_off = head * 128 * 64;
                        float sA0 = inv.ssm_state[s_head_off + (d0 + 0) * 64 + vA];
                        float sA1 = inv.ssm_state[s_head_off + (d0 + 1) * 64 + vA];
                        float sA2 = inv.ssm_state[s_head_off + (d0 + 2) * 64 + vA];
                        float sA3 = inv.ssm_state[s_head_off + (d0 + 3) * 64 + vA];
                        float sB0 = inv.ssm_state[s_head_off + (d0 + 0) * 64 + vB];
                        float sB1 = inv.ssm_state[s_head_off + (d0 + 1) * 64 + vB];
                        float sB2 = inv.ssm_state[s_head_off + (d0 + 2) * 64 + vB];
                        float sB3 = inv.ssm_state[s_head_off + (d0 + 3) * 64 + vB];

#pragma unroll 1
                        for (int t0 = 0; t0 < M; t0 += 8)
                        {
                            const int nb_t = min(8, M - t0);
                            // 256 threads load nb_t * 4 * 32 float4s (at most 4 float4s/thread, 100% coalesced!)
                            const int total_f4 = nb_t * 128;
                            for (int idx = tid; idx < total_f4; idx += 256)
                            {
                                const int b = idx >> 7;
                                const int buf = (idx >> 5) & 3;
                                const int f4_i = idx & 31;
                                const float4 *src = reinterpret_cast<const float4 *>(
                                    q_base + static_cast<size_t>(buf) * M * qd + static_cast<size_t>(t0 + b) * qd + head * 128);
                                reinterpret_cast<float4 *>(s_qk[b][buf])[f4_i] = __ldg(src + f4_i);
                            }
                            __syncthreads();

#pragma unroll 1
                            for (int b = 0; b < nb_t; ++b)
                            {
                                const int t = t0 + b;
                                const int b_off = t * hl + head;
                                const float decay = __ldg(q_base + alpha_off + b_off);
                                sA0 *= decay; sA1 *= decay; sA2 *= decay; sA3 *= decay;
                                sB0 *= decay; sB1 *= decay; sB2 *= decay; sB3 *= decay;

                                const int v_offA = t * vd + head * 64 + vA;
                                const int v_offB = v_offA + 1;

#pragma unroll 1
                                for (int r = 0; r < 3; ++r)
                                {
                                    const float4 kv = *reinterpret_cast<const float4 *>(&s_qk[b][r + 1][d0]);
                                    float pA = fmaf(sA3, kv.w, fmaf(sA2, kv.z, fmaf(sA1, kv.y, sA0 * kv.x)));
                                    float pB = fmaf(sB3, kv.w, fmaf(sB2, kv.z, fmaf(sB1, kv.y, sB0 * kv.x)));
                                    // Interleaved dual warpReduceSum (2x ILP hides shuffle latency!)
                                    pA += __shfl_xor_sync(0xffffffffu, pA, 16);
                                    pB += __shfl_xor_sync(0xffffffffu, pB, 16);
                                    pA += __shfl_xor_sync(0xffffffffu, pA, 8);
                                    pB += __shfl_xor_sync(0xffffffffu, pB, 8);
                                    pA += __shfl_xor_sync(0xffffffffu, pA, 4);
                                    pB += __shfl_xor_sync(0xffffffffu, pB, 4);
                                    pA += __shfl_xor_sync(0xffffffffu, pA, 2);
                                    pB += __shfl_xor_sync(0xffffffffu, pB, 2);
                                    pA += __shfl_xor_sync(0xffffffffu, pA, 1);
                                    pB += __shfl_xor_sync(0xffffffffu, pB, 1);
                                    const float beta_val = __ldg(q_base + alpha_off + (r + 1) * M * hl + b_off);
                                    const float *v_r = q_base + M * (4 * qd + r * vd);
                                    const float dA = (__ldg(v_r + v_offA) - pA) * beta_val;
                                    const float dB = (__ldg(v_r + v_offB) - pB) * beta_val;
                                    sA0 = fmaf(kv.x, dA, sA0); sA1 = fmaf(kv.y, dA, sA1);
                                    sA2 = fmaf(kv.z, dA, sA2); sA3 = fmaf(kv.w, dA, sA3);
                                    sB0 = fmaf(kv.x, dB, sB0); sB1 = fmaf(kv.y, dB, sB1);
                                    sB2 = fmaf(kv.z, dB, sB2); sB3 = fmaf(kv.w, dB, sB3);
                                }
                                const float4 qv = *reinterpret_cast<const float4 *>(&s_qk[b][0][d0]);
                                float oA = fmaf(sA3, qv.w, fmaf(sA2, qv.z, fmaf(sA1, qv.y, sA0 * qv.x)));
                                float oB = fmaf(sB3, qv.w, fmaf(sB2, qv.z, fmaf(sB1, qv.y, sB0 * qv.x)));
                                oA += __shfl_xor_sync(0xffffffffu, oA, 16);
                                oB += __shfl_xor_sync(0xffffffffu, oB, 16);
                                oA += __shfl_xor_sync(0xffffffffu, oA, 8);
                                oB += __shfl_xor_sync(0xffffffffu, oB, 8);
                                oA += __shfl_xor_sync(0xffffffffu, oA, 4);
                                oB += __shfl_xor_sync(0xffffffffu, oB, 4);
                                oA += __shfl_xor_sync(0xffffffffu, oA, 2);
                                oB += __shfl_xor_sync(0xffffffffu, oB, 2);
                                oA += __shfl_xor_sync(0xffffffffu, oA, 1);
                                oB += __shfl_xor_sync(0xffffffffu, oB, 1);
                                if (lane == 0)
                                {
                                    const float *gb = q_base + M * (4 * qd + 3 * vd);
                                    float *out_b = q_base + alpha_off + 4 * M * hl;
                                    out_b[v_offA] = oA * siluExact(__ldg(gb + v_offA));
                                    out_b[v_offB] = oB * siluExact(__ldg(gb + v_offB));
                                }
                                if (inv.save_mtp_snapshot && inv.ssm_snapshot)
                                {
                                    const size_t snap_off = (static_cast<size_t>(t) * hl + head) * 128 * 64;
                                    inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 0) * 64 + vA] = sA0;
                                    inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 1) * 64 + vA] = sA1;
                                    inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 2) * 64 + vA] = sA2;
                                    inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 3) * 64 + vA] = sA3;
                                    inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 0) * 64 + vB] = sB0;
                                    inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 1) * 64 + vB] = sB1;
                                    inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 2) * 64 + vB] = sB2;
                                    inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 3) * 64 + vB] = sB3;
                                }
                            }
                            __syncthreads();
                        }

                        inv.ssm_state[s_head_off + (d0 + 0) * 64 + vA] = sA0;
                        inv.ssm_state[s_head_off + (d0 + 1) * 64 + vA] = sA1;
                        inv.ssm_state[s_head_off + (d0 + 2) * 64 + vA] = sA2;
                        inv.ssm_state[s_head_off + (d0 + 3) * 64 + vA] = sA3;
                        inv.ssm_state[s_head_off + (d0 + 0) * 64 + vB] = sB0;
                        inv.ssm_state[s_head_off + (d0 + 1) * 64 + vB] = sB1;
                        inv.ssm_state[s_head_off + (d0 + 2) * 64 + vB] = sB2;
                        inv.ssm_state[s_head_off + (d0 + 3) * 64 + vB] = sB3;
                    }
                    return;
                }
            }

            // 2b. Zero-barrier warp32 recurrence: 1 warp per (head, v_idx) -> hl * dv = 768 warps on TP=2!
            // Zero expf/log1pf inside inner loop -> 3x faster M=512 prefill and lower reg pressure!
            const int total_state_cols = inv.h_local * inv.d_v;
            const int init_warp = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) >> 5;
            const int step_warp = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
#pragma unroll 1
            for (int col_idx = init_warp; col_idx < total_state_cols; col_idx += step_warp)
            {
                const int d0 = (static_cast<int>(threadIdx.x) & 31) << 2;
                const int head = col_idx / inv.d_v;
                const int v_idx = col_idx - head * inv.d_v;
                const int s_head_off = head * inv.d_k * inv.d_v;
                float s0 = inv.ssm_state[s_head_off + (d0 + 0) * inv.d_v + v_idx];
                float s1 = inv.ssm_state[s_head_off + (d0 + 1) * inv.d_v + v_idx];
                float s2 = inv.ssm_state[s_head_off + (d0 + 2) * inv.d_v + v_idx];
                float s3 = inv.ssm_state[s_head_off + (d0 + 3) * inv.d_v + v_idx];

#pragma unroll 1
                for (int t = 0; t < M; ++t)
                {
                    float *q_base = static_cast<float *>(inv.scratch) + static_cast<size_t>(M) * inv.d_model;
                    const int qd = inv.h_local * inv.d_k;
                    const int vd = inv.h_local * inv.d_v;
                    const int alpha_off = M * (4 * qd + 4 * vd);
                    const int b_off = t * inv.h_local + head;
                    const float decay = __ldg(q_base + alpha_off + b_off);
                    s0 *= decay;
                    s1 *= decay;
                    s2 *= decay;
                    s3 *= decay;

                    const int qk_base = t * qd + head * inv.d_k;
                    const int v_off = t * vd + head * inv.d_v + v_idx;

#pragma unroll 1
                    for (int r = 0; r < 3; ++r)
                    {
                        const float4 kv = __ldg(reinterpret_cast<const float4 *>(q_base + (r + 1) * M * qd + qk_base + d0));
                        float p = fmaf(s3, kv.w, fmaf(s2, kv.z, fmaf(s1, kv.y, s0 * kv.x)));
                        p = warpReduceSum(p);
                        const float beta_val = __ldg(q_base + alpha_off + (r + 1) * M * inv.h_local + b_off);
                        const float delta = (__ldg(q_base + M * (4 * qd + r * vd) + v_off) - p) * beta_val;
                        s0 = fmaf(kv.x, delta, s0);
                        s1 = fmaf(kv.y, delta, s1);
                        s2 = fmaf(kv.z, delta, s2);
                        s3 = fmaf(kv.w, delta, s3);
                    }
                    const float4 qv = __ldg(reinterpret_cast<const float4 *>(q_base + qk_base + d0));
                    float o = fmaf(s3, qv.w, fmaf(s2, qv.z, fmaf(s1, qv.y, s0 * qv.x)));
                    o = warpReduceSum(o);
                    if ((static_cast<int>(threadIdx.x) & 31) == 0)
                        q_base[alpha_off + 4 * M * inv.h_local + v_off] = o * siluExact(__ldg(q_base + M * (4 * qd + 3 * vd) + v_off));
                    if (inv.save_mtp_snapshot && inv.ssm_snapshot)
                    {
                        const size_t snap_off = (static_cast<size_t>(t) * inv.h_local + head) * inv.d_k * inv.d_v;
                        inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 0) * inv.d_v + v_idx] = s0;
                        inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 1) * inv.d_v + v_idx] = s1;
                        inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 2) * inv.d_v + v_idx] = s2;
                        inv.ssm_snapshot[snap_off + static_cast<size_t>(d0 + 3) * inv.d_v + v_idx] = s3;
                    }
                }

                inv.ssm_state[s_head_off + (d0 + 0) * inv.d_v + v_idx] = s0;
                inv.ssm_state[s_head_off + (d0 + 1) * inv.d_v + v_idx] = s1;
                inv.ssm_state[s_head_off + (d0 + 2) * inv.d_v + v_idx] = s2;
                inv.ssm_state[s_head_off + (d0 + 3) * inv.d_v + v_idx] = s3;
            }
        }

        template <bool kPrefill, bool kFastOnly>
        __device__ __forceinline__ void runNemoChonkGDPBody(
            const GDPMegakernelInvocation &inv,
            float *s_reduce,
            NemoChonkCUDAPrefillShared *s_gemm,
            BatchQ8ProjSlotCUDA *s_projs,
            int *s_all_q8)
        {
            cg::grid_group grid = cg::this_grid();

            int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
            if (M <= 0)
                return;

            const int H = inv.d_model;
            const int hl = inv.h_local;
            const int dk = inv.d_k;
            const int dv = inv.d_v;
            const int q_dim = hl * dk;
            const int v_dim = hl * dv;
            const int local_ch = q_dim + 3 * (q_dim + v_dim);

            // Derive scratch sub-pointers on demand to avoid holding 14x 64-bit pointers in registers!
            auto cur_ptr   = [&]() -> float * { return static_cast<float *>(inv.scratch); };
            auto q_ptr     = [&]() -> float * { return cur_ptr() + static_cast<size_t>(M) * H; };
            auto k_ptr     = [&](int p) -> float * { return q_ptr() + static_cast<size_t>(M) * q_dim * (1 + p); };
            auto v_ptr     = [&](int p) -> float * { return q_ptr() + static_cast<size_t>(M) * (4 * q_dim + p * v_dim); };
            auto gate_ptr  = [&]() -> float * { return q_ptr() + static_cast<size_t>(M) * (4 * q_dim + 3 * v_dim); };
            auto alpha_ptr = [&]() -> float * { return gate_ptr() + static_cast<size_t>(M) * v_dim; };
            auto beta_ptr  = [&](int p) -> float * { return alpha_ptr() + static_cast<size_t>(M) * hl * (1 + p); };
            auto gdp_ptr   = [&]() -> float * { return alpha_ptr() + static_cast<size_t>(M) * (4 * hl); };
            auto q8_codes_ptr = [&]() -> int8_t * { return alignUp16Ptr<int8_t>(gdp_ptr() + static_cast<size_t>(M) * v_dim); };
            auto q8_scales_ptr = [&]() -> float * {
                const int max_k = max(H, v_dim);
                return alignUp16Ptr<float>(q8_codes_ptr() + static_cast<size_t>(M) * max_k);
            };
            auto q8_sums_ptr = [&]() -> int32_t * {
                const int max_nb = max(H, v_dim) >> 5;
                return alignUp16Ptr<int32_t>(q8_scales_ptr() + static_cast<size_t>(M) * max_nb);
            };

            // 1-3. Fused previous-layer epilogue + 12-CTA/row Wide-Res read/RMSNorm + Q8 quantization + fused shortcut norm!
            if constexpr (!kPrefill)
            {
                float *norm_ss = (inv.scratch_bytes >= 2048u)
                                     ? reinterpret_cast<float *>(static_cast<uint8_t *>(inv.scratch) + (inv.scratch_bytes - 2048u))
                                     : nullptr;
                const float *sc_rw = inv.has_moe_shortcut ? inv.hc_moe_read : nullptr;
                const float *sc_nw = inv.has_moe_shortcut ? inv.ffn_pre_exp_norm_w : nullptr;
                float *sc_out = inv.has_moe_shortcut ? inv.shortcut_out : nullptr;
                if (inv.prev_epilogue.kind == PrevEpilogueKind::PlainWideResWrite ||
                    inv.prev_epilogue.kind == PrevEpilogueKind::None)
                {
                    cooperativeFusedWideResWriteReadNormQuantQ8CUDA(
                        inv.streams,
                        inv.prev_epilogue.kind == PrevEpilogueKind::PlainWideResWrite ? inv.prev_epilogue.hc_mix : nullptr,
                        inv.prev_epilogue.hc_write,
                        inv.prev_epilogue.prev_ar_buf,
                        inv.hc_attn_read, inv.attn_norm_w,
                        cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), kFastOnly ? nullptr : q8_sums_ptr(),
                        M, H, inv.rms_eps, s_reduce, &grid, norm_ss, sc_rw, sc_nw, sc_out);
                }
                else
                {
                    const bool defer_wr = (inv.prev_epilogue.kind == PrevEpilogueKind::MoELatentUpWideResWrite);
                    cooperativePrevEpilogue<kPrefill, kFastOnly, (!kPrefill && kFastOnly)>(
                        grid, inv.prev_epilogue, inv.streams, M, H, 768, cur_ptr(), s_reduce, s_gemm, norm_ss, defer_wr);
                    cooperativeFusedWideResWriteReadNormQuantQ8CUDA(
                        inv.streams,
                        defer_wr ? inv.prev_epilogue.hc_mix : nullptr,
                        defer_wr ? inv.prev_epilogue.hc_write : nullptr,
                        defer_wr ? (cur_ptr() + static_cast<size_t>(M) * H) : nullptr,
                        inv.hc_attn_read, inv.attn_norm_w,
                        cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), kFastOnly ? nullptr : q8_sums_ptr(),
                        M, H, inv.rms_eps, s_reduce, &grid, norm_ss, sc_rw, sc_nw, sc_out,
                        defer_wr ? inv.prev_epilogue.prev_ar_buf : nullptr,
                        defer_wr ? (H + 768) : 0);
                }
                grid.sync();
            }
            else
            {
                cooperativePrevEpilogue<kPrefill, kFastOnly, false>(
                    grid, inv.prev_epilogue, inv.streams, M, H, 768, cur_ptr(), s_reduce, s_gemm);
                cooperativeWideResReadNorm(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur_ptr(), M, H, inv.rms_eps, s_reduce);
                if (inv.has_moe_shortcut)
                {
                    cooperativeWideResReadNorm(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w,
                                               inv.shortcut_out, M, H, inv.rms_eps, s_reduce);
                }
                grid.sync();
                cooperativeQuantizeRowsQ8(cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, H);
                grid.sync();
            }

            if constexpr (!kPrefill)
            {
                // Pack 8 big Q8_0 projections (+ ssm_alpha/beta[0..2] when Q8_0 -> all 12 in 1 flat zero-barrier pass!)
                if (threadIdx.x == 0)
                {
                    int running = 0;
                    bool all_q8 = true;
                    fillBatchQ8SlotCUDA(s_projs[0], inv.wq,    q_ptr(),    q_dim, 1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[1], inv.wg,    gate_ptr(), v_dim, 1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[2], inv.wk[0], k_ptr(0),   q_dim, 1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[3], inv.wk[1], k_ptr(1),   q_dim, 1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[4], inv.wk[2], k_ptr(2),   q_dim, 1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[5], inv.wv[0], v_ptr(0),   v_dim, 1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[6], inv.wv[1], v_ptr(1),   v_dim, 1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[7], inv.wv[2], v_ptr(2),   v_dim, 1.0f, running, all_q8);
                    bool ab_q8 = all_q8;
                    int running12 = running;
                    fillBatchQ8SlotCUDA(s_projs[8],  inv.ssm_alpha,   alpha_ptr(), hl, 1.0f, running12, ab_q8);
                    fillBatchQ8SlotCUDA(s_projs[9],  inv.ssm_beta[0], beta_ptr(0), hl, 1.0f, running12, ab_q8);
                    fillBatchQ8SlotCUDA(s_projs[10], inv.ssm_beta[1], beta_ptr(1), hl, 1.0f, running12, ab_q8);
                    fillBatchQ8SlotCUDA(s_projs[11], inv.ssm_beta[2], beta_ptr(2), hl, 1.0f, running12, ab_q8);
                    *s_all_q8 = ab_q8 ? 2 : (all_q8 ? 1 : 0);
                }
                __syncthreads();
                const int q8_mode = *s_all_q8;

                if (q8_mode == 2)
                {
                    cooperativeMatmulBatchQ8DecodeCUDA(q8_codes_ptr(), q8_scales_ptr(), s_projs, 12, M);
                }
                else if (q8_mode == 1)
                {
                    cooperativeMatmulBatchQ8DecodeCUDA(q8_codes_ptr(), q8_scales_ptr(), s_projs, 8, M);
                }
                else
                {
#pragma unroll 1
                    for (int p = 0; p < 8; ++p)
                    {
                        MatrixDesc mw{};
                        float *dst = nullptr;
                        int stride = 0;
                        switch (p)
                        {
                        case 0: mw = inv.wq; dst = q_ptr(); stride = q_dim; break;
                        case 1: mw = inv.wg; dst = gate_ptr(); stride = v_dim; break;
                        case 2: mw = inv.wk[0]; dst = k_ptr(0); stride = q_dim; break;
                        case 3: mw = inv.wk[1]; dst = k_ptr(1); stride = q_dim; break;
                        case 4: mw = inv.wk[2]; dst = k_ptr(2); stride = q_dim; break;
                        case 5: mw = inv.wv[0]; dst = v_ptr(0); stride = v_dim; break;
                        case 6: mw = inv.wv[1]; dst = v_ptr(1); stride = v_dim; break;
                        default: mw = inv.wv[2]; dst = v_ptr(2); stride = v_dim; break;
                        }
                        cooperativeMatmul<false, false, kFastOnly>(
                            cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), mw, dst, M, stride);
                    }
                }
                // 4 tiny scalar-gate projections (only needed when ssm_alpha/beta are not Q8_0)
                if (q8_mode != 2)
                {
                    const int gtid_ab = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
                    const int warp_id = gtid_ab >> 5;
                    const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
                    const int lane = static_cast<int>(threadIdx.x) & 31;
                    const int total_ab = M * 4 * hl;
                    const int nb_h = H >> 5;
#pragma unroll 1
                    for (int task = warp_id; task < total_ab; task += total_warps)
                    {
                        const int m = task / (4 * hl);
                        const int rem = task - m * (4 * hl);
                        const int p = rem / hl;
                        const int col = rem - p * hl;
                        const MatrixDesc *mw = (p == 0) ? &inv.ssm_alpha : &inv.ssm_beta[p - 1];
                        float *dst = (p == 0) ? alpha_ptr() : beta_ptr(p - 1);
                        float acc = 0.0f;
                        if (mw->encoding == MatrixEncoding::FP32)
                        {
                            const float4 *xm4 = reinterpret_cast<const float4 *>(cur_ptr() + static_cast<size_t>(m) * H);
                            const float4 *wc4 = reinterpret_cast<const float4 *>(
                                static_cast<const float *>(mw->floating_data) + static_cast<size_t>(col) * H);
                            const int h4 = H >> 2;
#pragma unroll 1
                            for (int k = lane; k < h4; k += 32)
                            {
                                const float4 xv = __ldg(xm4 + k);
                                const float4 wv = __ldg(wc4 + k);
                                acc = fmaf(xv.x, wv.x, acc);
                                acc = fmaf(xv.y, wv.y, acc);
                                acc = fmaf(xv.z, wv.z, acc);
                                acc = fmaf(xv.w, wv.w, acc);
                            }
                        }
                        else if (mw->encoding == MatrixEncoding::NativeQuantised && mw->nq.codebook_id == 19u)
                        {
                            const auto *sc16 = static_cast<const uint16_t *>(mw->nq.scales);
                            const uint8_t *pay = mw->nq.payload;
                            const uint32_t wn = mw->nq.n;
                            const int8_t *q8c = q8_codes_ptr();
                            const float *q8s = q8_scales_ptr();
#pragma unroll 1
                            for (int kb = lane; kb < nb_h; kb += 32)
                            {
                                const size_t lin = static_cast<size_t>(kb) * wn + col;
                                const int ablk = m * nb_h + kb;
                                int32_t dot = 0;
                                {
                                    const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(pay + lin * 32u));
                                    const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(q8c + static_cast<size_t>(ablk) * 32u));
                                    dot = __dp4a(static_cast<int32_t>(w0.x), static_cast<int32_t>(a0.x), dot);
                                    dot = __dp4a(static_cast<int32_t>(w0.y), static_cast<int32_t>(a0.y), dot);
                                    dot = __dp4a(static_cast<int32_t>(w0.z), static_cast<int32_t>(a0.z), dot);
                                    dot = __dp4a(static_cast<int32_t>(w0.w), static_cast<int32_t>(a0.w), dot);
                                }
                                {
                                    const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(pay + lin * 32u + 16u));
                                    const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(q8c + static_cast<size_t>(ablk) * 32u + 16u));
                                    dot = __dp4a(static_cast<int32_t>(w1.x), static_cast<int32_t>(a1.x), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.y), static_cast<int32_t>(a1.y), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.z), static_cast<int32_t>(a1.z), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.w), static_cast<int32_t>(a1.w), dot);
                                }
                                const float ws = __half2float(__ushort_as_half(__ldg(sc16 + lin)));
                                acc = ::llaminar2::device_fp32_contract::add(
                                    acc, ::llaminar2::device_fp32_contract::multiply(
                                             ::llaminar2::device_fp32_contract::multiply(ws, __ldg(q8s + ablk)),
                                             static_cast<float>(dot)));
                            }
                        }
                        else if constexpr (!kFastOnly)
                        {
                            const int8_t *q8c = q8_codes_ptr();
                            const float *q8s = q8_scales_ptr();
                            const float *cur_f = cur_ptr();
                            if (mw->encoding == MatrixEncoding::NativeQuantised)
                            {
                                for (int kb = lane; kb < nb_h; kb += 32)
                                    acc = ::llaminar2::device_fp32_contract::add(
                                        acc, evalSingleBlockUniversalCUDA(mw->nq, col, kb, q8c, q8s, q8_sums_ptr(), m, nb_h));
                            }
                            else if (mw->encoding == MatrixEncoding::FP16)
                            {
                                const float *xm = cur_f + static_cast<size_t>(m) * H;
                                const __half *wc = static_cast<const __half *>(mw->floating_data) + static_cast<size_t>(col) * H;
                                for (int k = lane; k < H; k += 32)
                                    acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xm[k], __half2float(__ldg(wc + k))));
                            }
                            else
                            {
                                const float *xm = cur_f + static_cast<size_t>(m) * H;
                                const __nv_bfloat16 *wc = static_cast<const __nv_bfloat16 *>(mw->floating_data) + static_cast<size_t>(col) * H;
                                for (int k = lane; k < H; k += 32)
                                    acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xm[k], __bfloat162float(__ldg(wc + k))));
                            }
                        }
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
                        acc = ::llaminar2::device_fp32_contract::add(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
                        if (lane == 0)
                            dst[static_cast<size_t>(m) * hl + col] = acc;
                    }
                }
            }
            else
            {
                // 8 big Q8_0 projections via 328 TOPS INT8 Tensor Core IMMA:
                // Partition ALL gridDim.x CTAs proportionally across all 8 projections in parallel
                // -> eliminates 85-93% SM idle time (1 wave instead of 8 tiny 12-24 CTA waves = ~5x faster!)
                const bool can_batch_8 =
                    (s_gemm != nullptr) && (M > 16) && (static_cast<int>(gridDim.x) >= 8) &&
                    (inv.wq.encoding == MatrixEncoding::NativeQuantised && inv.wq.nq.codebook_id == 19u && inv.wq.rows >= 64) &&
                    (inv.wg.encoding == MatrixEncoding::NativeQuantised && inv.wg.nq.codebook_id == 19u && inv.wg.rows >= 64) &&
                    (inv.wk[0].encoding == MatrixEncoding::NativeQuantised && inv.wk[0].nq.codebook_id == 19u && inv.wk[0].rows >= 64) &&
                    (inv.wk[1].encoding == MatrixEncoding::NativeQuantised && inv.wk[1].nq.codebook_id == 19u && inv.wk[1].rows >= 64) &&
                    (inv.wk[2].encoding == MatrixEncoding::NativeQuantised && inv.wk[2].nq.codebook_id == 19u && inv.wk[2].rows >= 64) &&
                    (inv.wv[0].encoding == MatrixEncoding::NativeQuantised && inv.wv[0].nq.codebook_id == 19u && inv.wv[0].rows >= 64) &&
                    (inv.wv[1].encoding == MatrixEncoding::NativeQuantised && inv.wv[1].nq.codebook_id == 19u && inv.wv[1].rows >= 64) &&
                    (inv.wv[2].encoding == MatrixEncoding::NativeQuantised && inv.wv[2].nq.codebook_id == 19u && inv.wv[2].rows >= 64);
                if (can_batch_8)
                {
                    const int G = static_cast<int>(gridDim.x);
                    const int b_id = static_cast<int>(blockIdx.x);
                    const int nt_q = max(1, (q_dim + 127) >> 7);
                    const int nt_v = max(1, (v_dim + 127) >> 7);
                    const int w_sum = 4 * nt_q + 4 * nt_v;
                    int p_sel = 7;
                    int beg_sel = 0, cnt_sel = 1;
                    int pref = 0;
                    for (int p = 0; p < 8; ++p)
                    {
                        const int wp = (p == 0 || (p >= 2 && p <= 4)) ? nt_q : nt_v;
                        const int beg = (pref * G) / w_sum;
                        const int end = ((pref + wp) * G) / w_sum;
                        pref += wp;
                        if (b_id >= beg && b_id < end)
                        {
                            p_sel = p;
                            beg_sel = beg;
                            cnt_sel = end - beg;
                            break;
                        }
                    }
                    MatrixDesc mw{};
                    float *dst = nullptr;
                    int stride = 0;
                    switch (p_sel)
                    {
                    case 0: mw = inv.wq; dst = q_ptr(); stride = q_dim; break;
                    case 1: mw = inv.wg; dst = gate_ptr(); stride = v_dim; break;
                    case 2: mw = inv.wk[0]; dst = k_ptr(0); stride = q_dim; break;
                    case 3: mw = inv.wk[1]; dst = k_ptr(1); stride = q_dim; break;
                    case 4: mw = inv.wk[2]; dst = k_ptr(2); stride = q_dim; break;
                    case 5: mw = inv.wv[0]; dst = v_ptr(0); stride = v_dim; break;
                    case 6: mw = inv.wv[1]; dst = v_ptr(1); stride = v_dim; break;
                    default: mw = inv.wv[2]; dst = v_ptr(2); stride = v_dim; break;
                    }
                    rp::persistentImma128x128<19u, rp::PrefillEpilogueKind::DirectStore, 64>(
                        s_gemm->imma, q8_codes_ptr(), q8_scales_ptr(), mw.nq, M, dst, nullptr, stride,
                        b_id - beg_sel, cnt_sel);
                }
                else
                {
#pragma unroll 1
                    for (int p = 0; p < 8; ++p)
                    {
                        MatrixDesc mw{};
                        float *dst = nullptr;
                        int stride = 0;
                        switch (p)
                        {
                        case 0: mw = inv.wq; dst = q_ptr(); stride = q_dim; break;
                        case 1: mw = inv.wg; dst = gate_ptr(); stride = v_dim; break;
                        case 2: mw = inv.wk[0]; dst = k_ptr(0); stride = q_dim; break;
                        case 3: mw = inv.wk[1]; dst = k_ptr(1); stride = q_dim; break;
                        case 4: mw = inv.wk[2]; dst = k_ptr(2); stride = q_dim; break;
                        case 5: mw = inv.wv[0]; dst = v_ptr(0); stride = v_dim; break;
                        case 6: mw = inv.wv[1]; dst = v_ptr(1); stride = v_dim; break;
                        default: mw = inv.wv[2]; dst = v_ptr(2); stride = v_dim; break;
                        }
                        cooperativeMatmul<false, kPrefill, kFastOnly>(
                            cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), mw, dst, M, stride, 1.0f, s_gemm);
                    }
                }
                // 4 tiny scalar-gate projections (ssm_alpha, ssm_beta[0..2], N = hl = 6..24):
                // Batched 8-row-per-warp pass reads each weight row ONCE per 8 tokens (8-12x less HBM traffic than 1-row GEMV!)
                {
                    constexpr int kABRT = 8;
                    const int gtid_ab = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
                    const int warp_id = gtid_ab >> 5;
                    const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
                    const int lane = static_cast<int>(threadIdx.x) & 31;
                    const int m_chunks = (M + kABRT - 1) / kABRT;
                    const int total_ab_tasks = m_chunks * 4 * hl;
                    const int nb_h = H >> 5;
                    const int h4 = H >> 2;
                    const int8_t *q8c = q8_codes_ptr();
                    const float *q8s = q8_scales_ptr();
                    const float *cur_f = cur_ptr();
#pragma unroll 1
                    for (int task = warp_id; task < total_ab_tasks; task += total_warps)
                    {
                        const int mc = task / (4 * hl);
                        const int rem = task - mc * (4 * hl);
                        const int p = rem / hl;
                        const int col = rem - p * hl;
                        const int m0 = mc * kABRT;
                        const int rc = min(kABRT, M - m0);
                        const MatrixDesc *mw = (p == 0) ? &inv.ssm_alpha : &inv.ssm_beta[p - 1];
                        float *dst = (p == 0) ? alpha_ptr() : beta_ptr(p - 1);
                        float acc[kABRT] = {};
                        if (mw->encoding == MatrixEncoding::FP32)
                        {
                            const float4 *wc4 = reinterpret_cast<const float4 *>(
                                static_cast<const float *>(mw->floating_data) + static_cast<size_t>(col) * H);
#pragma unroll 1
                            for (int k = lane; k < h4; k += 32)
                            {
                                const float4 wv = __ldg(wc4 + k);
#pragma unroll
                                for (int r = 0; r < kABRT; ++r)
                                {
                                    if (r >= rc) break;
                                    const float4 xv = __ldg(reinterpret_cast<const float4 *>(cur_f + static_cast<size_t>(m0 + r) * H) + k);
                                    acc[r] = fmaf(xv.x, wv.x, acc[r]);
                                    acc[r] = fmaf(xv.y, wv.y, acc[r]);
                                    acc[r] = fmaf(xv.z, wv.z, acc[r]);
                                    acc[r] = fmaf(xv.w, wv.w, acc[r]);
                                }
                            }
                        }
                        else if (mw->encoding == MatrixEncoding::NativeQuantised && mw->nq.codebook_id == 19u)
                        {
                            const auto *sc16 = static_cast<const uint16_t *>(mw->nq.scales);
                            const uint8_t *pay = mw->nq.payload;
                            const uint32_t wn = mw->nq.n;
#pragma unroll 1
                            for (int kb = lane; kb < nb_h; kb += 32)
                            {
                                const size_t lin = static_cast<size_t>(kb) * wn + col;
                                const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(pay + lin * 32u));
                                const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(pay + lin * 32u + 16u));
                                const float ws = __half2float(__ushort_as_half(__ldg(sc16 + lin)));
#pragma unroll
                                for (int r = 0; r < kABRT; ++r)
                                {
                                    if (r >= rc) break;
                                    const int ablk = (m0 + r) * nb_h + kb;
                                    const uint4 a0 = __ldg(reinterpret_cast<const uint4 *>(q8c + static_cast<size_t>(ablk) * 32u));
                                    const uint4 a1 = __ldg(reinterpret_cast<const uint4 *>(q8c + static_cast<size_t>(ablk) * 32u + 16u));
                                    int32_t dot = 0;
                                    dot = __dp4a(static_cast<int32_t>(w0.x), static_cast<int32_t>(a0.x), dot);
                                    dot = __dp4a(static_cast<int32_t>(w0.y), static_cast<int32_t>(a0.y), dot);
                                    dot = __dp4a(static_cast<int32_t>(w0.z), static_cast<int32_t>(a0.z), dot);
                                    dot = __dp4a(static_cast<int32_t>(w0.w), static_cast<int32_t>(a0.w), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.x), static_cast<int32_t>(a1.x), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.y), static_cast<int32_t>(a1.y), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.z), static_cast<int32_t>(a1.z), dot);
                                    dot = __dp4a(static_cast<int32_t>(w1.w), static_cast<int32_t>(a1.w), dot);
                                    acc[r] = ::llaminar2::device_fp32_contract::add(
                                        acc[r], ::llaminar2::device_fp32_contract::multiply(
                                                    ::llaminar2::device_fp32_contract::multiply(ws, __ldg(q8s + ablk)),
                                                    static_cast<float>(dot)));
                                }
                            }
                        }
                        else if constexpr (!kFastOnly)
                        {
                            for (int r = 0; r < rc; ++r)
                            {
                                if (mw->encoding == MatrixEncoding::NativeQuantised)
                                {
                                    for (int kb = lane; kb < nb_h; kb += 32)
                                        acc[r] = ::llaminar2::device_fp32_contract::add(
                                            acc[r], evalSingleBlockUniversalCUDA(mw->nq, col, kb, q8c, q8s, q8_sums_ptr(), m0 + r, nb_h));
                                }
                                else if (mw->encoding == MatrixEncoding::FP16)
                                {
                                    const float *xm = cur_f + static_cast<size_t>(m0 + r) * H;
                                    const __half *wc = static_cast<const __half *>(mw->floating_data) + static_cast<size_t>(col) * H;
                                    for (int k = lane; k < H; k += 32)
                                        acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], ::llaminar2::device_fp32_contract::multiply(xm[k], __half2float(__ldg(wc + k))));
                                }
                                else
                                {
                                    const float *xm = cur_f + static_cast<size_t>(m0 + r) * H;
                                    const __nv_bfloat16 *wc = static_cast<const __nv_bfloat16 *>(mw->floating_data) + static_cast<size_t>(col) * H;
                                    for (int k = lane; k < H; k += 32)
                                        acc[r] = ::llaminar2::device_fp32_contract::add(acc[r], ::llaminar2::device_fp32_contract::multiply(xm[k], __bfloat162float(__ldg(wc + k))));
                                }
                            }
                        }
#pragma unroll
                        for (int r = 0; r < kABRT; ++r)
                        {
                            if (r >= rc) break;
                            float s = acc[r];
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 16));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 8));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 4));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 2));
                            s = ::llaminar2::device_fp32_contract::add(s, __shfl_xor_sync(0xffffffffu, s, 1));
                            if (lane == 0)
                                dst[static_cast<size_t>(m0 + r) * hl + col] = s;
                        }
                    }
                }
            }

            // 4. Synchronize input projections before conv1d + recurrence
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
            grid.sync();

            // 5. Causal depthwise conv1d (k=4) + SiLU
            bool ran_chunked = false;
            if constexpr (kPrefill)
            {
                if (M >= 32)
                {
                    ran_chunked = true;
                    constexpr int kChunk = 32;
                    const int n_chunks = (M + kChunk - 1) >> 5;
                    const int total_items = local_ch * n_chunks;
                    float *bnd_buf = cur_ptr();

                    auto resolve_ch = [&](int gc, const float *&cw, float *&data, int &width, int &c) __attribute__((always_inline)) {
                        if (gc < q_dim) { cw = inv.conv_q_w; data = q_ptr(); width = q_dim; c = gc; }
                        else if (gc < 2 * q_dim) { cw = inv.conv_k_w[0]; data = k_ptr(0); width = q_dim; c = gc - q_dim; }
                        else if (gc < 3 * q_dim) { cw = inv.conv_k_w[1]; data = k_ptr(1); width = q_dim; c = gc - 2 * q_dim; }
                        else if (gc < 4 * q_dim) { cw = inv.conv_k_w[2]; data = k_ptr(2); width = q_dim; c = gc - 3 * q_dim; }
                        else if (gc < 4 * q_dim + v_dim) { cw = inv.conv_v_w[0]; data = v_ptr(0); width = v_dim; c = gc - 4 * q_dim; }
                        else if (gc < 4 * q_dim + 2 * v_dim) { cw = inv.conv_v_w[1]; data = v_ptr(1); width = v_dim; c = gc - (4 * q_dim + v_dim); }
                        else { cw = inv.conv_v_w[2]; data = v_ptr(2); width = v_dim; c = gc - (4 * q_dim + 2 * v_dim); }
                    };

                    for (int item = gtid; item < total_items; item += gstride)
                    {
                        const int chunk = item / local_ch;
                        const int gc = item - chunk * local_ch;
                        const float *cw = nullptr;
                        float *data = nullptr;
                        int width = 0, c = 0;
                        resolve_ch(gc, cw, data, width, c);
                        const int t0 = chunk * kChunk;
                        bnd_buf[static_cast<size_t>(item) * 3u + 0u] =
                            (t0 >= 3) ? data[static_cast<size_t>(t0 - 3) * width + c] : inv.conv_state[static_cast<size_t>(t0) * local_ch + gc];
                        bnd_buf[static_cast<size_t>(item) * 3u + 1u] =
                            (t0 >= 2) ? data[static_cast<size_t>(t0 - 2) * width + c] : inv.conv_state[static_cast<size_t>(t0 + 1) * local_ch + gc];
                        bnd_buf[static_cast<size_t>(item) * 3u + 2u] =
                            (t0 >= 1) ? data[static_cast<size_t>(t0 - 1) * width + c] : inv.conv_state[static_cast<size_t>(t0 + 2) * local_ch + gc];
                    }
                    grid.sync();

                    for (int item = gtid; item < total_items; item += gstride)
                    {
                        const int chunk = item / local_ch;
                        const int gc = item - chunk * local_ch;
                        const float *cw = nullptr;
                        float *data = nullptr;
                        int width = 0, c = 0;
                        resolve_ch(gc, cw, data, width, c);
                        float h0 = bnd_buf[static_cast<size_t>(item) * 3u + 0u];
                        float h1 = bnd_buf[static_cast<size_t>(item) * 3u + 1u];
                        float h2 = bnd_buf[static_cast<size_t>(item) * 3u + 2u];
                        const float w0 = cw[c * 4 + 0];
                        const float w1 = cw[c * 4 + 1];
                        const float w2 = cw[c * 4 + 2];
                        const float w3 = cw[c * 4 + 3];
                        const int t0 = chunk * kChunk;
                        const int t1 = min(M, t0 + kChunk);
                        for (int t = t0; t < t1; ++t)
                        {
                            const float xt = data[static_cast<size_t>(t) * width + c];
                            const float y = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
                            data[static_cast<size_t>(t) * width + c] = siluExact(y);
                            h0 = h1;
                            h1 = h2;
                            h2 = xt;
                        }
                        if (t1 == M)
                        {
                            inv.conv_state[0 * local_ch + gc] = h0;
                            inv.conv_state[1 * local_ch + gc] = h1;
                            inv.conv_state[2 * local_ch + gc] = h2;
                        }
                    }
                    grid.sync();
                }
            }
            if (!ran_chunked)
            {
                // Single flat loop across ALL local_ch (q + k0..2 + v0..2) -> 7x more parallelism in 1 pass!
                for (int gc = gtid; gc < local_ch; gc += gstride)
                {
                    const float *conv_w = nullptr;
                    float *data = nullptr;
                    int width = 0, c = 0;
                    if (gc < q_dim) { conv_w = inv.conv_q_w; data = q_ptr(); width = q_dim; c = gc; }
                    else if (gc < 2 * q_dim) { conv_w = inv.conv_k_w[0]; data = k_ptr(0); width = q_dim; c = gc - q_dim; }
                    else if (gc < 3 * q_dim) { conv_w = inv.conv_k_w[1]; data = k_ptr(1); width = q_dim; c = gc - 2 * q_dim; }
                    else if (gc < 4 * q_dim) { conv_w = inv.conv_k_w[2]; data = k_ptr(2); width = q_dim; c = gc - 3 * q_dim; }
                    else if (gc < 4 * q_dim + v_dim) { conv_w = inv.conv_v_w[0]; data = v_ptr(0); width = v_dim; c = gc - 4 * q_dim; }
                    else if (gc < 4 * q_dim + 2 * v_dim) { conv_w = inv.conv_v_w[1]; data = v_ptr(1); width = v_dim; c = gc - (4 * q_dim + v_dim); }
                    else { conv_w = inv.conv_v_w[2]; data = v_ptr(2); width = v_dim; c = gc - (4 * q_dim + 2 * v_dim); }

                    float h0 = inv.conv_state[0 * local_ch + gc];
                    float h1 = inv.conv_state[1 * local_ch + gc];
                    float h2 = inv.conv_state[2 * local_ch + gc];
                    const float w0 = __ldg(conv_w + c * 4 + 0);
                    const float w1 = __ldg(conv_w + c * 4 + 1);
                    const float w2 = __ldg(conv_w + c * 4 + 2);
                    const float w3 = __ldg(conv_w + c * 4 + 3);
                    for (int t = 0; t < M; ++t)
                    {
                        const float xt = data[static_cast<size_t>(t) * width + c];
                        const float y = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
                        data[static_cast<size_t>(t) * width + c] = siluExact(y);
                        h0 = h1;
                        h1 = h2;
                        h2 = xt;
                        if (inv.save_mtp_snapshot && inv.conv_snapshot)
                        {
                            const size_t base = static_cast<size_t>(t) * 3u * local_ch;
                            inv.conv_snapshot[base + 0 * local_ch + gc] = h0;
                            inv.conv_snapshot[base + 1 * local_ch + gc] = h1;
                            inv.conv_snapshot[base + 2 * local_ch + gc] = h2;
                        }
                    }
                    inv.conv_state[0 * local_ch + gc] = h0;
                    inv.conv_state[1 * local_ch + gc] = h1;
                    inv.conv_state[2 * local_ch + gc] = h2;
                }
                grid.sync();
            }

            // 6. Zero-barrier register-resident 3-step Householder DeltaProduct recurrence + output gating
            {
                int m_rec = M;
                asm volatile("" : "+r"(m_rec));
                cooperativeGDPRecurrence<kPrefill>(grid, inv, m_rec, s_gemm);
            }
            grid.sync();
            asm volatile("" : "+r"(M));

            // 7-8. Fused per-head (dv=64) RMSNorm + ssm_norm_w + Q8_0 quantization in registers (saves 1 grid.sync + 1 global pass!)
            const int total_head_rows = M * hl;
            const int global_warp = gtid >> 5;
            const int total_warps = gstride >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int nb_v = v_dim >> 5;
            int8_t *q8c_out = q8_codes_ptr();
            float *q8s_out = q8_scales_ptr();
            int32_t *q8u_out = kFastOnly ? nullptr : q8_sums_ptr();
#pragma unroll 1
            for (int hr = global_warp; hr < total_head_rows; hr += total_warps)
            {
                const int t = hr / hl;
                const int head = hr - t * hl;
                float *oh = gdp_ptr() + static_cast<size_t>(t) * v_dim + head * dv;
                const float *nw = inv.ssm_norm_w + head * dv;
                const float v_lo = oh[lane];
                const float v_hi = oh[lane + 32];
                const float ss = warpReduceSum(v_lo * v_lo + v_hi * v_hi);
                const float inv_rms = rsqrtf(ss * (1.0f / 64.0f) + inv.rms_eps);
                const float y_lo = v_lo * inv_rms * nw[lane];
                const float y_hi = v_hi * inv_rms * nw[lane + 32];
                oh[lane] = y_lo;
                oh[lane + 32] = y_hi;
                // Quantize lo (half=0) and hi (half=1) 32-element blocks in a non-unrolled 2-step loop (0B spills on sm_80..121)
#pragma unroll 1
                for (int half = 0; half < 2; ++half)
                {
                    const float yv = (half == 0) ? y_lo : y_hi;
                    float am = fabsf(yv);
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    const float sc = am * (1.0f / 127.0f);
                    const float inv_s = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    int qi = max(-127, min(127, __float2int_rn(yv * inv_s)));
                    const int ablk = t * nb_v + head * 2 + half;
                    q8c_out[static_cast<size_t>(ablk) * 32u + lane] = static_cast<int8_t>(qi);
                    if (lane == 0) q8s_out[ablk] = sc;
                    if (q8u_out)
                    {
                        int sg = qi;
                        sg += __shfl_xor_sync(0xffffffffu, sg, 4);
                        sg += __shfl_xor_sync(0xffffffffu, sg, 2);
                        sg += __shfl_xor_sync(0xffffffffu, sg, 1);
                        if ((lane & 7) == 0) q8u_out[static_cast<size_t>(ablk) * 4u + (lane >> 3)] = sg;
                    }
                }
            }
            grid.sync();

            cooperativeMatmul<false, kPrefill, kFastOnly, false, false, (!kPrefill && kFastOnly)>(
                gdp_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.wo, inv.mixer_out, M, H, 1.0f, s_gemm);
        }

        __global__ __launch_bounds__(kGDPThreads, 2)
        void cudaNemoChonkGDPDecodeFastKernel(const __grid_constant__ GDPMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ BatchQ8ProjSlotCUDA s_projs[12];
            __shared__ int s_all_q8;
            runNemoChonkGDPBody<false, true>(inv, s_reduce, nullptr, s_projs, &s_all_q8);
        }

        // sm_86/sm_89: 2 CTAs/SM (<=128 regs, 0B spills) doubles resident warps for the latency-bound
        // serial recurrence + IMMA phases; sm_80/90/120 keep the measured 1-CTA register budget.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ >= 1200)
        __global__ __launch_bounds__(kGDPThreads, 1)
#else
        __global__ __launch_bounds__(kGDPThreads, 2)
#endif
        void cudaNemoChonkGDPPrefillFastKernel(const __grid_constant__ GDPMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkCUDAPrefillShared s_gemm;
            runNemoChonkGDPBody<true, true>(inv, s_reduce, &s_gemm, nullptr, nullptr);
        }

        __global__ __launch_bounds__(kGDPThreads, 1)
        void cudaNemoChonkGDPDecodeUniversalKernel(const __grid_constant__ GDPMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ BatchQ8ProjSlotCUDA s_projs[12];
            __shared__ int s_all_q8;
            runNemoChonkGDPBody<false, false>(inv, s_reduce, nullptr, s_projs, &s_all_q8);
        }

        __global__ __launch_bounds__(kGDPThreads, 1)
        void cudaNemoChonkGDPPrefillUniversalKernel(const __grid_constant__ GDPMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkCUDAPrefillShared s_gemm;
            runNemoChonkGDPBody<true, false>(inv, s_reduce, &s_gemm, nullptr, nullptr);
        }
    } // namespace

    void launchNemoChonkGDP(const GDPMegakernelInvocation &inv, void *stream_ptr)
    {
        const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
        if (!stream)
            throw std::invalid_argument("launchNemoChonkGDP requires an explicit non-null CUDA stream");

        const bool is_prefill = (inv.max_rows > 16);
        const bool all_fast = is_prefill
            ? (isFastQ8OnlyMatrix(inv.wq) && isFastQ8OnlyMatrix(inv.wg) &&
               isFastQ8OnlyMatrix(inv.ssm_alpha) && isFastQ8OnlyMatrix(inv.wo) &&
               isFastQ8OnlyMatrix(inv.wk[0]) && isFastQ8OnlyMatrix(inv.wk[1]) && isFastQ8OnlyMatrix(inv.wk[2]) &&
               isFastQ8OnlyMatrix(inv.wv[0]) && isFastQ8OnlyMatrix(inv.wv[1]) && isFastQ8OnlyMatrix(inv.wv[2]) &&
               isFastQ8OnlyMatrix(inv.ssm_beta[0]) && isFastQ8OnlyMatrix(inv.ssm_beta[1]) && isFastQ8OnlyMatrix(inv.ssm_beta[2]) &&
               ((inv.prev_epilogue.kind != PrevEpilogueKind::MoELatentUpWideResWrite &&
                 inv.prev_epilogue.kind != PrevEpilogueKind::MTPPlainResidualMoELatentUp) ||
                isFastQ8OnlyMatrix(inv.prev_epilogue.latent_up)))
            : (isStrictQ8Matrix(inv.wq) && isStrictQ8Matrix(inv.wg) &&
               isFastQ8OnlyMatrix(inv.ssm_alpha) && isStrictQ8Matrix(inv.wo) &&
               isStrictQ8Matrix(inv.wk[0]) && isStrictQ8Matrix(inv.wk[1]) && isStrictQ8Matrix(inv.wk[2]) &&
               isStrictQ8Matrix(inv.wv[0]) && isStrictQ8Matrix(inv.wv[1]) && isStrictQ8Matrix(inv.wv[2]) &&
               isFastQ8OnlyMatrix(inv.ssm_beta[0]) && isFastQ8OnlyMatrix(inv.ssm_beta[1]) && isFastQ8OnlyMatrix(inv.ssm_beta[2]) &&
               ((inv.prev_epilogue.kind != PrevEpilogueKind::MoELatentUpWideResWrite &&
                 inv.prev_epilogue.kind != PrevEpilogueKind::MTPPlainResidualMoELatentUp) ||
                isStrictQ8Matrix(inv.prev_epilogue.latent_up)));

        const void *kernel_fn = nullptr;
        if (is_prefill)
            kernel_fn = all_fast ? reinterpret_cast<const void *>(cudaNemoChonkGDPPrefillFastKernel)
                                 : reinterpret_cast<const void *>(cudaNemoChonkGDPPrefillUniversalKernel);
        else
            kernel_fn = all_fast ? reinterpret_cast<const void *>(cudaNemoChonkGDPDecodeFastKernel)
                                 : reinterpret_cast<const void *>(cudaNemoChonkGDPDecodeUniversalKernel);

        int device = 0;
        cudaGetDevice(&device);
        int sm_count = 0;
        sm_count = cudaHardwareMetadata().at(device).sm_count; // Immutable startup hardware authority
        int max_blocks_per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel_fn, kGDPThreads, 0);
        const int grid_blocks = max(1, sm_count * max(1, max_blocks_per_sm));

        GDPMegakernelInvocation arg = inv;
        void *args[] = {&arg};
        const cudaError_t err = cudaLaunchCooperativeKernel(
            kernel_fn, dim3(grid_blocks), dim3(kGDPThreads), args, 0, stream);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("cudaNemoChonkGDPKernel launch failed: ") + cudaGetErrorString(err));
    }

    namespace
    {
        __global__ void cudaNemoChonkGDPRestoreSnapshotKernel(
            float *__restrict__ conv_state,
            const float *__restrict__ conv_snap,
            std::size_t conv_elems,
            float *__restrict__ ssm_state,
            const float *__restrict__ ssm_snap,
            std::size_t ssm_elems,
            int host_row,
            const int *__restrict__ device_row_ptr,
            int max_rows)
        {
            const int row = device_row_ptr ? *device_row_ptr : host_row;
            if (row < 0 || row >= max_rows)
                return;
            const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
            const float *cs = conv_snap + static_cast<std::size_t>(row) * conv_elems;
            const float *ss = ssm_snap + static_cast<std::size_t>(row) * ssm_elems;
            for (std::size_t i = idx; i < conv_elems; i += stride)
                conv_state[i] = cs[i];
            for (std::size_t i = idx; i < ssm_elems; i += stride)
                ssm_state[i] = ss[i];
        }
    } // namespace

    void launchNemoChonkGDPRestoreSnapshotRow(
        float *conv_state, const float *conv_snap, std::size_t conv_elems,
        float *ssm_state, const float *ssm_snap, std::size_t ssm_elems,
        int host_row, const int *device_row_ptr, int max_rows, void *stream_ptr)
    {
        const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
        if (!stream)
            throw std::invalid_argument("launchNemoChonkGDPRestoreSnapshotRow requires non-null CUDA stream");
        const std::size_t max_n = conv_elems > ssm_elems ? conv_elems : ssm_elems;
        const int blocks = static_cast<int>(std::min<std::size_t>(256u, (max_n + 255u) / 256u));
        cudaNemoChonkGDPRestoreSnapshotKernel<<<blocks, 256, 0, stream>>>(
            conv_state, conv_snap, conv_elems, ssm_state, ssm_snap, ssm_elems, host_row, device_row_ptr, max_rows);
    }

} // namespace llaminar2::cuda::nemochonk

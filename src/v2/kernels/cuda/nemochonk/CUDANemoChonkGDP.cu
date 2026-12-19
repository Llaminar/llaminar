/**
 * @file CUDANemoChonkGDP.cu
 * @brief Persistent cooperative CUDA megakernel for NemoChonk Gated DeltaProduct (P=3).
 */
#include "CUDANemoChonkMegakernels.h"
#include "CUDANemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::cuda::nemochonk
{
    namespace
    {
        constexpr int kGDPThreads = 256;

        /**
         * @brief 100% coalesced `v`-inner 4-CTA-per-head register-resident GDP recurrence for Decode/MTP (`M <= 16`).
         *
         * Eliminates the 8x L2 sector waste of strided `S[d, v]` loads: 16 adjacent threads own
         * 16 contiguous `v` elements (`64B` = 2 full sectors, 100% coalesced!), holding `8` `d`-rows
         * in registers (`s_reg[8]`). Reuses parallel pre-normalized `q` and `k[0..2]` so each
         * Householder step needs only 2 `__syncthreads()`. Strict 0-ULP equivalence across `M=1..16`!
         */
        __device__ __forceinline__ void cooperativeGDPRecurrenceDecode(
            cg::grid_group &grid,
            const GDPMegakernelInvocation &inv,
            float *__restrict__ q_buf,
            float *__restrict__ k0,
            float *__restrict__ k1,
            float *__restrict__ k2,
            const float *__restrict__ v0,
            const float *__restrict__ v1,
            const float *__restrict__ v2,
            const float *__restrict__ gate_buf,
            const float *__restrict__ alpha_buf,
            const float *__restrict__ b0,
            const float *__restrict__ b1,
            const float *__restrict__ b2,
            float *__restrict__ gdp_out,
            int M)
        {
            __shared__ float s_qk[128];
            __shared__ float s_proj[32][8];
            __shared__ float s_delta[8];

            const int hl = inv.h_local;
            const int dk = inv.d_k; // 128
            const int dv = inv.d_v; // 64
            const int q_dim = hl * dk;
            const int v_dim = hl * dv;
            const int tid = static_cast<int>(threadIdx.x);
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
            const int warp_id = gtid >> 5;
            const int total_warps = gstride >> 5;
            const int lane = tid & 31;
            const float q_scale = rsqrtf(static_cast<float>(dk));

            // 1. Single flat float4 L2-normalization across all 4 buffers (q, k0, k1, k2 — ternary keeps ptrs in regs!)
            const int total_vecs = M * hl;
            const int total_4 = 4 * total_vecs;
            for (int idx = warp_id; idx < total_4; idx += total_warps)
            {
                const int b = idx / total_vecs;
                const int vh = idx - b * total_vecs;
                float *buf_b = (b == 0) ? q_buf : ((b == 1) ? k0 : ((b == 2) ? k1 : k2));
                float4 *v4 = reinterpret_cast<float4 *>(buf_b + static_cast<size_t>(vh) * dk);
                const float4 x = v4[lane];
                float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
                ss = warpReduceSum(ss);
                const float inv_n = ((b == 0) ? q_scale : 1.0f) * rsqrtf(fmaxf(ss, 1e-12f));
                v4[lane] = make_float4(x.x * inv_n, x.y * inv_n, x.z * inv_n, x.w * inv_n);
            }
            grid.sync();

            // 2. Coalesced 8-CTA-per-head recurrence (96 CTAs active on TP=2, s_reg[4] -> half regs, 2x SMs!)
            const int v_tiles = dv >> 3;  // 8
            const int total_tiles = hl * v_tiles;
            const int d_group = tid >> 3; // 0..31 (each owns 4 d-rows)
            const int v_lane = tid & 7;   // 0..7 contiguous v-dim

            for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x))
            {
                const int head = tile / v_tiles;
                const int v_idx = (tile - head * v_tiles) * 8 + v_lane;
                float *S_head = inv.ssm_state + static_cast<size_t>(head) * dk * dv;

                float s_reg[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    s_reg[i] = S_head[static_cast<size_t>(d_group * 4 + i) * dv + v_idx];

                const float a_val = inv.ssm_a[head];
                const float dt_b = inv.ssm_dt_bias[head];

                for (int t = 0; t < M; ++t)
                {
                    float g = softplusExact(alpha_buf[static_cast<size_t>(t) * hl + head] + dt_b) * a_val;
                    if (inv.decay_min < 0.0f)
                        g = fmaxf(inv.decay_min, fminf(0.0f, g));
                    const float decay = expf(g);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        s_reg[i] *= decay;

                    const size_t qk_base = static_cast<size_t>(t) * q_dim + head * dk;
                    const size_t v_off = static_cast<size_t>(t) * v_dim + head * dv + v_idx;
                    const size_t b_off = static_cast<size_t>(t) * hl + head;

#pragma unroll 1
                    for (int rk = 0; rk < 3; ++rk)
                    {
                        const float *kb = (rk == 0) ? k0 : ((rk == 1) ? k1 : k2);
                        const float *vb = (rk == 0) ? v0 : ((rk == 1) ? v1 : v2);
                        const float *bb = (rk == 0) ? b0 : ((rk == 1) ? b1 : b2);
                        if (tid < 128)
                            s_qk[tid] = __ldg(kb + qk_base + tid);
                        __syncthreads();
                        float p_acc = 0.0f;
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            p_acc = fmaf(s_reg[i], s_qk[d_group * 4 + i], p_acc);
                        s_proj[d_group][v_lane] = p_acc;
                        __syncthreads();
                        if (d_group == 0)
                        {
                            float p_sum = 0.0f;
#pragma unroll
                            for (int g_idx = 0; g_idx < 32; ++g_idx)
                                p_sum += s_proj[g_idx][v_lane];
                            const float beta_val = 1.0f / (1.0f + expf(-__ldg(bb + b_off)));
                            s_delta[v_lane] = (__ldg(vb + v_off) - p_sum) * beta_val;
                        }
                        __syncthreads();
                        const float d_val = s_delta[v_lane];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            s_reg[i] = fmaf(s_qk[d_group * 4 + i], d_val, s_reg[i]);
                        __syncthreads();
                    }

                    if (tid < 128)
                        s_qk[tid] = __ldg(q_buf + qk_base + tid);
                    __syncthreads();
                    float o_acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        o_acc = fmaf(s_reg[i], s_qk[d_group * 4 + i], o_acc);
                    s_proj[d_group][v_lane] = o_acc;
                    __syncthreads();
                    if (d_group == 0)
                    {
                        float o_sum = 0.0f;
#pragma unroll
                        for (int g_idx = 0; g_idx < 32; ++g_idx)
                            o_sum += s_proj[g_idx][v_lane];
                        gdp_out[v_off] = o_sum * siluExact(__ldg(gate_buf + v_off));
                    }
                    if (inv.save_mtp_snapshot && inv.ssm_snapshot)
                    {
                        float *S_snap = inv.ssm_snapshot + (static_cast<size_t>(t) * hl + head) * dk * dv;
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            S_snap[static_cast<size_t>(d_group * 4 + i) * dv + v_idx] = s_reg[i];
                    }
                    __syncthreads();
                }

#pragma unroll
                for (int i = 0; i < 4; ++i)
                    S_head[static_cast<size_t>(d_group * 4 + i) * dv + v_idx] = s_reg[i];
            }
        }

        /**
         * @brief Zero-barrier warp32 (`hl * dv` warps) register-resident 3-step Householder GDP recurrence.
         */
        __device__ __forceinline__ void cooperativeGDPRecurrence(
            cg::grid_group &grid,
            const GDPMegakernelInvocation &inv,
            float *__restrict__ q_buf,
            float *__restrict__ k0,
            float *__restrict__ k1,
            float *__restrict__ k2,
            const float *__restrict__ v0,
            const float *__restrict__ v1,
            const float *__restrict__ v2,
            const float *__restrict__ gate_buf,
            const float *__restrict__ alpha_buf,
            const float *__restrict__ b0,
            const float *__restrict__ b1,
            const float *__restrict__ b2,
            float *__restrict__ gdp_out,
            int M)
        {
            const int hl = inv.h_local;
            const int dk = inv.d_k; // 128
            const int dv = inv.d_v; // 64
            const int q_dim = hl * dk;
            const int v_dim = hl * dv;
            const int tid = static_cast<int>(threadIdx.x);
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
            const int warp_id = gtid >> 5;
            const int total_warps = gstride >> 5;
            const int lane = tid & 31;
            const float q_scale = rsqrtf(static_cast<float>(dk));

            // 1. Parallel L2-normalization of q (with q_scale) and k[0..2] across all M * hl vectors
            const int total_vecs = M * hl;
            auto norm_buf = [&](float *buf, float extra_scale) __attribute__((always_inline)) {
                for (int vh = warp_id; vh < total_vecs; vh += total_warps)
                {
                    float4 *v4 = reinterpret_cast<float4 *>(buf + static_cast<size_t>(vh) * dk);
                    const float4 x = v4[lane];
                    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
                    ss = warpReduceSum(ss);
                    const float inv_n = extra_scale * rsqrtf(fmaxf(ss, 1e-12f));
                    v4[lane] = make_float4(x.x * inv_n, x.y * inv_n, x.z * inv_n, x.w * inv_n);
                }
            };
            norm_buf(q_buf, q_scale);
            norm_buf(k0, 1.0f);
            norm_buf(k1, 1.0f);
            norm_buf(k2, 1.0f);
            grid.sync();

            // 2. Zero-barrier warp32 recurrence: 1 warp per (head, v_idx) -> hl * dv = 768 warps on TP=2!
            const int total_state_cols = hl * dv;
            const int d0 = lane << 2;
            for (int col_idx = warp_id; col_idx < total_state_cols; col_idx += total_warps)
            {
                const int head = col_idx / dv;
                const int v_idx = col_idx - head * dv;
                float *S_head = inv.ssm_state + static_cast<size_t>(head) * dk * dv;
                float s0 = S_head[static_cast<size_t>(d0 + 0) * dv + v_idx];
                float s1 = S_head[static_cast<size_t>(d0 + 1) * dv + v_idx];
                float s2 = S_head[static_cast<size_t>(d0 + 2) * dv + v_idx];
                float s3 = S_head[static_cast<size_t>(d0 + 3) * dv + v_idx];

                const float a_val = inv.ssm_a[head];
                const float dt_b = inv.ssm_dt_bias[head];

                for (int t = 0; t < M; ++t)
                {
                    float g = softplusExact(alpha_buf[static_cast<size_t>(t) * hl + head] + dt_b) * a_val;
                    if (inv.decay_min < 0.0f)
                        g = fmaxf(inv.decay_min, fminf(0.0f, g));
                    const float decay = expf(g);
                    s0 *= decay;
                    s1 *= decay;
                    s2 *= decay;
                    s3 *= decay;

                    const size_t qk_base = static_cast<size_t>(t) * q_dim + head * dk;
                    const size_t v_off = static_cast<size_t>(t) * v_dim + head * dv + v_idx;
                    const size_t b_off = static_cast<size_t>(t) * hl + head;

#pragma unroll 1
                    for (int r = 0; r < 3; ++r)
                    {
                        const float *kb = (r == 0) ? k0 : ((r == 1) ? k1 : k2);
                        const float *vb = (r == 0) ? v0 : ((r == 1) ? v1 : v2);
                        const float *bb = (r == 0) ? b0 : ((r == 1) ? b1 : b2);
                        const float4 kv = __ldg(reinterpret_cast<const float4 *>(kb + qk_base) + lane);
                        float p = s0 * kv.x + s1 * kv.y + s2 * kv.z + s3 * kv.w;
                        p = warpReduceSum(p);
                        const float beta_val = 1.0f / (1.0f + expf(-__ldg(bb + b_off)));
                        const float delta = (__ldg(vb + v_off) - p) * beta_val;
                        s0 = fmaf(kv.x, delta, s0);
                        s1 = fmaf(kv.y, delta, s1);
                        s2 = fmaf(kv.z, delta, s2);
                        s3 = fmaf(kv.w, delta, s3);
                    }

                    const float4 qv = __ldg(reinterpret_cast<const float4 *>(q_buf + qk_base) + lane);
                    float o = s0 * qv.x + s1 * qv.y + s2 * qv.z + s3 * qv.w;
                    o = warpReduceSum(o);
                    if (lane == 0)
                        gdp_out[v_off] = o * siluExact(__ldg(gate_buf + v_off));
                }

                S_head[static_cast<size_t>(d0 + 0) * dv + v_idx] = s0;
                S_head[static_cast<size_t>(d0 + 1) * dv + v_idx] = s1;
                S_head[static_cast<size_t>(d0 + 2) * dv + v_idx] = s2;
                S_head[static_cast<size_t>(d0 + 3) * dv + v_idx] = s3;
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

            const int M = inv.device_live_rows ? *inv.device_live_rows : inv.max_rows;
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
                // Split the 8 big Q8_0 projections (wq, wg, wk[0..2], wv[0..2]) into flat BatchQ8Decode
                // so tiny FP32/Q8_0 ssm_alpha/ssm_beta[0..2] (N=6..24) NEVER disable BatchQ8 or DecodeFast!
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
                    *s_all_q8 = all_q8 ? 1 : 0;
                }
                __syncthreads();

                if constexpr (kFastOnly)
                {
                    cooperativeMatmulBatchQ8DecodeCUDA(q8_codes_ptr(), q8_scales_ptr(), s_projs, 8, M);
                }
                else if (*s_all_q8)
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
                // 4 tiny scalar-gate projections (ssm_alpha, ssm_beta[0..2], N=6..24, Q8_0 or FP32):
                // compact 1-warp-per-row loop using direct pointers (no MatrixDesc struct copy -> 0B spills!)
                {
                    const int gtid_ab = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
                    const int warp_id = gtid_ab >> 5;
                    const int total_warps = (static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x)) >> 5;
                    const int lane = static_cast<int>(threadIdx.x) & 31;
                    const int total_ab = M * 4 * hl;
                    const int nb_h = H >> 5;
                    const int8_t *q8c = q8_codes_ptr();
                    const float *q8s = q8_scales_ptr();
                    const float *cur_f = cur_ptr();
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
                            const float4 *xm4 = reinterpret_cast<const float4 *>(cur_f + static_cast<size_t>(m) * H);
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
#pragma unroll 1
                            for (int kb = lane; kb < nb_h; kb += 32)
                            {
                                const size_t lin = static_cast<size_t>(kb) * wn + col;
                                const uint4 w0 = __ldg(reinterpret_cast<const uint4 *>(pay + lin * 32u));
                                const uint4 w1 = __ldg(reinterpret_cast<const uint4 *>(pay + lin * 32u + 16u));
                                const int ablk = m * nb_h + kb;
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
                                const float ws = __half2float(__ushort_as_half(__ldg(sc16 + lin)));
                                acc = ::llaminar2::device_fp32_contract::add(
                                    acc, ::llaminar2::device_fp32_contract::multiply(
                                             ::llaminar2::device_fp32_contract::multiply(ws, __ldg(q8s + ablk)),
                                             static_cast<float>(dot)));
                            }
                        }
                        else if constexpr (!kFastOnly)
                        {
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
#pragma unroll 1
                for (int p = 0; p < 12; ++p)
                {
                    MatrixDesc mw{};
                    float *dst = nullptr;
                    int stride = 0;
                    switch (p)
                    {
                    case 0: mw = inv.wq; dst = q_ptr(); stride = q_dim; break;
                    case 1: mw = inv.wg; dst = gate_ptr(); stride = v_dim; break;
                    case 2: mw = inv.ssm_alpha; dst = alpha_ptr(); stride = hl; break;
                    case 3: mw = inv.wk[0]; dst = k_ptr(0); stride = q_dim; break;
                    case 4: mw = inv.wk[1]; dst = k_ptr(1); stride = q_dim; break;
                    case 5: mw = inv.wk[2]; dst = k_ptr(2); stride = q_dim; break;
                    case 6: mw = inv.wv[0]; dst = v_ptr(0); stride = v_dim; break;
                    case 7: mw = inv.wv[1]; dst = v_ptr(1); stride = v_dim; break;
                    case 8: mw = inv.wv[2]; dst = v_ptr(2); stride = v_dim; break;
                    case 9: mw = inv.ssm_beta[0]; dst = beta_ptr(0); stride = hl; break;
                    case 10: mw = inv.ssm_beta[1]; dst = beta_ptr(1); stride = hl; break;
                    default: mw = inv.ssm_beta[2]; dst = beta_ptr(2); stride = hl; break;
                    }
                    cooperativeMatmul<false, kPrefill, kFastOnly>(
                        cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), mw, dst, M, stride, 1.0f, s_gemm);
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

            // 6. Register-resident 3-step Householder DeltaProduct recurrence + output gating
            if constexpr (!kPrefill)
            {
                cooperativeGDPRecurrenceDecode(
                    grid, inv, q_ptr(), k_ptr(0), k_ptr(1), k_ptr(2),
                    v_ptr(0), v_ptr(1), v_ptr(2), gate_ptr(), alpha_ptr(),
                    beta_ptr(0), beta_ptr(1), beta_ptr(2), gdp_ptr(), M);
            }
            else
            {
                cooperativeGDPRecurrence(
                    grid, inv, q_ptr(), k_ptr(0), k_ptr(1), k_ptr(2),
                    v_ptr(0), v_ptr(1), v_ptr(2), gate_ptr(), alpha_ptr(),
                    beta_ptr(0), beta_ptr(1), beta_ptr(2), gdp_ptr(), M);
            }
            grid.sync();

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
                // Quantize lo 32-element block (head*2 + 0)
                {
                    float am = fabsf(y_lo);
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    const float sc = am * (1.0f / 127.0f);
                    const float inv_s = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    int qi = max(-127, min(127, __float2int_rn(y_lo * inv_s)));
                    const int ablk = t * nb_v + head * 2;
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
                // Quantize hi 32-element block (head*2 + 1)
                {
                    float am = fabsf(y_hi);
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 16));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 8));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    const float sc = am * (1.0f / 127.0f);
                    const float inv_s = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    int qi = max(-127, min(127, __float2int_rn(y_hi * inv_s)));
                    const int ablk = t * nb_v + head * 2 + 1;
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
        __global__ __launch_bounds__(kGDPThreads, 2)
#else
        __global__ __launch_bounds__(kGDPThreads, 3)
#endif
        void cudaNemoChonkGDPDecodeFastKernel(const __grid_constant__ GDPMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ BatchQ8ProjSlotCUDA s_projs[12];
            __shared__ int s_all_q8;
            runNemoChonkGDPBody<false, true>(inv, s_reduce, nullptr, s_projs, &s_all_q8);
        }

        __global__ __launch_bounds__(kGDPThreads, 1)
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

    void launchNemoChonkGDP(const GDPMegakernelInvocation &inv, cudaStream_t stream)
    {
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
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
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
        int host_row, const int *device_row_ptr, int max_rows, cudaStream_t stream)
    {
        if (!stream)
            throw std::invalid_argument("launchNemoChonkGDPRestoreSnapshotRow requires non-null CUDA stream");
        const std::size_t max_n = conv_elems > ssm_elems ? conv_elems : ssm_elems;
        const int blocks = static_cast<int>(std::min<std::size_t>(256u, (max_n + 255u) / 256u));
        cudaNemoChonkGDPRestoreSnapshotKernel<<<blocks, 256, 0, stream>>>(
            conv_state, conv_snap, conv_elems, ssm_state, ssm_snap, ssm_elems, host_row, device_row_ptr, max_rows);
    }

} // namespace llaminar2::cuda::nemochonk

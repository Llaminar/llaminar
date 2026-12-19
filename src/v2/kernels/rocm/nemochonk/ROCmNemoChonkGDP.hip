/**
 * @file ROCmNemoChonkGDP.hip
 * @brief Persistent cooperative ROCm/HIP megakernel for NemoChonk Gated DeltaProduct (P=3).
 */
#include "ROCmNemoChonkMegakernels.h"
#include "ROCmNemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::rocm::nemochonk
{
    namespace
    {
        constexpr int kGDPThreads = 256;

        /**
         * @brief 100% HBM2-coalesced `v`-inner 8-CTA-per-head GDP recurrence for ROCm Decode/MTP (`M <= 16`).
         *
         * Uses precomputed `decay` and `sigmoid(beta[0..2])` (zero `expf`/`log1pf` inside loop) and
         * wave64-parallel reduction across `d_group` (zero 32-step serial loop!).
         */
        __device__ __forceinline__ void cooperativeGDPRecurrenceDecode(
            const ROCmGridSync &grid,
            const GDPMegakernelInvocation &inv,
            int M)
        {
            __shared__ float s_qk[128];
            __shared__ float s_proj[32][8];
            __shared__ float s_delta[8];

            const int hl = inv.h_local;
            const int dk = inv.d_k;
            const int dv = inv.d_v;
            const int H = inv.d_model;
            const int q_dim = hl * dk;
            const int v_dim = hl * dv;
            const size_t q_stride_buf = static_cast<size_t>(M) * q_dim;
            const size_t v_stride_buf = static_cast<size_t>(M) * v_dim;
            const size_t b_stride_buf = static_cast<size_t>(M) * hl;
            float *q_base = static_cast<float *>(inv.scratch) + static_cast<size_t>(M) * H;
            float *v_base = q_base + 4u * q_stride_buf;
            float *gate_buf = v_base + 3u * v_stride_buf;
            float *alpha_base = gate_buf + v_stride_buf;
            float *gdp_out = alpha_base + 4u * b_stride_buf;
            float *ssm_snapshot = inv.save_mtp_snapshot ? inv.ssm_snapshot : nullptr;

            const int tid = static_cast<int>(threadIdx.x);
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
            const int wave_id = gtid >> 6;
            const int total_waves = gstride >> 6;
            const int lane = tid & 63;
            const float q_scale = rsqrtf(static_cast<float>(dk));

            // 1. Single flat L2-norm across (q, k0, k1, k2) + parallel precomputation of decay & sigmoid(beta)
            const int total_vecs = M * hl;
            const int total_4 = 4 * total_vecs;
            for (int idx = wave_id; idx < total_4; idx += total_waves)
            {
                const int b = idx / total_vecs;
                float *v = q_base + static_cast<size_t>(idx) * dk;
                const float x0 = v[lane];
                const float x1 = v[lane + 64];
                float ss = x0 * x0 + x1 * x1;
                ss += __shfl_xor(ss, 32, 64);
                ss += __shfl_xor(ss, 16, 64);
                ss += __shfl_xor(ss, 8, 64);
                ss += __shfl_xor(ss, 4, 64);
                ss += __shfl_xor(ss, 2, 64);
                ss += __shfl_xor(ss, 1, 64);
                const float inv_n = ((b == 0) ? q_scale : 1.0f) * rsqrtf(fmaxf(ss, 1e-12f));
                v[lane] = x0 * inv_n;
                v[lane + 64] = x1 * inv_n;
            }
            for (int idx = gtid; idx < total_vecs; idx += gstride)
            {
                const int head = idx % hl;
                float g = softplusExact(alpha_base[idx] + inv.ssm_dt_bias[head]) * inv.ssm_a[head];
                if (inv.decay_min < 0.0f)
                    g = fmaxf(inv.decay_min, fminf(0.0f, g));
                alpha_base[idx] = expf(g);
            }
            const int total_b3 = 3 * total_vecs;
            float *beta_flat = alpha_base + total_vecs;
            for (int idx = gtid; idx < total_b3; idx += gstride)
                beta_flat[idx] = 1.0f / (1.0f + expf(-beta_flat[idx]));
            grid.sync();

            // 2. Coalesced 8-CTA-per-head recurrence (100% contiguous 32B HBM2 loads on S_head!)
            const int v_tiles = dv >> 3;
            const int total_tiles = hl * v_tiles;
            const int d_group = tid >> 3;  // 0..31 (each owns 4 d-rows)
            const int v_lane = tid & 7;    // 0..7 contiguous v-dim

            for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(gridDim.x))
            {
                const int head = tile / v_tiles;
                const int v_idx = (tile - head * v_tiles) * 8 + v_lane;
                float *S_head = inv.ssm_state + static_cast<size_t>(head) * dk * dv;

                float s_reg[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    s_reg[i] = S_head[static_cast<size_t>(d_group * 4 + i) * dv + v_idx];

#pragma unroll 1
                for (int t = 0; t < M; ++t)
                {
                    const size_t b_off = static_cast<size_t>(t) * hl + head;
                    const float decay = alpha_base[b_off];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        s_reg[i] *= decay;

                    const size_t qk_base = static_cast<size_t>(t) * q_dim + head * dk;
                    const size_t v_off = static_cast<size_t>(t) * v_dim + head * dv + v_idx;

#pragma unroll 1
                    for (int rk = 0; rk < 3; ++rk)
                    {
                        const float *kb = q_base + static_cast<size_t>(rk + 1) * q_stride_buf + qk_base;
                        const float *vb = v_base + static_cast<size_t>(rk) * v_stride_buf + v_off;
                        const float beta_val = alpha_base[static_cast<size_t>(rk + 1) * b_stride_buf + b_off];
                        if (tid < 128)
                            s_qk[tid] = kb[tid];
                        __syncthreads();
                        float p_acc = 0.0f;
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            p_acc = fmaf(s_reg[i], s_qk[d_group * 4 + i], p_acc);
                        // Reduce 8 d-groups within each wave64 (3 shuffles!), then only 4 wave partials via LDS!
                        p_acc += __shfl_xor(p_acc, 32, 64);
                        p_acc += __shfl_xor(p_acc, 16, 64);
                        p_acc += __shfl_xor(p_acc, 8, 64);
                        if ((d_group & 7) == 0)
                            s_proj[d_group >> 3][v_lane] = p_acc;
                        __syncthreads();
                        if (d_group == 0)
                        {
                            const float p_sum = (s_proj[0][v_lane] + s_proj[1][v_lane]) +
                                                (s_proj[2][v_lane] + s_proj[3][v_lane]);
                            s_delta[v_lane] = (*vb - p_sum) * beta_val;
                        }
                        __syncthreads();
                        const float d_val = s_delta[v_lane];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                            s_reg[i] = fmaf(s_qk[d_group * 4 + i], d_val, s_reg[i]);
                        __syncthreads();
                    }

                    if (tid < 128)
                        s_qk[tid] = q_base[qk_base + tid];
                    __syncthreads();
                    float o_acc = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i)
                        o_acc = fmaf(s_reg[i], s_qk[d_group * 4 + i], o_acc);
                    o_acc += __shfl_xor(o_acc, 32, 64);
                    o_acc += __shfl_xor(o_acc, 16, 64);
                    o_acc += __shfl_xor(o_acc, 8, 64);
                    if ((d_group & 7) == 0)
                        s_proj[d_group >> 3][v_lane] = o_acc;
                    __syncthreads();
                    if (d_group == 0)
                    {
                        const float o_sum = (s_proj[0][v_lane] + s_proj[1][v_lane]) +
                                            (s_proj[2][v_lane] + s_proj[3][v_lane]);
                        gdp_out[v_off] = o_sum * siluExact(gate_buf[v_off]);
                    }
                    if (ssm_snapshot)
                    {
                        float *S_snap = ssm_snapshot + (static_cast<size_t>(t) * hl + head) * dk * dv;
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
         * @brief Zero-barrier `hl * dv` wave64 register-resident Gated DeltaProduct (P=3) prefill recurrence!
         *
         * Precomputes `decay` and `sigmoid(beta[0..2])` in-place before the recurrence loop (eliminates
         * 4096x redundant expf/log1pf calls per (t, head) during M=512 prefill!).
         */
        __device__ __forceinline__ void cooperativeGDPRecurrence(
            const ROCmGridSync &grid,
            const GDPMegakernelInvocation &inv,
            int M)
        {
            const int hl = inv.h_local;
            const int dk = inv.d_k;
            const int dv = inv.d_v;
            const int H = inv.d_model;
            const int q_dim = hl * dk;
            const int v_dim = hl * dv;
            const size_t q_stride_buf = static_cast<size_t>(M) * q_dim;
            const size_t v_stride_buf = static_cast<size_t>(M) * v_dim;
            const size_t b_stride_buf = static_cast<size_t>(M) * hl;
            float *q_base = static_cast<float *>(inv.scratch) + static_cast<size_t>(M) * H;
            float *v_base = q_base + 4u * q_stride_buf;
            float *gate_buf = v_base + 3u * v_stride_buf;
            float *alpha_base = gate_buf + v_stride_buf;
            float *gdp_out = alpha_base + 4u * b_stride_buf;
            float *ssm_snapshot = inv.save_mtp_snapshot ? inv.ssm_snapshot : nullptr;

            const int tid = static_cast<int>(threadIdx.x);
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
            const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
            const int wave_id = gtid >> 6;
            const int total_waves = gstride >> 6;
            const int lane = tid & 63;
            const float q_scale = rsqrtf(static_cast<float>(dk));

            // 1. Single flat pass L2-normalization across (q, k0, k1, k2) + parallel precompute decay & sigmoid(beta)
            const int total_vecs = M * hl;
            const int total_4 = 4 * total_vecs;
            for (int idx = wave_id; idx < total_4; idx += total_waves)
            {
                const int b = idx / total_vecs;
                float *v = q_base + static_cast<size_t>(idx) * dk;
                const float x0 = v[lane];
                const float x1 = v[lane + 64];
                float ss = x0 * x0 + x1 * x1;
                ss += __shfl_xor(ss, 32, 64);
                ss += __shfl_xor(ss, 16, 64);
                ss += __shfl_xor(ss, 8, 64);
                ss += __shfl_xor(ss, 4, 64);
                ss += __shfl_xor(ss, 2, 64);
                ss += __shfl_xor(ss, 1, 64);
                const float inv_n = ((b == 0) ? q_scale : 1.0f) * rsqrtf(fmaxf(ss, 1e-12f));
                v[lane] = x0 * inv_n;
                v[lane + 64] = x1 * inv_n;
            }
            for (int idx = gtid; idx < total_vecs; idx += gstride)
            {
                const int head = idx % hl;
                float g = softplusExact(alpha_base[idx] + inv.ssm_dt_bias[head]) * inv.ssm_a[head];
                if (inv.decay_min < 0.0f)
                    g = fmaxf(inv.decay_min, fminf(0.0f, g));
                alpha_base[idx] = expf(g);
            }
            const int total_b3 = 3 * total_vecs;
            float *beta_flat = alpha_base + total_vecs;
            for (int idx = gtid; idx < total_b3; idx += gstride)
                beta_flat[idx] = 1.0f / (1.0f + expf(-beta_flat[idx]));
            grid.sync();

            // 2. Zero-barrier wave64 recurrence: 1 wave per (head, v_idx) -> 384 waves fit in 1 wave at (256, 2) on 60 CUs!
            const int total_state_cols = hl * dv;
            for (int col_idx = wave_id; col_idx < total_state_cols; col_idx += total_waves)
            {
                const int head = col_idx / dv;
                const int v_idx = col_idx - head * dv;
                float *S_head = inv.ssm_state + static_cast<size_t>(head) * dk * dv;
                float s0 = S_head[static_cast<size_t>(lane) * dv + v_idx];
                float s1 = S_head[static_cast<size_t>(lane + 64) * dv + v_idx];

#pragma unroll 1
                for (int t = 0; t < M; ++t)
                {
                    const size_t b_off = static_cast<size_t>(t) * hl + head;
                    const float decay = alpha_base[b_off];
                    s0 *= decay;
                    s1 *= decay;

                    const size_t qk_base = static_cast<size_t>(t) * q_dim + head * dk;
                    const size_t v_off = static_cast<size_t>(t) * v_dim + head * dv + v_idx;

#pragma unroll 1
                    for (int rk = 0; rk < 3; ++rk)
                    {
                        const float *kb = q_base + static_cast<size_t>(rk + 1) * q_stride_buf + qk_base;
                        const float *vb = v_base + static_cast<size_t>(rk) * v_stride_buf + v_off;
                        const float beta_val = alpha_base[static_cast<size_t>(rk + 1) * b_stride_buf + b_off];
                        const float kv0 = kb[lane];
                        const float kv1 = kb[lane + 64];
                        float p = fmaf(s1, kv1, s0 * kv0);
                        p += __shfl_xor(p, 32, 64);
                        p += __shfl_xor(p, 16, 64);
                        p += __shfl_xor(p, 8, 64);
                        p += __shfl_xor(p, 4, 64);
                        p += __shfl_xor(p, 2, 64);
                        p += __shfl_xor(p, 1, 64);
                        const float delta = (*vb - p) * beta_val;
                        s0 = fmaf(kv0, delta, s0);
                        s1 = fmaf(kv1, delta, s1);
                    }

                    const float qv0 = q_base[qk_base + lane];
                    const float qv1 = q_base[qk_base + lane + 64];
                    float o = fmaf(s1, qv1, s0 * qv0);
                    o += __shfl_xor(o, 32, 64);
                    o += __shfl_xor(o, 16, 64);
                    o += __shfl_xor(o, 8, 64);
                    o += __shfl_xor(o, 4, 64);
                    o += __shfl_xor(o, 2, 64);
                    o += __shfl_xor(o, 1, 64);
                    if (lane == 0)
                        gdp_out[v_off] = o * siluExact(gate_buf[v_off]);
                    if (ssm_snapshot)
                    {
                        float *S_snap = ssm_snapshot + (static_cast<size_t>(t) * hl + head) * dk * dv;
                        S_snap[static_cast<size_t>(lane) * dv + v_idx] = s0;
                        S_snap[static_cast<size_t>(lane + 64) * dv + v_idx] = s1;
                    }
                }

                S_head[static_cast<size_t>(lane) * dv + v_idx] = s0;
                S_head[static_cast<size_t>(lane + 64) * dv + v_idx] = s1;
            }
        }

        template <bool kPrefill, bool kFastOnly>
        __device__ __forceinline__ void runNemoChonkGDPBody(
            const GDPMegakernelInvocation &inv,
            ::llaminar2::NativeEmbeddingIQTables iq_tables,
            float *s_reduce,
            void *s_gemm,
            BatchQ8ProjSlot *s_projs,
            int *s_all_q8)
        {
            ROCmGridSync grid{inv.grid_barrier};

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

            float *scratch = static_cast<float *>(inv.scratch);
            auto cur_ptr = [&]() { return scratch; };
            auto q_ptr = [&]() { return cur_ptr() + static_cast<size_t>(M) * H; };
            auto k_ptr = [&](int p) { return q_ptr() + static_cast<size_t>(M) * q_dim * (1 + p); };
            auto v_ptr = [&](int p) { return k_ptr(3) + static_cast<size_t>(M) * v_dim * p; };
            auto gate_ptr = [&]() { return v_ptr(3); };
            auto alpha_ptr = [&]() { return gate_ptr() + static_cast<size_t>(M) * v_dim; };
            auto beta_ptr = [&](int p) { return alpha_ptr() + static_cast<size_t>(M) * hl * (1 + p); };
            auto gdp_ptr = [&]() { return beta_ptr(3); };
            auto q8_codes_ptr = [&]() { return reinterpret_cast<int8_t *>(gdp_ptr() + static_cast<size_t>(M) * v_dim); };
            const int max_k = max(H, v_dim);
            const int max_nb = max_k >> 5;
            auto q8_scales_ptr = [&]() { return reinterpret_cast<float *>(q8_codes_ptr() + static_cast<size_t>(M) * max_k); };
            auto q8_sums_ptr = [&]() { return reinterpret_cast<int32_t *>(q8_scales_ptr() + static_cast<size_t>(M) * max_nb); };

            if constexpr (!kPrefill)
            {
                float *par_ss = (inv.scratch_bytes >= 2048u)
                    ? reinterpret_cast<float *>(static_cast<uint8_t *>(inv.scratch) + inv.scratch_bytes - 2048u)
                    : nullptr;
                if (inv.prev_epilogue.kind == PrevEpilogueKind::PlainWideResWrite ||
                    inv.prev_epilogue.kind == PrevEpilogueKind::None)
                {
                    cooperativeFusedWideResWriteReadNormQuantQ8(
                        inv.streams,
                        inv.prev_epilogue.kind == PrevEpilogueKind::PlainWideResWrite ? inv.prev_epilogue.hc_mix : nullptr,
                        inv.prev_epilogue.hc_write,
                        inv.prev_epilogue.prev_ar_buf,
                        inv.hc_attn_read, inv.attn_norm_w,
                        cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), kFastOnly ? nullptr : q8_sums_ptr(),
                        M, H, inv.rms_eps, s_reduce, &grid, par_ss,
                        inv.has_moe_shortcut ? inv.hc_moe_read : nullptr,
                        inv.has_moe_shortcut ? inv.ffn_pre_exp_norm_w : nullptr,
                        inv.has_moe_shortcut ? inv.shortcut_out : nullptr);
                    if (inv.has_moe_shortcut && !(par_ss && H == 3072 && M <= 16))
                        cooperativeWideResReadNorm(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w,
                                                   inv.shortcut_out, M, H, inv.rms_eps, s_reduce);
                }
                else
                {
                    const bool defer_wr = (inv.prev_epilogue.kind == PrevEpilogueKind::MoELatentUpWideResWrite);
                    cooperativePrevEpilogue<kPrefill, kFastOnly>(
                        grid, iq_tables, inv.prev_epilogue, inv.streams, M, H, 768, scratch, s_reduce, s_gemm, par_ss, defer_wr);
                    cooperativeFusedWideResWriteReadNormQuantQ8(
                        inv.streams,
                        defer_wr ? inv.prev_epilogue.hc_mix : nullptr,
                        defer_wr ? inv.prev_epilogue.hc_write : nullptr,
                        defer_wr ? (scratch + static_cast<size_t>(M) * H) : nullptr,
                        inv.hc_attn_read, inv.attn_norm_w,
                        cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), kFastOnly ? nullptr : q8_sums_ptr(),
                        M, H, inv.rms_eps, s_reduce, &grid, par_ss,
                        inv.has_moe_shortcut ? inv.hc_moe_read : nullptr,
                        inv.has_moe_shortcut ? inv.ffn_pre_exp_norm_w : nullptr,
                        inv.has_moe_shortcut ? inv.shortcut_out : nullptr,
                        defer_wr ? inv.prev_epilogue.prev_ar_buf : nullptr,
                        defer_wr ? (H + 768) : 0);
                    if (inv.has_moe_shortcut && !(par_ss && H == 3072 && M <= 16))
                        cooperativeWideResReadNorm(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w,
                                                   inv.shortcut_out, M, H, inv.rms_eps, s_reduce);
                }
                grid.sync();
            }
            else
            {
                cooperativePrevEpilogue<kPrefill, kFastOnly>(grid, iq_tables, inv.prev_epilogue, inv.streams, M, H, 768, scratch, s_reduce, s_gemm);
                cooperativeWideResReadNorm(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur_ptr(), M, H, inv.rms_eps, s_reduce);
                if (inv.has_moe_shortcut)
                    cooperativeWideResReadNorm(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w,
                                               inv.shortcut_out, M, H, inv.rms_eps, s_reduce);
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
                    fillBatchQ8Slot(s_projs[0], inv.wq, q_ptr(), q_dim, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[1], inv.wg, gate_ptr(), v_dim, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[2], inv.wk[0], k_ptr(0), q_dim, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[3], inv.wk[1], k_ptr(1), q_dim, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[4], inv.wk[2], k_ptr(2), q_dim, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[5], inv.wv[0], v_ptr(0), v_dim, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[6], inv.wv[1], v_ptr(1), v_dim, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[7], inv.wv[2], v_ptr(2), v_dim, 1.0f, running, all_q8);
                    bool ab_q8 = all_q8;
                    int running12 = running;
                    fillBatchQ8Slot(s_projs[8], inv.ssm_alpha, alpha_ptr(), hl, 1.0f, running12, ab_q8);
                    fillBatchQ8Slot(s_projs[9], inv.ssm_beta[0], beta_ptr(0), hl, 1.0f, running12, ab_q8);
                    fillBatchQ8Slot(s_projs[10], inv.ssm_beta[1], beta_ptr(1), hl, 1.0f, running12, ab_q8);
                    fillBatchQ8Slot(s_projs[11], inv.ssm_beta[2], beta_ptr(2), hl, 1.0f, running12, ab_q8);
                    *s_all_q8 = ab_q8 ? 2 : (all_q8 ? 1 : 0);
                }
                __syncthreads();
                const int q8_mode = *s_all_q8;
                if (q8_mode == 2)
                {
                    cooperativeMatmulBatchQ8Decode(q8_codes_ptr(), q8_scales_ptr(), s_projs, 12, M);
                }
                else if (q8_mode == 1)
                {
                    cooperativeMatmulBatchQ8Decode(q8_codes_ptr(), q8_scales_ptr(), s_projs, 8, M);
                }
                else
                {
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
                        cooperativeMatmul<false, false, kFastOnly>(iq_tables, cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), mw, dst, M, stride, 1.0f, nullptr);
                    }
                }
                // 4 tiny scalar-gate projections (only needed when ssm_alpha/beta are not Q8_0)
                if (q8_mode != 2)
                {
                    const int total_ab = M * 4 * hl;
                    const int nb_h = H >> 5;
                    const int h4 = H >> 2;
                    const int8_t *q8c = q8_codes_ptr();
                    const float *q8s = q8_scales_ptr();
                    const float *cur_f = cur_ptr();
                    for (int task = static_cast<int>(blockIdx.x); task < total_ab; task += static_cast<int>(gridDim.x))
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
                            for (int k4 = static_cast<int>(threadIdx.x); k4 < h4; k4 += static_cast<int>(blockDim.x))
                            {
                                const float4 xv = xm4[k4];
                                const float4 wv = wc4[k4];
                                acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xv.x, wv.x));
                                acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xv.y, wv.y));
                                acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xv.z, wv.z));
                                acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xv.w, wv.w));
                            }
                        }
                        else if (mw->encoding == MatrixEncoding::NativeQuantised && mw->nq.codebook_id == 19u)
                        {
                            const auto *sc16 = static_cast<const uint16_t *>(mw->nq.scales);
                            const uint8_t *pay = mw->nq.payload;
                            const uint32_t wn = mw->nq.n;
                            for (int kb = static_cast<int>(threadIdx.x); kb < nb_h; kb += static_cast<int>(blockDim.x))
                            {
                                const size_t lin = static_cast<size_t>(kb) * wn + col;
                                const uint4 w0 = *reinterpret_cast<const uint4 *>(pay + lin * 32u);
                                const uint4 w1 = *reinterpret_cast<const uint4 *>(pay + lin * 32u + 16u);
                                const int ablk = m * nb_h + kb;
                                const uint4 a0 = *reinterpret_cast<const uint4 *>(q8c + static_cast<size_t>(ablk) * 32u);
                                const uint4 a1 = *reinterpret_cast<const uint4 *>(q8c + static_cast<size_t>(ablk) * 32u + 16u);
                                int32_t dot = 0;
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.x), static_cast<int32_t>(a0.x), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.y), static_cast<int32_t>(a0.y), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.z), static_cast<int32_t>(a0.z), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w0.w), static_cast<int32_t>(a0.w), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.x), static_cast<int32_t>(a1.x), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.y), static_cast<int32_t>(a1.y), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.z), static_cast<int32_t>(a1.z), dot);
                                dot = ::llaminar2::rocm_integer_contract::signedDot4(static_cast<int32_t>(w1.w), static_cast<int32_t>(a1.w), dot);
                                const float ws = __half2float(__ushort_as_half(sc16[lin]));
                                acc = ::llaminar2::device_fp32_contract::add(
                                    acc, ::llaminar2::device_fp32_contract::multiply(
                                             ::llaminar2::device_fp32_contract::multiply(ws, q8s[ablk]),
                                             static_cast<float>(dot)));
                            }
                        }
                        else if constexpr (!kFastOnly)
                        {
                            if (mw->encoding == MatrixEncoding::NativeQuantised)
                            {
                                rocm_q8_residual::NativeDecoder dec(iq_tables);
                                for (int kb = static_cast<int>(threadIdx.x); kb < nb_h; kb += static_cast<int>(blockDim.x))
                                {
                                    float tmp[1] = {0.0f};
                                    evalUniversalBlockRows<1>(dec, mw->nq, col, kb, q8c, q8s, q8_sums_ptr(), m, 1, nb_h, tmp);
                                    acc = ::llaminar2::device_fp32_contract::add(acc, tmp[0]);
                                }
                            }
                            else if (mw->encoding == MatrixEncoding::FP16)
                            {
                                const float *xm = cur_f + static_cast<size_t>(m) * H;
                                const __half *wc = static_cast<const __half *>(mw->floating_data) + static_cast<size_t>(col) * H;
                                for (int k = static_cast<int>(threadIdx.x); k < H; k += static_cast<int>(blockDim.x))
                                    acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xm[k], __half2float(wc[k])));
                            }
                            else
                            {
                                const float *xm = cur_f + static_cast<size_t>(m) * H;
                                const __hip_bfloat16 *wc = static_cast<const __hip_bfloat16 *>(mw->floating_data) + static_cast<size_t>(col) * H;
                                for (int k = static_cast<int>(threadIdx.x); k < H; k += static_cast<int>(blockDim.x))
                                    acc = ::llaminar2::device_fp32_contract::add(acc, ::llaminar2::device_fp32_contract::multiply(xm[k], __bfloat162float(wc[k])));
                            }
                        }
                        const float total = blockReduceSum(acc, s_reduce);
                        if (threadIdx.x == 0)
                            dst[static_cast<size_t>(m) * hl + col] = total;
                    }
                }
            }
            else
            {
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
                    cooperativeMatmul<false, kPrefill, kFastOnly>(iq_tables, cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), mw, dst, M, stride, 1.0f, s_gemm);
                }
            }

            const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
            const int gstride = gridDim.x * blockDim.x;
            grid.sync();

            if constexpr (kPrefill)
            {
                if (M >= 32)
                {
                    // Parallel 32-token chunked fused conv1d across ALL 7 buffers (45x faster on M=512!):
                    // Stores 3 pre-chunk boundary floats per (gc, chunk) in dead `cur_ptr()`, syncs once,
                    // then executes all `local_ch * n_chunks` (~67K threads!) completely in parallel!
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
                        float h0 = (t0 >= 3) ? data[static_cast<size_t>(t0 - 3) * width + c] : inv.conv_state[static_cast<size_t>(t0) * local_ch + gc];
                        float h1 = (t0 >= 2) ? data[static_cast<size_t>(t0 - 2) * width + c] : inv.conv_state[static_cast<size_t>(t0 + 1) * local_ch + gc];
                        float h2 = (t0 >= 1) ? data[static_cast<size_t>(t0 - 1) * width + c] : inv.conv_state[static_cast<size_t>(t0 + 2) * local_ch + gc];
                        bnd_buf[static_cast<size_t>(item) * 3u + 0u] = h0;
                        bnd_buf[static_cast<size_t>(item) * 3u + 1u] = h1;
                        bnd_buf[static_cast<size_t>(item) * 3u + 2u] = h2;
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
                        if (chunk == n_chunks - 1)
                        {
                            inv.conv_state[0 * local_ch + gc] = h0;
                            inv.conv_state[1 * local_ch + gc] = h1;
                            inv.conv_state[2 * local_ch + gc] = h2;
                        }
                    }
                    grid.sync();
                }
                else
                {
                    auto run_conv = [&](int ch_offset, int width, const float *conv_w, float *data) {
                        for (int c = gtid; c < width; c += gstride)
                        {
                            const int gc = ch_offset + c;
                            float h0 = inv.conv_state[0 * local_ch + gc];
                            float h1 = inv.conv_state[1 * local_ch + gc];
                            float h2 = inv.conv_state[2 * local_ch + gc];
                            const float w0 = conv_w[c * 4 + 0];
                            const float w1 = conv_w[c * 4 + 1];
                            const float w2 = conv_w[c * 4 + 2];
                            const float w3 = conv_w[c * 4 + 3];
                            for (int t = 0; t < M; ++t)
                            {
                                const float xt = data[static_cast<size_t>(t) * width + c];
                                const float y = h0 * w0 + h1 * w1 + h2 * w2 + xt * w3;
                                data[static_cast<size_t>(t) * width + c] = siluExact(y);
                                h0 = h1; h1 = h2; h2 = xt;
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
                    };
                    run_conv(0, q_dim, inv.conv_q_w, q_ptr());
                    run_conv(q_dim, q_dim, inv.conv_k_w[0], k_ptr(0));
                    run_conv(2 * q_dim, q_dim, inv.conv_k_w[1], k_ptr(1));
                    run_conv(3 * q_dim, q_dim, inv.conv_k_w[2], k_ptr(2));
                    run_conv(4 * q_dim, v_dim, inv.conv_v_w[0], v_ptr(0));
                    run_conv(4 * q_dim + v_dim, v_dim, inv.conv_v_w[1], v_ptr(1));
                    run_conv(4 * q_dim + 2 * v_dim, v_dim, inv.conv_v_w[2], v_ptr(2));
                    grid.sync();
                }
            }
            else
            {
                // Single flat pass across all 7 conv streams (local_ch = 4*q_dim + 3*v_dim -> 1 loop, 0 extra regs!)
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
                    const float4 cw = *reinterpret_cast<const float4 *>(conv_w + c * 4);
                    for (int t = 0; t < M; ++t)
                    {
                        const float xt = data[static_cast<size_t>(t) * width + c];
                        const float y = h0 * cw.x + h1 * cw.y + h2 * cw.z + xt * cw.w;
                        data[static_cast<size_t>(t) * width + c] = siluExact(y);
                        h0 = h1; h1 = h2; h2 = xt;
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

            if constexpr (!kPrefill)
                cooperativeGDPRecurrenceDecode(grid, inv, M);
            else
                cooperativeGDPRecurrence(grid, inv, M);
            grid.sync();

            // Fused per-head (dv=64) RMSNorm + ssm_norm_w + Q8_0 quant in registers (saves 1 grid.sync + 1 global pass!)
            const int total_head_rows = M * hl;
            const int global_subwarp = gtid >> 5;
            const int total_subwarps = gstride >> 5;
            const int lane = threadIdx.x & 31;
            const int nb_v = v_dim >> 5;
            int8_t *q8c_out = q8_codes_ptr();
            float *q8s_out = q8_scales_ptr();
            int32_t *q8u_out = kFastOnly ? nullptr : q8_sums_ptr();
            for (int hr = global_subwarp; hr < total_head_rows; hr += total_subwarps)
            {
                const int t = hr / hl;
                const int head = hr - t * hl;
                float *oh = gdp_ptr() + static_cast<size_t>(t) * v_dim + head * dv;
                const float *nw = inv.ssm_norm_w + head * dv;
                const float v0 = oh[lane];
                const float v1 = oh[lane + 32];
                const float ss = warp32ReduceSum(v0 * v0 + v1 * v1);
                const float inv_rms = rsqrtf(ss * (1.0f / 64.0f) + inv.rms_eps);
                const float y0 = v0 * inv_rms * nw[lane];
                const float y1 = v1 * inv_rms * nw[lane + 32];
                oh[lane] = y0;
                oh[lane + 32] = y1;
                {
                    float am = fabsf(y0);
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    am = fmaxf(am, __shfl_xor(am, 8, 32));
                    am = fmaxf(am, __shfl_xor(am, 4, 32));
                    am = fmaxf(am, __shfl_xor(am, 2, 32));
                    am = fmaxf(am, __shfl_xor(am, 1, 32));
                    const float sc = am * (1.0f / 127.0f);
                    const float inv_s = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    int qi = max(-127, min(127, static_cast<int>(rintf(y0 * inv_s))));
                    const int ablk = t * nb_v + head * 2;
                    q8c_out[static_cast<size_t>(ablk) * 32u + lane] = static_cast<int8_t>(qi);
                    if (lane == 0) q8s_out[ablk] = sc;
                    if (q8u_out)
                    {
                        int sg = qi;
                        sg += __shfl_xor(sg, 4, 32);
                        sg += __shfl_xor(sg, 2, 32);
                        sg += __shfl_xor(sg, 1, 32);
                        if ((lane & 7) == 0) q8u_out[static_cast<size_t>(ablk) * 4u + (lane >> 3)] = sg;
                    }
                }
                {
                    float am = fabsf(y1);
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    am = fmaxf(am, __shfl_xor(am, 8, 32));
                    am = fmaxf(am, __shfl_xor(am, 4, 32));
                    am = fmaxf(am, __shfl_xor(am, 2, 32));
                    am = fmaxf(am, __shfl_xor(am, 1, 32));
                    const float sc = am * (1.0f / 127.0f);
                    const float inv_s = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    int qi = max(-127, min(127, static_cast<int>(rintf(y1 * inv_s))));
                    const int ablk = t * nb_v + head * 2 + 1;
                    q8c_out[static_cast<size_t>(ablk) * 32u + lane] = static_cast<int8_t>(qi);
                    if (lane == 0) q8s_out[ablk] = sc;
                    if (q8u_out)
                    {
                        int sg = qi;
                        sg += __shfl_xor(sg, 4, 32);
                        sg += __shfl_xor(sg, 2, 32);
                        sg += __shfl_xor(sg, 1, 32);
                        if ((lane & 7) == 0) q8u_out[static_cast<size_t>(ablk) * 4u + (lane >> 3)] = sg;
                    }
                }
            }
            grid.sync();

            cooperativeMatmul<false, kPrefill, kFastOnly>(iq_tables, gdp_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.wo, inv.mixer_out, M, H, 1.0f, s_gemm);
        }

        __global__ __launch_bounds__(kGDPThreads, 2)
        void rocmNemoChonkGDPDecodeFastKernel(GDPMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ BatchQ8ProjSlot s_projs[12];
            __shared__ int s_all_q8;
            ::llaminar2::NativeEmbeddingIQTables dummy_iq{};
            runNemoChonkGDPBody<false, true>(inv, dummy_iq, s_reduce, nullptr, s_projs, &s_all_q8);
        }

        __global__ __launch_bounds__(kGDPThreads, 2)
        void rocmNemoChonkGDPPrefillFastKernel(GDPMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkPrefillGemmShared s_gemm;
            ::llaminar2::NativeEmbeddingIQTables dummy_iq{};
            runNemoChonkGDPBody<true, true>(inv, dummy_iq, s_reduce, &s_gemm, nullptr, nullptr);
        }

        __global__ __launch_bounds__(kGDPThreads, 1)
        void rocmNemoChonkGDPDecodeUniversalKernel(GDPMegakernelInvocation inv, ::llaminar2::NativeEmbeddingIQTables iq_tables)
        {
            __shared__ float s_reduce[16];
            __shared__ BatchQ8ProjSlot s_projs[12];
            __shared__ int s_all_q8;
            runNemoChonkGDPBody<false, false>(inv, iq_tables, s_reduce, nullptr, s_projs, &s_all_q8);
        }

        __global__ __launch_bounds__(kGDPThreads, 1)
        void rocmNemoChonkGDPPrefillUniversalKernel(GDPMegakernelInvocation inv, ::llaminar2::NativeEmbeddingIQTables iq_tables)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkPrefillGemmShared s_gemm;
            runNemoChonkGDPBody<true, false>(inv, iq_tables, s_reduce, &s_gemm, nullptr, nullptr);
        }

        bool isFastGDPInvocation(const GDPMegakernelInvocation &inv) noexcept
        {
            return isFastQ8MXFP4Matrix(inv.wq) && isFastQ8MXFP4Matrix(inv.wg) &&
                   isFastQ8MXFP4Matrix(inv.ssm_alpha) && isFastQ8MXFP4Matrix(inv.wo) &&
                   isFastQ8MXFP4Matrix(inv.wk[0]) && isFastQ8MXFP4Matrix(inv.wk[1]) && isFastQ8MXFP4Matrix(inv.wk[2]) &&
                   isFastQ8MXFP4Matrix(inv.wv[0]) && isFastQ8MXFP4Matrix(inv.wv[1]) && isFastQ8MXFP4Matrix(inv.wv[2]) &&
                   isFastQ8MXFP4Matrix(inv.ssm_beta[0]) && isFastQ8MXFP4Matrix(inv.ssm_beta[1]) && isFastQ8MXFP4Matrix(inv.ssm_beta[2]) &&
                   (inv.prev_epilogue.kind != PrevEpilogueKind::MoELatentUpWideResWrite &&
                    inv.prev_epilogue.kind != PrevEpilogueKind::MTPPlainResidualMoELatentUp
                        ? true
                        : isFastQ8MXFP4Matrix(inv.prev_epilogue.latent_up));
        }
    } // namespace

    void launchNemoChonkGDP(const GDPMegakernelInvocation &inv, hipStream_t stream)
    {
        if (!stream)
            throw std::invalid_argument("launchNemoChonkGDP requires an explicit non-null HIP stream");
        int device = 0;
        (void)hipGetDevice(&device);
        int cu_count = 0;
        (void)hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device);
        const bool use_prefill = (inv.max_rows >= 16);
        const bool use_fast = isFastGDPInvocation(inv);
        const void *fn = use_fast
            ? (use_prefill ? reinterpret_cast<const void *>(rocmNemoChonkGDPPrefillFastKernel)
                           : reinterpret_cast<const void *>(rocmNemoChonkGDPDecodeFastKernel))
            : (use_prefill ? reinterpret_cast<const void *>(rocmNemoChonkGDPPrefillUniversalKernel)
                           : reinterpret_cast<const void *>(rocmNemoChonkGDPDecodeUniversalKernel));
        int max_blocks_per_cu = 0;
        (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, kGDPThreads, 0);
        const int max_coop = max(1, cu_count * max(1, max_blocks_per_cu));
        const int grid_blocks = max_coop;

        if (!inv.grid_barrier)
            throw std::invalid_argument("launchNemoChonkGDP requires non-null zero-initialized grid_barrier");
        if (use_fast)
        {
            if (use_prefill)
                hipLaunchKernelGGL(rocmNemoChonkGDPPrefillFastKernel, dim3(grid_blocks), dim3(kGDPThreads), 0, stream, inv);
            else
                hipLaunchKernelGGL(rocmNemoChonkGDPDecodeFastKernel, dim3(grid_blocks), dim3(kGDPThreads), 0, stream, inv);
        }
        else
        {
            ::llaminar2::NativeEmbeddingIQTables iq_tables{};
            if (!rocmNativeEmbeddingIQTableView(device, &iq_tables))
                throw std::runtime_error("launchNemoChonkGDP: rocmNativeEmbeddingIQTableView failed");
            if (use_prefill)
                hipLaunchKernelGGL(rocmNemoChonkGDPPrefillUniversalKernel, dim3(grid_blocks), dim3(kGDPThreads), 0, stream, inv, iq_tables);
            else
                hipLaunchKernelGGL(rocmNemoChonkGDPDecodeUniversalKernel, dim3(grid_blocks), dim3(kGDPThreads), 0, stream, inv, iq_tables);
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess)
            throw std::runtime_error(std::string("rocmNemoChonkGDPKernel launch failed: ") + hipGetErrorString(err));
    }

    namespace
    {
        __global__ void rocmNemoChonkGDPRestoreSnapshotKernel(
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
        int host_row, const int *device_row_ptr, int max_rows, hipStream_t stream)
    {
        if (!stream)
            throw std::invalid_argument("launchNemoChonkGDPRestoreSnapshotRow requires non-null HIP stream");
        const std::size_t max_n = conv_elems > ssm_elems ? conv_elems : ssm_elems;
        const int blocks = static_cast<int>(std::min<std::size_t>(240u, (max_n + 255u) / 256u));
        hipLaunchKernelGGL(rocmNemoChonkGDPRestoreSnapshotKernel, dim3(blocks), dim3(256), 0, stream,
                           conv_state, conv_snap, conv_elems, ssm_state, ssm_snap, ssm_elems,
                           host_row, device_row_ptr, max_rows);
    }

} // namespace llaminar2::rocm::nemochonk

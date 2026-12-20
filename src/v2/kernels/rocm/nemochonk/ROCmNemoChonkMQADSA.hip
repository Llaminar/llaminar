/**
 * @file ROCmNemoChonkMQADSA.hip
 * @brief Persistent cooperative ROCm/HIP megakernel for NemoChonk NoPE Sparse MQA + DSA Lightning Indexer.
 */
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "ROCmNemoChonkMegakernels.h"
#include "ROCmNemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::rocm::nemochonk
{
    namespace
    {
        constexpr int kMQAThreads = 256;
        constexpr int kDSARowTile = 64;

        template <typename T>
        __device__ __forceinline__ T *alignUp16MQA(void *p)
        {
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
            return reinterpret_cast<T *>((addr + 15u) & ~uintptr_t{15u});
        }

        __device__ __forceinline__ uint32_t floatToOrderedUint(float f)
        {
            if (isnan(f))
                return 0u;
            const uint32_t u = __float_as_uint(f);
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        }

        /** @brief 256-thread block exclusive prefix sum of binary flags in s_scan[16]; returns total block count. */
        __device__ __forceinline__ int blockBinaryPrefixSum256(int flag, int *s_scan, int &rank_out)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int wf = warpSize;
            const int lane = tid & (wf - 1);
            const int wave = tid / wf;
            const int nwaves = 256 / wf;

            int v = flag;
            for (int off = 1; off < wf; off <<= 1)
            {
                const int up = __shfl_up(v, off, wf);
                if (lane >= off)
                    v += up;
            }
            if (lane == wf - 1)
                s_scan[wave] = v;
            __syncthreads();
            if (tid == 0)
            {
                int acc = 0;
                for (int w = 0; w < nwaves; ++w)
                {
                    const int c = s_scan[w];
                    s_scan[w] = acc;
                    acc += c;
                }
                s_scan[nwaves] = acc;
            }
            __syncthreads();
            rank_out = s_scan[wave] + v - flag;
            const int total = s_scan[nwaves];
            __syncthreads();
            return total;
        }

        struct DSATileSmemROCm
        {
            float ik[128][32]; // 16,384 B: transposed [d][k], loaded ONCE per 32-key tile across all idx_heads
            float iq[32][64];  //  8,192 B: transposed [d][q], 32-dim slice of all 64 queries (0 bank conflicts!)
        };
        static_assert(sizeof(DSATileSmemROCm) == 24576u);

        /**
         * @brief Exact 4-pass IEEE-754 order-preserving 256-bin radix top-k for ONE prefill row, followed by the
         *        deterministic ascending-index prefix scatter (strictly greater keys first, then threshold ties in
         *        ascending index order until `top_k`). The greater-than and threshold-tie scatters share ONE
         *        inlined block prefix-sum loop (phase 0/1) to keep both prefill megakernels under 512 KB on gfx1100.
         */
        __device__ __forceinline__ void prefillRadixTopKRowROCm(
            const float *__restrict__ sc,
            int32_t *__restrict__ out_k,
            int causal_len,
            int top_k,
            int32_t *s_hist,
            int32_t *s_scan,
            uint32_t *s_prefix,
            int32_t *s_krem)
        {
            const int tid_s = static_cast<int>(threadIdx.x);
            if (tid_s == 0)
            {
                (*s_prefix) = 0u;
                (*s_krem) = top_k;
            }
            __syncthreads();

            for (int pass = 0; pass < 4; ++pass)
            {
                const uint32_t prefix = (*s_prefix);
                const int shift = 24 - pass * 8;
                const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
                s_hist[tid_s] = 0;
                __syncthreads();
                for (int ik = tid_s; ik < causal_len; ik += 256)
                {
                    const uint32_t key = floatToOrderedUint(sc[ik]);
                    if ((key & mask) == prefix)
                        atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1);
                }
                __syncthreads();
                if (tid_s == 0)
                {
                    int k_rem = (*s_krem);
                    int acc = 0;
                    uint32_t chosen = 0u;
                    for (int bin = 255; bin >= 0; --bin)
                    {
                        const int cnt = s_hist[bin];
                        if (acc + cnt >= k_rem)
                        {
                            k_rem -= acc;
                            chosen = static_cast<uint32_t>(bin);
                            break;
                        }
                        acc += cnt;
                    }
                    (*s_prefix) = prefix | (chosen << shift);
                    (*s_krem) = k_rem;
                }
                __syncthreads();
            }

            const uint32_t thresh_key = (*s_prefix);
            int written = 0;
            // Phase 0 scatters strictly-greater keys; phase 1 fills threshold ties in ascending index order.
#pragma unroll 1
            for (int phase = 0; phase < 2; ++phase)
            {
#pragma unroll 1
                for (int base = 0; base < causal_len && written < top_k; base += 256)
                {
                    const int ik = base + tid_s;
                    int flag = 0;
                    if (ik < causal_len)
                    {
                        const uint32_t key = floatToOrderedUint(sc[ik]);
                        flag = (phase == 0) ? (key > thresh_key ? 1 : 0) : (key == thresh_key ? 1 : 0);
                    }
                    int rank = 0;
                    const int n_flag = blockBinaryPrefixSum256(flag, s_scan, rank);
                    if (flag && (written + rank) < top_k)
                        out_k[written + rank] = ik;
                    written += n_flag;
                }
            }
        }

        /**
         * @brief BK=8 shared-KV prefill MQA FlashAttention tile (4 waves = 4 Q-heads per CTA share one 8-key LDS
         *        K/V tile; per-key online softmax with `#pragma unroll 1` keeps both prefill megakernels under the
         *        512 KB kernel .text budget on gfx906 and gfx1100 with 0B spills).
         */
        __device__ __forceinline__ void prefillSharedKVAttentionROCm(
            const float *__restrict__ Q,
            float *__restrict__ attn_out,
            const int32_t *__restrict__ idx_topk,
            const float *__restrict__ kv_k_cache,
            const float *__restrict__ kv_v_cache,
            void *s_gemm,
            int M,
            int qh,
            int hd,
            int past,
            int idx_top_k,
            bool use_sparse,
            float attn_scale)
        {
            const int wlane = threadIdx.x & 63;
            auto Q_ptr = [&]() { return Q; };
            auto attn_out_ptr = [&]() { return attn_out; };
            auto idx_topk_ptr = [&]() { return idx_topk; };
            // BK=8 Shared-KV Prefill MQA: 4 waves = 4 Q-heads share ONE 8-key LDS K/V tile
            // (4x less HBM2 KV traffic, 8x fewer __syncthreads() and softmax rescales, 16 KB overlaid in s_gemm).
            // One head per wave keeps the gfx1100 PrefillUniversal kernel under the 512 KB .text budget.
            constexpr float kLog2E = 1.44269504088896340736f;
            constexpr int kBK = 8;
            float *s_kv_k = reinterpret_cast<float *>(s_gemm);   // [8][256] = 8 KB
            float *s_kv_v = s_kv_k + kBK * 256;                   // [8][256] = 8 KB
            float4 *s_kv_k4 = reinterpret_cast<float4 *>(s_kv_k);
            float4 *s_kv_v4 = reinterpret_cast<float4 *>(s_kv_v);
            const int wave = static_cast<int>(threadIdx.x) >> 6;
            const int tid_m = static_cast<int>(threadIdx.x);
            const int h_groups = (qh + 3) >> 2;
            const int total_cta_tasks = M * h_groups;
            for (int task_cta = static_cast<int>(blockIdx.x); task_cta < total_cta_tasks; task_cta += static_cast<int>(gridDim.x))
            {
                const int t = task_cta / h_groups;
                const int hg = task_cta - t * h_groups;
                const int causal_len = past + t + 1;
                const bool sparse_row = use_sparse && (causal_len > idx_top_k);
                const int n_attend = sparse_row ? idx_top_k : causal_len;
                const int32_t *sel = sparse_row ? (idx_topk_ptr() + static_cast<size_t>(t) * idx_top_k) : nullptr;
                const int h = hg * 4 + wave;
                const bool valid_h = (h < qh);
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                if (valid_h)
                {
                    const float *qr = Q_ptr() + (static_cast<size_t>(t) * qh + h) * hd;
                    q0 = qr[wlane] * attn_scale;       q1 = qr[wlane + 64] * attn_scale;
                    q2 = qr[wlane + 128] * attn_scale; q3 = qr[wlane + 192] * attn_scale;
                }
                float m_i = -INFINITY, l_i = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int i0 = 0; i0 < n_attend; i0 += kBK)
                {
                    const int bk = min(kBK, n_attend - i0);
                    const int n_f4 = bk * 64;
                    for (int idx = tid_m; idx < n_f4; idx += 256)
                    {
                        const int kb = idx >> 6;
                        const int d4 = idx & 63;
                        const int ik = sel ? sel[i0 + kb] : (i0 + kb);
                        s_kv_k4[idx] = reinterpret_cast<const float4 *>(kv_k_cache + static_cast<size_t>(ik) * hd)[d4];
                        s_kv_v4[idx] = reinterpret_cast<const float4 *>(kv_v_cache + static_cast<size_t>(ik) * hd)[d4];
                    }
                    __syncthreads();
                    if (valid_h)
                    {
                        // Per-key online softmax over the LDS-resident tile (`#pragma unroll 1` keeps .text small).
#pragma unroll 1
                        for (int kb = 0; kb < bk; ++kb)
                        {
                            const float *kr = s_kv_k + kb * 256;
                            const float *vr = s_kv_v + kb * 256;
                            const float dot = fmaf(q0, kr[wlane], fmaf(q1, kr[wlane + 64],
                                              fmaf(q2, kr[wlane + 128], q3 * kr[wlane + 192])));
                            const float sv = waveReduceSum(dot);
                            const float m_new = fmaxf(m_i, sv);
                            const float alpha = (i0 + kb == 0) ? 0.0f : exp2f((m_i - m_new) * kLog2E);
                            const float pv = exp2f((sv - m_new) * kLog2E);
                            l_i = l_i * alpha + pv;
                            a0 = fmaf(pv, vr[wlane], a0 * alpha);
                            a1 = fmaf(pv, vr[wlane + 64], a1 * alpha);
                            a2 = fmaf(pv, vr[wlane + 128], a2 * alpha);
                            a3 = fmaf(pv, vr[wlane + 192], a3 * alpha);
                            m_i = m_new;
                        }
                    }
                    __syncthreads();
                }
                if (valid_h)
                {
                    float *o_row = attn_out_ptr() + (static_cast<size_t>(t) * qh + h) * hd;
                    const float inv_l = 1.0f / l_i;
                    o_row[wlane] = a0 * inv_l;       o_row[wlane + 64] = a1 * inv_l;
                    o_row[wlane + 128] = a2 * inv_l; o_row[wlane + 192] = a3 * inv_l;
                }
            }
        }

        template <bool kPrefill, bool kFastOnly>
        __device__ __forceinline__ void runNemoChonkMQADSABody(
            const MQADSAMegakernelInvocation &inv,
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
            const int qh = inv.local_q_heads;
            const int hd = inv.head_dim;
            const int q_dim = qh * hd;
            const int past = inv.device_past_len ? *inv.device_past_len : inv.past_len;
            const int total_kv = past + M;

            float *scratch = static_cast<float *>(inv.scratch);
            auto cur_ptr = [&]() { return scratch; };
            auto Q_ptr = [&]() { return cur_ptr() + static_cast<size_t>(M) * H; };
            auto K_ptr = [&]() { return Q_ptr() + static_cast<size_t>(M) * q_dim; };
            auto V_ptr = [&]() { return K_ptr() + static_cast<size_t>(M) * hd; };
            auto idx_k_raw_ptr = [&]() { return V_ptr() + static_cast<size_t>(M) * hd; };
            auto idx_q_ln_ptr = [&]() { return idx_k_raw_ptr() + static_cast<size_t>(M) * inv.idx_dim; };
            auto idx_q_ptr = [&]() { return idx_q_ln_ptr() + static_cast<size_t>(M) * H; };
            auto idx_w_ptr = [&]() { return idx_q_ptr() + static_cast<size_t>(M) * inv.idx_heads * inv.idx_dim; };
            auto attn_out_ptr = [&]() { return alignUp16MQA<float>(idx_w_ptr() + static_cast<size_t>(M) * inv.idx_heads); };
            auto idx_topk_ptr = [&]() { return alignUp16MQA<int32_t>(attn_out_ptr() + static_cast<size_t>(M) * q_dim); };
            const int max_k = max(H, q_dim);
            const int max_nb = max_k >> 5;
            auto q8_codes_ptr = [&]() { return alignUp16MQA<int8_t>(idx_topk_ptr() + static_cast<size_t>(M) * inv.idx_top_k); };
            auto q8_scales_ptr = [&]() { return alignUp16MQA<float>(q8_codes_ptr() + static_cast<size_t>(M) * max_k); };
            auto q8_sums_ptr = [&]() { return alignUp16MQA<int32_t>(q8_scales_ptr() + static_cast<size_t>(M) * max_nb); };
            auto split_buf_ptr = [&]() { return alignUp16MQA<float>(q8_sums_ptr() + static_cast<size_t>(M) * max_nb * 4u); };
            auto idx_scores_ptr = [&]() {
                const size_t split_floats = (M <= 16) ? (static_cast<size_t>(M) * qh * 32u * (static_cast<size_t>(hd) + 2u)) : 0u;
                return alignUp16MQA<float>(split_buf_ptr() + split_floats);
            };
            auto radix_hist_ptr = [&]() {
                const size_t score_rows = static_cast<size_t>(min(M, kDSARowTile));
                return alignUp16MQA<int32_t>(idx_scores_ptr() + score_rows * static_cast<size_t>(max(1, total_kv)));
            };

            if constexpr (!kPrefill)
            {
                float *par_ss = (inv.scratch_bytes >= 2048u)
                    ? reinterpret_cast<float *>(static_cast<uint8_t *>(inv.scratch) + inv.scratch_bytes - 2048u)
                    : nullptr;
                if (!inv.is_mtp_plain_residual &&
                    (inv.prev_epilogue.kind == PrevEpilogueKind::PlainWideResWrite ||
                     inv.prev_epilogue.kind == PrevEpilogueKind::None))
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
                    grid.sync();
                }
                else
                {
                    const bool defer_wr = (!inv.is_mtp_plain_residual &&
                                           inv.prev_epilogue.kind == PrevEpilogueKind::MoELatentUpWideResWrite);
                    cooperativePrevEpilogue<kPrefill, kFastOnly, kFastOnly && !kPrefill>(
                        grid, iq_tables, inv.prev_epilogue, inv.streams, M, H, 768, scratch, s_reduce, s_gemm, par_ss, defer_wr);
                    if (inv.is_mtp_plain_residual)
                    {
                        cooperativeRMSNorm(inv.streams, inv.attn_norm_w, cur_ptr(), M, H, inv.rms_eps, s_reduce);
                        if (inv.has_moe_shortcut)
                            cooperativeRMSNorm(inv.streams, inv.ffn_pre_exp_norm_w, inv.shortcut_out, M, H, inv.rms_eps, s_reduce);
                        grid.sync();
                        cooperativeQuantizeRowsQ8(cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, H);
                        grid.sync();
                    }
                    else
                    {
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
                        grid.sync();
                    }
                }
            }
            else
            {
                cooperativePrevEpilogue<kPrefill, kFastOnly>(grid, iq_tables, inv.prev_epilogue, inv.streams, M, H, 768, scratch, s_reduce, s_gemm);
                if (inv.is_mtp_plain_residual)
                {
                    cooperativeRMSNorm(inv.streams, inv.attn_norm_w, cur_ptr(), M, H, inv.rms_eps, s_reduce);
                    if (inv.has_moe_shortcut)
                        cooperativeRMSNorm(inv.streams, inv.ffn_pre_exp_norm_w, inv.shortcut_out, M, H, inv.rms_eps, s_reduce);
                }
                else
                {
                    cooperativeWideResReadNorm(inv.streams, inv.hc_attn_read, inv.attn_norm_w, cur_ptr(), M, H, inv.rms_eps, s_reduce);
                    if (inv.has_moe_shortcut)
                        cooperativeWideResReadNorm(inv.streams, inv.hc_moe_read, inv.ffn_pre_exp_norm_w,
                                                   inv.shortcut_out, M, H, inv.rms_eps, s_reduce);
                }
                grid.sync();
                cooperativeQuantizeRowsQ8(cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, H);
                grid.sync();
            }

            const bool use_sparse = (total_kv > inv.idx_top_k);
            const int n_proj = use_sparse ? 5 : 4;
            const float idx_w_scale = rsqrtf(static_cast<float>(inv.idx_heads * inv.idx_dim));
            if constexpr (!kPrefill)
            {
                // Batch ONLY the 4 big Q8_0 projections (wq, wk, wv, idx_k) so F32 idx_proj (UD-Q4_K_XL) NEVER breaks BatchQ8!
                if (threadIdx.x == 0)
                {
                    int running = 0;
                    bool all_q8 = true;
                    fillBatchQ8Slot(s_projs[0], inv.wq, Q_ptr(), q_dim, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[1], inv.wk, K_ptr(), hd, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[2], inv.wv, V_ptr(), hd, 1.0f, running, all_q8);
                    fillBatchQ8Slot(s_projs[3], inv.idx_k, idx_k_raw_ptr(), inv.idx_dim, 1.0f, running, all_q8);
                    *s_all_q8 = all_q8 ? 1 : 0;
                }
                __syncthreads();
                if constexpr (kFastOnly)
                {
                    cooperativeMatmulBatchQ8Decode(q8_codes_ptr(), q8_scales_ptr(), s_projs, 4, M);
                }
                else if (*s_all_q8 != 0)
                {
                    cooperativeMatmulBatchQ8Decode(q8_codes_ptr(), q8_scales_ptr(), s_projs, 4, M);
                }
                else
                {
                    for (int p = 0; p < 4; ++p)
                    {
                        MatrixDesc mw{};
                        float *dst = nullptr;
                        int stride = 0;
                        switch (p)
                        {
                        case 0: mw = inv.wq; dst = Q_ptr(); stride = q_dim; break;
                        case 1: mw = inv.wk; dst = K_ptr(); stride = hd; break;
                        case 2: mw = inv.wv; dst = V_ptr(); stride = hd; break;
                        default: mw = inv.idx_k; dst = idx_k_raw_ptr(); stride = inv.idx_dim; break;
                        }
                        cooperativeMatmul<false, false, false>(iq_tables, cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), mw, dst, M, stride, 1.0f, nullptr);
                    }
                }
                if (use_sparse)
                {
                    cooperativeMatmul<false, false, kFastOnly>(iq_tables, cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.idx_proj, idx_w_ptr(), M, inv.idx_heads, idx_w_scale, nullptr);
                }
            }
            else
            {
                for (int p = 0; p < n_proj; ++p)
                {
                    if (inv.kv_cache_only && (p == 0 || p >= 4))
                        continue;
                    MatrixDesc mw{};
                    float *dst = nullptr;
                    int stride = 0;
                    float alpha = 1.0f;
                    switch (p)
                    {
                    case 0: mw = inv.wq; dst = Q_ptr(); stride = q_dim; break;
                    case 1: mw = inv.wk; dst = K_ptr(); stride = hd; break;
                    case 2: mw = inv.wv; dst = V_ptr(); stride = hd; break;
                    case 3: mw = inv.idx_k; dst = idx_k_raw_ptr(); stride = inv.idx_dim; break;
                    default: mw = inv.idx_proj; dst = idx_w_ptr(); stride = inv.idx_heads; alpha = idx_w_scale; break;
                    }
                    cooperativeMatmul<false, kPrefill, kFastOnly>(iq_tables, cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), mw, dst, M, stride, alpha, s_gemm);
                }
            }
            grid.sync();

            const int gtid = blockIdx.x * blockDim.x + threadIdx.x;
            const int gstride = gridDim.x * blockDim.x;
            for (int idx = gtid; idx < M * hd; idx += gstride)
            {
                const int t = idx / hd;
                const int d = idx - t * hd;
                const size_t dst = static_cast<size_t>(past + t) * hd + d;
                inv.kv_k_cache[dst] = K_ptr()[idx];
                inv.kv_v_cache[dst] = V_ptr()[idx];
            }
            for (int t = blockIdx.x; t < M; t += gridDim.x)
            {
                const float *src = idx_k_raw_ptr() + static_cast<size_t>(t) * inv.idx_dim;
                float *dst = inv.idx_k_cache + static_cast<size_t>(past + t) * inv.idx_dim;
                float sum = 0.0f;
                for (int d = threadIdx.x; d < inv.idx_dim; d += blockDim.x)
                    sum += src[d];
                const float mean = blockReduceSum(sum, s_reduce) / static_cast<float>(inv.idx_dim);
                float var = 0.0f;
                for (int d = threadIdx.x; d < inv.idx_dim; d += blockDim.x)
                {
                    const float diff = src[d] - mean;
                    var += diff * diff;
                }
                const float inv_std = rsqrtf(blockReduceSum(var, s_reduce) / static_cast<float>(inv.idx_dim) + inv.ln_eps);
                for (int d = threadIdx.x; d < inv.idx_dim; d += blockDim.x)
                    dst[d] = (src[d] - mean) * inv_std * inv.idx_k_norm_w[d] + inv.idx_k_norm_b[d];
            }
            if (inv.kv_cache_only)
            {
                if (inv.device_cached_tokens_mut && blockIdx.x == 0 && threadIdx.x == 0)
                {
                    const int prev = *inv.device_cached_tokens_mut;
                    const int next = prev + M;
                    *inv.device_cached_tokens_mut = (inv.max_ctx > 0 && next > inv.max_ctx) ? inv.max_ctx : next;
                    if (inv.device_ring_head_mut && inv.max_ctx > 0)
                        *inv.device_ring_head_mut = (*inv.device_ring_head_mut + M) % inv.max_ctx;
                }
                return;
            }
            if (use_sparse)
                cooperativeLayerNorm(cur_ptr(), inv.idx_q_norm_w, inv.idx_q_norm_b, idx_q_ln_ptr(), M, H, inv.ln_eps, s_reduce);
            grid.sync();

            if (use_sparse)
            {
                cooperativeQuantizeRowsQ8(idx_q_ln_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, H);
                grid.sync();
                cooperativeMatmul<false, kPrefill, kFastOnly, kFastOnly && !kPrefill>(iq_tables, idx_q_ln_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.idx_q_b, idx_q_ptr(), M, inv.idx_heads * inv.idx_dim, 1.0f, s_gemm);
                grid.sync();

                __shared__ int32_t s_hist[256];
                __shared__ int32_t s_scan[16];
                const int tid_s = static_cast<int>(threadIdx.x);
                const int wlane_s = tid_s & 63;

                if constexpr (!kPrefill)
                {
                    // Decode (M <= 16): read each ik_vec ONCE across all M rows & all 32 heads (0-ULP serial==MTP!)
                    const int gwave = gtid >> 6;
                    const int nwaves_grid = gstride >> 6;
                    if (inv.idx_dim == 128)
                    {
                        for (int ik = gwave; ik < total_kv; ik += nwaves_grid)
                        {
                            const float2 ik2 = *reinterpret_cast<const float2 *>(inv.idx_k_cache + static_cast<size_t>(ik) * 128u + static_cast<size_t>(wlane_s) * 2u);
                            for (int t = 0; t < M; ++t)
                            {
                                const int causal_len = past + t + 1;
                                if (ik >= causal_len)
                                {
                                    if (wlane_s == 0)
                                        idx_scores_ptr()[static_cast<size_t>(t) * total_kv + ik] = -INFINITY;
                                    continue;
                                }
                                const float *iq_t = idx_q_ptr() + static_cast<size_t>(t) * inv.idx_heads * 128u;
                                const float *iw_t = idx_w_ptr() + static_cast<size_t>(t) * inv.idx_heads;
                                float total_sc = 0.0f;
                                for (int h = 0; h < inv.idx_heads; ++h)
                                {
                                    const float2 iq2 = *reinterpret_cast<const float2 *>(iq_t + static_cast<size_t>(h) * 128u + static_cast<size_t>(wlane_s) * 2u);
                                    float dot = fmaf(iq2.y, ik2.y, iq2.x * ik2.x);
                                    dot = waveReduceSum(dot);
                                    total_sc = fmaf(fmaxf(dot, 0.0f), iw_t[h], total_sc);
                                }
                                if (wlane_s == 0)
                                    idx_scores_ptr()[static_cast<size_t>(t) * total_kv + ik] = total_sc;
                            }
                        }
                    }
                    else
                    {
                        const int global_subwarp = gtid >> 5;
                        const int total_subwarps = gstride >> 5;
                        const int lane32 = tid_s & 31;
                        const int total_pairs = M * total_kv;
                        for (int pair = global_subwarp; pair < total_pairs; pair += total_subwarps)
                        {
                            const int t = pair / total_kv;
                            const int ik = pair - t * total_kv;
                            if (ik >= past + t + 1)
                            {
                                if (lane32 == 0)
                                    idx_scores_ptr()[pair] = -INFINITY;
                                continue;
                            }
                            const float *ik_vec = inv.idx_k_cache + static_cast<size_t>(ik) * inv.idx_dim;
                            const float *iq_t = idx_q_ptr() + static_cast<size_t>(t) * inv.idx_heads * inv.idx_dim;
                            const float *iw_t = idx_w_ptr() + static_cast<size_t>(t) * inv.idx_heads;
                            float total_sc = 0.0f;
                            for (int h = 0; h < inv.idx_heads; ++h)
                            {
                                const float *iq_h = iq_t + static_cast<size_t>(h) * inv.idx_dim;
                                float dot = 0.0f;
                                for (int d = lane32; d < inv.idx_dim; d += 32)
                                    dot += iq_h[d] * ik_vec[d];
                                dot = warp32ReduceSum(dot);
                                total_sc += fmaxf(dot, 0.0f) * iw_t[h];
                            }
                            if (lane32 == 0)
                                idx_scores_ptr()[pair] = total_sc;
                        }
                    }
                    grid.sync();

                    // Adaptive L2-resident radix top-k: 1 CTA in LDS (0 grid.sync!) for L<=4096, <=32 CTAs (<=32 KB L2!) for L<=64K!
                    int32_t *g_hist = radix_hist_ptr();
                    int32_t *cta_gt_off = g_hist + 256 * 256;
                    int32_t *cta_eq_off = cta_gt_off + 257;
                    int32_t *rmeta = cta_eq_off + 257;
                    const int b_id = static_cast<int>(blockIdx.x);
                    const int max_ctas_cap = min(static_cast<int>(gridDim.x), 32);

                    for (int t = 0; t < M; ++t)
                    {
                        const int causal_len = past + t + 1;
                        if (causal_len <= inv.idx_top_k)
                            continue;
                        const float *sc = idx_scores_ptr() + static_cast<size_t>(t) * total_kv;
                        int32_t *out_k = idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k;

                        if (causal_len <= 4096)
                        {
                            // Single-CTA LDS-only exact radix top-k + 0-atomic scatter (ZERO g_hist traffic, ZERO inner grid.sync!)
                            if (b_id == 0)
                            {
                                __shared__ uint32_t s_pref_d;
                                __shared__ int32_t s_krem_d;
                                __shared__ int32_t s_done_d;
                                if (tid_s == 0)
                                {
                                    s_pref_d = 0u;
                                    s_krem_d = inv.idx_top_k;
                                    s_done_d = 0;
                                }
                                __syncthreads();
                                for (int pass = 0; pass < 4; ++pass)
                                {
                                    if (s_done_d)
                                        break;
                                    const uint32_t prefix = s_pref_d;
                                    const int shift = 24 - pass * 8;
                                    const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
                                    s_hist[tid_s] = 0;
                                    __syncthreads();
                                    for (int ik = tid_s; ik < causal_len; ik += 256)
                                    {
                                        const uint32_t key = floatToOrderedUint(sc[ik]);
                                        if ((key & mask) == prefix)
                                            atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1);
                                    }
                                    __syncthreads();
                                    if (tid_s == 0)
                                    {
                                        int k_rem = s_krem_d;
                                        int acc = 0;
                                        uint32_t chosen = 0u;
                                        int chosen_cnt = 0;
                                        for (int bin = 255; bin >= 0; --bin)
                                        {
                                            const int cnt = s_hist[bin];
                                            if (acc + cnt >= k_rem)
                                            {
                                                k_rem -= acc;
                                                chosen = static_cast<uint32_t>(bin);
                                                chosen_cnt = cnt;
                                                break;
                                            }
                                            acc += cnt;
                                        }
                                        s_pref_d = prefix | (chosen << shift);
                                        s_krem_d = k_rem;
                                        if (k_rem == chosen_cnt)
                                            s_done_d = 1;
                                    }
                                    __syncthreads();
                                }
                                const uint32_t thresh_key = s_pref_d;
                                int written = 0;
                                for (int base = 0; base < causal_len; base += 256)
                                {
                                    const int ik = base + tid_s;
                                    const int is_gt = (ik < causal_len && floatToOrderedUint(sc[ik]) > thresh_key) ? 1 : 0;
                                    int rank = 0;
                                    const int n_gt = blockBinaryPrefixSum256(is_gt, s_scan, rank);
                                    if (is_gt && (written + rank) < inv.idx_top_k)
                                        out_k[written + rank] = ik;
                                    written += n_gt;
                                }
                                if (written < inv.idx_top_k)
                                {
                                    for (int base = 0; base < causal_len && written < inv.idx_top_k; base += 256)
                                    {
                                        const int ik = base + tid_s;
                                        const int is_eq = (ik < causal_len && floatToOrderedUint(sc[ik]) == thresh_key) ? 1 : 0;
                                        int rank = 0;
                                        const int n_eq = blockBinaryPrefixSum256(is_eq, s_scan, rank);
                                        if (is_eq && (written + rank) < inv.idx_top_k)
                                            out_k[written + rank] = ik;
                                        written += n_eq;
                                    }
                                }
                            }
                            grid.sync();
                            continue;
                        }

                        const int active_ctas = min(max_ctas_cap, max(1, (causal_len + 2047) >> 11));
                        const int chunk = (causal_len + active_ctas - 1) / active_ctas;
                        const int beg_b = min(causal_len, b_id * chunk);
                        const int end_b = min(causal_len, beg_b + chunk);

                        if (b_id == 0 && tid_s == 0)
                        {
                            rmeta[0] = 0;
                            rmeta[1] = inv.idx_top_k;
                            rmeta[3] = 0;
                        }
                        grid.sync();

                        for (int pass = 0; pass < 4; ++pass)
                        {
                            if (rmeta[3] != 0)
                                break;
                            const uint32_t prefix = static_cast<uint32_t>(rmeta[0]);
                            const int shift = 24 - pass * 8;
                            const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
                            if (b_id < active_ctas)
                            {
                                s_hist[tid_s] = 0;
                                __syncthreads();
                                for (int ik = beg_b + tid_s; ik < end_b; ik += 256)
                                {
                                    const uint32_t key = floatToOrderedUint(sc[ik]);
                                    if ((key & mask) == prefix)
                                        atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1);
                                }
                                __syncthreads();
                                g_hist[b_id * 256 + tid_s] = s_hist[tid_s];
                            }
                            grid.sync();
                            if (b_id == 0)
                            {
                                int sum_b = 0;
                                for (int c = 0; c < active_ctas; ++c)
                                    sum_b += g_hist[c * 256 + tid_s];
                                s_hist[tid_s] = sum_b;
                                __syncthreads();
                                if (tid_s == 0)
                                {
                                    int k_rem = rmeta[1];
                                    int acc = 0;
                                    uint32_t chosen = 0u;
                                    int chosen_cnt = 0;
                                    for (int bin = 255; bin >= 0; --bin)
                                    {
                                        const int cnt = s_hist[bin];
                                        if (acc + cnt >= k_rem)
                                        {
                                            k_rem -= acc;
                                            chosen = static_cast<uint32_t>(bin);
                                            chosen_cnt = cnt;
                                            break;
                                        }
                                        acc += cnt;
                                    }
                                    rmeta[0] = static_cast<int32_t>(prefix | (chosen << shift));
                                    rmeta[1] = k_rem;
                                    if (k_rem == chosen_cnt)
                                        rmeta[3] = 1;
                                }
                            }
                            grid.sync();
                        }

                        const uint32_t thresh_key = static_cast<uint32_t>(rmeta[0]);
                        if (b_id < active_ctas)
                        {
                            int l_gt = 0, l_eq = 0;
                            for (int ik = beg_b + tid_s; ik < end_b; ik += 256)
                            {
                                const uint32_t key = floatToOrderedUint(sc[ik]);
                                l_gt += (key > thresh_key) ? 1 : 0;
                                l_eq += (key == thresh_key) ? 1 : 0;
                            }
                            const int wf = warpSize;
                            const int lane_w = tid_s & (wf - 1);
                            const int wave_w = tid_s / wf;
                            for (int off = wf >> 1; off > 0; off >>= 1)
                            {
                                l_gt += __shfl_xor(l_gt, off, wf);
                                l_eq += __shfl_xor(l_eq, off, wf);
                            }
                            if (lane_w == 0)
                            {
                                s_scan[wave_w] = l_gt;
                                s_scan[8 + wave_w] = l_eq;
                            }
                            __syncthreads();
                            if (tid_s == 0)
                            {
                                int g_sum = 0, e_sum = 0;
                                for (int w = 0; w < 256 / wf; ++w)
                                {
                                    g_sum += s_scan[w];
                                    e_sum += s_scan[8 + w];
                                }
                                cta_gt_off[b_id] = g_sum;
                                cta_eq_off[b_id] = e_sum;
                            }
                        }
                        grid.sync();
                        if (b_id == 0 && tid_s == 0)
                        {
                            int gt_acc = 0, eq_acc = 0;
                            for (int c = 0; c < active_ctas; ++c)
                            {
                                const int cg = cta_gt_off[c];
                                const int ce = cta_eq_off[c];
                                cta_gt_off[c] = gt_acc;
                                cta_eq_off[c] = eq_acc;
                                gt_acc += cg;
                                eq_acc += ce;
                            }
                            cta_gt_off[active_ctas] = gt_acc;
                            cta_eq_off[active_ctas] = eq_acc;
                            rmeta[2] = gt_acc;
                        }
                        grid.sync();

                        if (b_id < active_ctas)
                        {
                            const int total_gt = rmeta[2];
                            int gt_cur = cta_gt_off[b_id];
                            int eq_cur = cta_eq_off[b_id];
                            for (int base = beg_b; base < end_b; base += 256)
                            {
                                const int ik = base + tid_s;
                                int is_gt = 0, is_eq = 0;
                                if (ik < end_b)
                                {
                                    const uint32_t key = floatToOrderedUint(sc[ik]);
                                    is_gt = (key > thresh_key) ? 1 : 0;
                                    is_eq = (key == thresh_key) ? 1 : 0;
                                }
                                int gt_rank = 0, eq_rank = 0;
                                const int n_gt = blockBinaryPrefixSum256(is_gt, s_scan, gt_rank);
                                const int n_eq = blockBinaryPrefixSum256(is_eq, s_scan, eq_rank);
                                if (is_gt && (gt_cur + gt_rank) < inv.idx_top_k)
                                    out_k[gt_cur + gt_rank] = ik;
                                if (is_eq)
                                {
                                    const int pos = total_gt + eq_cur + eq_rank;
                                    if (pos < inv.idx_top_k)
                                        out_k[pos] = ik;
                                }
                                gt_cur += n_gt;
                                eq_cur += n_eq;
                            }
                        }
                        grid.sync();
                    }
                }
                else
                {
                    // Prefill (M > 16): tiled T_BLK=64 row batches -> <= 16 MB scratch even at 64K!
                    for (int t0 = 0; t0 < M; t0 += kDSARowTile)
                    {
                        const int tb = min(kDSARowTile, M - t0);
                        const int max_causal = past + t0 + tb;
                        if (max_causal <= inv.idx_top_k)
                            continue;

                        if (inv.idx_dim == 128 && inv.idx_heads <= 8 && s_gemm != nullptr)
                        {
                            // 64x32 transposed register-tiled DSA scorer (4x2 micro-tile per thread):
                            // loads ik[32][128] ONCE per kt tile across all idx_heads (4x less idx_k HBM traffic)
                            // and issues 1x ds_read_b128 + 1x ds_read_b64 per d for 8 FMAs (6.4x faster at 62K!).
                            auto *dsa_smem = reinterpret_cast<DSATileSmemROCm *>(s_gemm);
                            const int n_ktiles = (max_causal + 31) >> 5;
                            const int qg = tid_s >> 4; // 0..15 -> 4 Q rows: [qg*4 .. qg*4+3]
                            const int kg = tid_s & 15; // 0..15 -> 2 K cols: [kg*2 .. kg*2+1]

                            for (int kt = static_cast<int>(blockIdx.x); kt < n_ktiles; kt += static_cast<int>(gridDim.x))
                            {
                                const int ik0 = kt << 5;
                                const int k_rows = min(32, max_causal - ik0);

#pragma unroll
                                for (int pass = 0; pass < 4; ++pass)
                                {
                                    const int idx = tid_s + pass * 256;
                                    const int kr = idx >> 5;
                                    const int d4 = idx & 31;
                                    const float4 v = (kr < k_rows)
                                        ? reinterpret_cast<const float4 *>(inv.idx_k_cache + static_cast<size_t>(ik0 + kr) * 128u)[d4]
                                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                    dsa_smem->ik[d4 * 4 + 0][kr] = v.x;
                                    dsa_smem->ik[d4 * 4 + 1][kr] = v.y;
                                    dsa_smem->ik[d4 * 4 + 2][kr] = v.z;
                                    dsa_smem->ik[d4 * 4 + 3][kr] = v.w;
                                }

                                float tot00 = 0.0f, tot01 = 0.0f, tot10 = 0.0f, tot11 = 0.0f;
                                float tot20 = 0.0f, tot21 = 0.0f, tot30 = 0.0f, tot31 = 0.0f;
                                for (int h = 0; h < inv.idx_heads; ++h)
                                {
                                    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                                    float a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
                                    for (int d0 = 0; d0 < 128; d0 += 32)
                                    {
#pragma unroll
                                        for (int pass = 0; pass < 2; ++pass)
                                        {
                                            const int idx = tid_s + pass * 256;
                                            const int qr = idx >> 3;
                                            const int d4 = idx & 7;
                                            const float4 v = (qr < tb)
                                                ? reinterpret_cast<const float4 *>(
                                                      idx_q_ptr() + (static_cast<size_t>(t0 + qr) * inv.idx_heads + h) * 128u + d0)[d4]
                                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                                            dsa_smem->iq[d4 * 4 + 0][qr] = v.x;
                                            dsa_smem->iq[d4 * 4 + 1][qr] = v.y;
                                            dsa_smem->iq[d4 * 4 + 2][qr] = v.z;
                                            dsa_smem->iq[d4 * 4 + 3][qr] = v.w;
                                        }
                                        __syncthreads();
#pragma unroll 4
                                        for (int d = 0; d < 32; ++d)
                                        {
                                            const float4 qv = reinterpret_cast<const float4 *>(&dsa_smem->iq[d][qg * 4])[0];
                                            const float2 kv = reinterpret_cast<const float2 *>(&dsa_smem->ik[d0 + d][kg * 2])[0];
                                            a00 = fmaf(qv.x, kv.x, a00); a01 = fmaf(qv.x, kv.y, a01);
                                            a10 = fmaf(qv.y, kv.x, a10); a11 = fmaf(qv.y, kv.y, a11);
                                            a20 = fmaf(qv.z, kv.x, a20); a21 = fmaf(qv.z, kv.y, a21);
                                            a30 = fmaf(qv.w, kv.x, a30); a31 = fmaf(qv.w, kv.y, a31);
                                        }
                                        __syncthreads();
                                    }
                                    const int q0 = qg * 4;
                                    const float w0 = (q0 + 0 < tb) ? idx_w_ptr()[static_cast<size_t>(t0 + q0 + 0) * inv.idx_heads + h] : 0.0f;
                                    const float w1 = (q0 + 1 < tb) ? idx_w_ptr()[static_cast<size_t>(t0 + q0 + 1) * inv.idx_heads + h] : 0.0f;
                                    const float w2 = (q0 + 2 < tb) ? idx_w_ptr()[static_cast<size_t>(t0 + q0 + 2) * inv.idx_heads + h] : 0.0f;
                                    const float w3 = (q0 + 3 < tb) ? idx_w_ptr()[static_cast<size_t>(t0 + q0 + 3) * inv.idx_heads + h] : 0.0f;
                                    tot00 = fmaf(fmaxf(a00, 0.0f), w0, tot00); tot01 = fmaf(fmaxf(a01, 0.0f), w0, tot01);
                                    tot10 = fmaf(fmaxf(a10, 0.0f), w1, tot10); tot11 = fmaf(fmaxf(a11, 0.0f), w1, tot11);
                                    tot20 = fmaf(fmaxf(a20, 0.0f), w2, tot20); tot21 = fmaf(fmaxf(a21, 0.0f), w2, tot21);
                                    tot30 = fmaf(fmaxf(a30, 0.0f), w3, tot30); tot31 = fmaf(fmaxf(a31, 0.0f), w3, tot31);
                                }

                                const int c0 = ik0 + kg * 2;
                                const auto store_row = [&](int r, float v0, float v1) {
                                    const int qr = qg * 4 + r;
                                    if (qr < tb)
                                    {
                                        const int causal = past + t0 + qr + 1;
                                        if (c0 < max_causal)
                                            idx_scores_ptr()[static_cast<size_t>(qr) * total_kv + c0] = (c0 < causal) ? v0 : -INFINITY;
                                        if (c0 + 1 < max_causal)
                                            idx_scores_ptr()[static_cast<size_t>(qr) * total_kv + c0 + 1] = (c0 + 1 < causal) ? v1 : -INFINITY;
                                    }
                                };
                                store_row(0, tot00, tot01);
                                store_row(1, tot10, tot11);
                                store_row(2, tot20, tot21);
                                store_row(3, tot30, tot31);
                            }
                        }
                        else
                        {
                            const int global_subwarp = gtid >> 5;
                            const int total_subwarps = gstride >> 5;
                            const int lane32 = tid_s & 31;
                            const int total_pairs = tb * total_kv;
                            for (int pair = global_subwarp; pair < total_pairs; pair += total_subwarps)
                            {
                                const int lt = pair / total_kv;
                                const int ik = pair - lt * total_kv;
                                const int t = t0 + lt;
                                if (ik >= past + t + 1)
                                {
                                    if (lane32 == 0)
                                        idx_scores_ptr()[pair] = -INFINITY;
                                    continue;
                                }
                                const float *ik_vec = inv.idx_k_cache + static_cast<size_t>(ik) * inv.idx_dim;
                                const float *iq_t = idx_q_ptr() + static_cast<size_t>(t) * inv.idx_heads * inv.idx_dim;
                                const float *iw_t = idx_w_ptr() + static_cast<size_t>(t) * inv.idx_heads;
                                float total_sc = 0.0f;
                                for (int h = 0; h < inv.idx_heads; ++h)
                                {
                                    const float *iq_h = iq_t + static_cast<size_t>(h) * inv.idx_dim;
                                    float dot = 0.0f;
                                    for (int d = lane32; d < inv.idx_dim; d += 32)
                                        dot += iq_h[d] * ik_vec[d];
                                    dot = warp32ReduceSum(dot);
                                    total_sc += fmaxf(dot, 0.0f) * iw_t[h];
                                }
                                if (lane32 == 0)
                                    idx_scores_ptr()[pair] = total_sc;
                            }
                        }
                        grid.sync();

                        __shared__ uint32_t s_prefix;
                        __shared__ int32_t s_krem;
                        for (int lt = static_cast<int>(blockIdx.x); lt < tb; lt += static_cast<int>(gridDim.x))
                        {
                            const int t = t0 + lt;
                            const int causal_len = past + t + 1;
                            if (causal_len <= inv.idx_top_k)
                                continue;
                            prefillRadixTopKRowROCm(idx_scores_ptr() + static_cast<size_t>(lt) * total_kv,
                                                    idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k,
                                                    causal_len, inv.idx_top_k, s_hist, s_scan, &s_prefix, &s_krem);
                            __syncthreads();
                        }
                        grid.sync();
                    }
                }
            }

            // Wave64-cooperative MQA attention with Flash-Decoding Split-KV (S=16 waves/head when !kPrefill && hd==256)
            // Split count depends ONLY on causal_len (independent of M) -> strict 0-ULP serial-row equivalence!
            const float attn_scale = rsqrtf(static_cast<float>(hd));
            const int total_qh = M * qh;
            const int global_wave = gtid >> 6;
            const int total_waves = gstride >> 6;
            const int wlane = threadIdx.x & 63;

            if constexpr (!kPrefill)
            {
                constexpr int kSplits = 32;
                constexpr float kLog2E = 1.44269504088896340736f;
                // Place split-KV partials in dedicated scratch slice (sized in mqaDsaScratchBytes for M <= 16)
                float *split_buf = split_buf_ptr();
                const int stride_s = hd + 2; // [acc(256), m_i, l_i]

                // Phase 5a: Shared-KV Flash-Decoding!
                // All local Q-heads (qh <= 16, 4 on TP=4) share ONE KV head: load K/V ONCE into LDS per CTA (4 waves = 4 Q-heads!)
                // -> 4x less HBM2 KV traffic + single-cycle exp2f! Split count depends ONLY on causal_len -> 0-ULP serial equivalence!
                if (hd == 256 && qh <= 16)
                {
                    __shared__ float s_kv_k[256];
                    __shared__ float s_kv_v[256];
                    const int wave = static_cast<int>(threadIdx.x) >> 6; // 0..3
                    const int tid_m = static_cast<int>(threadIdx.x);
                    const int h_groups = (qh + 3) >> 2;
                    const int total_cta_tasks = M * h_groups * kSplits;
                    for (int task_cta = static_cast<int>(blockIdx.x); task_cta < total_cta_tasks; task_cta += static_cast<int>(gridDim.x))
                    {
                        const int sp = task_cta % kSplits;
                        const int rem = task_cta / kSplits;
                        const int hg = rem % h_groups;
                        const int t = rem / h_groups;
                        const int causal_len = past + t + 1;
                        const bool sparse_row = use_sparse && (causal_len > inv.idx_top_k);
                        const int n_attend = sparse_row ? inv.idx_top_k : causal_len;
                        const int n_splits = (n_attend >= 64) ? kSplits : 1;
                        if (sp >= n_splits)
                            continue;

                        const int chunk = (n_attend + n_splits - 1) / n_splits;
                        const int i_beg = sp * chunk;
                        const int i_end = min(n_attend, i_beg + chunk);
                        const int32_t *sel = sparse_row ? (idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k) : nullptr;
                        const int h = hg * 4 + wave;
                        const bool valid_h = (h < qh);

                        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                        if (valid_h)
                        {
                            const float *q_row = Q_ptr() + (static_cast<size_t>(t) * qh + h) * hd;
                            q0 = q_row[wlane] * attn_scale;
                            q1 = q_row[wlane + 64] * attn_scale;
                            q2 = q_row[wlane + 128] * attn_scale;
                            q3 = q_row[wlane + 192] * attn_scale;
                        }
                        float m_i = -INFINITY;
                        float l_i = 0.0f;
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                        for (int i = i_beg; i < i_end; ++i)
                        {
                            const int ik = sel ? sel[i] : i;
                            if (tid_m < 64)
                            {
                                reinterpret_cast<float4 *>(s_kv_k)[tid_m] =
                                    reinterpret_cast<const float4 *>(inv.kv_k_cache + static_cast<size_t>(ik) * hd)[tid_m];
                            }
                            else if (tid_m < 128)
                            {
                                const int j = tid_m - 64;
                                reinterpret_cast<float4 *>(s_kv_v)[j] =
                                    reinterpret_cast<const float4 *>(inv.kv_v_cache + static_cast<size_t>(ik) * hd)[j];
                            }
                            __syncthreads();
                            if (valid_h)
                            {
                                const float dot = q0 * s_kv_k[wlane] + q1 * s_kv_k[wlane + 64] +
                                                  q2 * s_kv_k[wlane + 128] + q3 * s_kv_k[wlane + 192];
                                const float score = waveReduceSum(dot);
                                const float m_new = fmaxf(m_i, score);
                                const float alpha = (i == i_beg) ? 0.0f : exp2f((m_i - m_new) * kLog2E);
                                const float p = exp2f((score - m_new) * kLog2E);
                                l_i = l_i * alpha + p;
                                a0 = fmaf(p, s_kv_v[wlane], a0 * alpha);
                                a1 = fmaf(p, s_kv_v[wlane + 64], a1 * alpha);
                                a2 = fmaf(p, s_kv_v[wlane + 128], a2 * alpha);
                                a3 = fmaf(p, s_kv_v[wlane + 192], a3 * alpha);
                                m_i = m_new;
                            }
                            __syncthreads();
                        }
                        if (valid_h)
                        {
                            const int task = t * qh + h;
                            if (n_splits == 1)
                            {
                                float *o_row = attn_out_ptr() + static_cast<size_t>(task) * hd;
                                const float inv_l = 1.0f / l_i;
                                o_row[wlane] = a0 * inv_l;
                                o_row[wlane + 64] = a1 * inv_l;
                                o_row[wlane + 128] = a2 * inv_l;
                                o_row[wlane + 192] = a3 * inv_l;
                            }
                            else
                            {
                                float *dst = split_buf + (static_cast<size_t>(task) * kSplits + sp) * stride_s;
                                dst[wlane] = a0;
                                dst[wlane + 64] = a1;
                                dst[wlane + 128] = a2;
                                dst[wlane + 192] = a3;
                                if (wlane == 0)
                                {
                                    dst[hd + 0] = m_i;
                                    dst[hd + 1] = l_i;
                                }
                            }
                        }
                    }
                    grid.sync();

                    // Phase 5b: Parallel 1-CTA-per-head deterministic log-sum-exp combine (256 threads = 1 thread per d!)
                    __shared__ float s_sp_w[kSplits];
                    __shared__ float s_inv_ltot;
                    for (int task = static_cast<int>(blockIdx.x); task < total_qh; task += static_cast<int>(gridDim.x))
                    {
                        const int t = task / qh;
                        const int causal_len = past + t + 1;
                        const bool sparse_row = use_sparse && (causal_len > inv.idx_top_k);
                        const int n_attend = sparse_row ? inv.idx_top_k : causal_len;
                        if (n_attend < 64)
                            continue;
                        if (tid_m == 0)
                        {
                            float m_tot = -INFINITY;
                            for (int sp = 0; sp < kSplits; ++sp)
                            {
                                const float *src = split_buf + (static_cast<size_t>(task) * kSplits + sp) * stride_s;
                                if (src[hd + 1] > 0.0f)
                                    m_tot = fmaxf(m_tot, src[hd + 0]);
                            }
                            float l_tot = 0.0f;
                            for (int sp = 0; sp < kSplits; ++sp)
                            {
                                const float *src = split_buf + (static_cast<size_t>(task) * kSplits + sp) * stride_s;
                                const float ls = src[hd + 1];
                                const float w = (ls > 0.0f) ? exp2f((src[hd + 0] - m_tot) * kLog2E) : 0.0f;
                                s_sp_w[sp] = w;
                                l_tot += ls * w;
                            }
                            s_inv_ltot = 1.0f / l_tot;
                        }
                        __syncthreads();
                        float acc = 0.0f;
                        for (int sp = 0; sp < kSplits; ++sp)
                        {
                            const float w = s_sp_w[sp];
                            if (w > 0.0f)
                                acc = fmaf(split_buf[(static_cast<size_t>(task) * kSplits + sp) * stride_s + tid_m], w, acc);
                        }
                        attn_out_ptr()[static_cast<size_t>(task) * hd + tid_m] = acc * s_inv_ltot;
                        __syncthreads();
                    }
                    grid.sync();
                }
                else
                {
                    for (int task = global_wave; task < total_qh; task += total_waves)
                    {
                        const int t = task / qh;
                        const int h = task - t * qh;
                        const int causal_len = past + t + 1;
                        const bool sparse_row = use_sparse && (causal_len > inv.idx_top_k);
                        const int n_attend = sparse_row ? inv.idx_top_k : causal_len;
                        const int32_t *sel = sparse_row ? (idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k) : nullptr;
                        const float *q_row = Q_ptr() + (static_cast<size_t>(t) * qh + h) * hd;
                        float *o_row = attn_out_ptr() + (static_cast<size_t>(t) * qh + h) * hd;
                        float m_i = -INFINITY;
                        float l_i = 0.0f;
                        for (int d = wlane; d < hd; d += 64)
                            o_row[d] = 0.0f;
                        for (int i = 0; i < n_attend; ++i)
                        {
                            const int ik = sel ? sel[i] : i;
                            const float *k_row = inv.kv_k_cache + static_cast<size_t>(ik) * hd;
                            float dot = 0.0f;
                            for (int d = wlane; d < hd; d += 64)
                                dot += q_row[d] * k_row[d];
                            const float score = waveReduceSum(dot) * attn_scale;
                            const float m_new = fmaxf(m_i, score);
                            const float alpha = (i == 0) ? 0.0f : expf(m_i - m_new);
                            const float p = expf(score - m_new);
                            l_i = l_i * alpha + p;
                            const float *v_row = inv.kv_v_cache + static_cast<size_t>(ik) * hd;
                            for (int d = wlane; d < hd; d += 64)
                                o_row[d] = o_row[d] * alpha + p * v_row[d];
                            m_i = m_new;
                        }
                        const float inv_l = 1.0f / l_i;
                        for (int d = wlane; d < hd; d += 64)
                            o_row[d] *= inv_l;
                    }
                    grid.sync();
                }
            }
            else
            {
                if (hd == 256 && qh <= 32 && s_gemm != nullptr)
                {
                    prefillSharedKVAttentionROCm(Q_ptr(), attn_out_ptr(), idx_topk_ptr(), inv.kv_k_cache, inv.kv_v_cache,
                                                 s_gemm, M, qh, hd, past, inv.idx_top_k, use_sparse, attn_scale);
                    grid.sync();
                }
                else
                {
                for (int task = global_wave; task < total_qh; task += total_waves)
                {
                    const int t = task / qh;
                    const int h = task - t * qh;
                    const int causal_len = past + t + 1;
                    const bool sparse_row = use_sparse && (causal_len > inv.idx_top_k);
                    const int n_attend = sparse_row ? inv.idx_top_k : causal_len;
                    const int32_t *sel = sparse_row ? (idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k) : nullptr;

                    const float *q_row = Q_ptr() + (static_cast<size_t>(t) * qh + h) * hd;
                    float *o_row = attn_out_ptr() + (static_cast<size_t>(t) * qh + h) * hd;

                    // Generic any-head_dim path (qh > 32 geometries); hd == 256 with qh <= 32 uses the BK=8 tile above.
                    {
                        float m_i = -INFINITY;
                        float l_i = 0.0f;
                        for (int d = wlane; d < hd; d += 64)
                            o_row[d] = 0.0f;
                        for (int i = 0; i < n_attend; ++i)
                        {
                            const int ik = sel ? sel[i] : i;
                            const float *k_row = inv.kv_k_cache + static_cast<size_t>(ik) * hd;
                            float dot = 0.0f;
                            for (int d = wlane; d < hd; d += 64)
                                dot += q_row[d] * k_row[d];
                            const float score = waveReduceSum(dot) * attn_scale;
                            const float m_new = fmaxf(m_i, score);
                            const float alpha = expf(m_i - m_new);
                            const float p = expf(score - m_new);
                            l_i = l_i * alpha + p;
                            const float *v_row = inv.kv_v_cache + static_cast<size_t>(ik) * hd;
                            for (int d = wlane; d < hd; d += 64)
                                o_row[d] = o_row[d] * alpha + p * v_row[d];
                            m_i = m_new;
                        }
                        const float inv_l = 1.0f / l_i;
                        for (int d = wlane; d < hd; d += 64)
                            o_row[d] *= inv_l;
                    }
                }
                grid.sync();
                }
            }

            cooperativeQuantizeRowsQ8(attn_out_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, q_dim);
            grid.sync();
            cooperativeMatmul<false, kPrefill, kFastOnly, kFastOnly && !kPrefill>(iq_tables, attn_out_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.wo, inv.mixer_out, M, H, 1.0f, s_gemm);
            if (inv.device_cached_tokens_mut && blockIdx.x == 0 && threadIdx.x == 0)
            {
                const int prev = *inv.device_cached_tokens_mut;
                const int next = prev + M;
                *inv.device_cached_tokens_mut = (inv.max_ctx > 0 && next > inv.max_ctx) ? inv.max_ctx : next;
                if (inv.device_ring_head_mut && inv.max_ctx > 0)
                    *inv.device_ring_head_mut = (*inv.device_ring_head_mut + M) % inv.max_ctx;
            }
        }

        __global__ __launch_bounds__(kMQAThreads, 3)
        void rocmNemoChonkMQADSADecodeFastKernel(MQADSAMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ BatchQ8ProjSlot s_projs[5];
            __shared__ int s_all_q8;
            ::llaminar2::NativeEmbeddingIQTables dummy_iq{};
            runNemoChonkMQADSABody<false, true>(inv, dummy_iq, s_reduce, nullptr, s_projs, &s_all_q8);
        }

        __global__ __launch_bounds__(kMQAThreads, 2)
        void rocmNemoChonkMQADSAPrefillFastKernel(MQADSAMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkPrefillGemmShared s_gemm;
            ::llaminar2::NativeEmbeddingIQTables dummy_iq{};
            runNemoChonkMQADSABody<true, true>(inv, dummy_iq, s_reduce, &s_gemm, nullptr, nullptr);
        }

        __global__ __launch_bounds__(kMQAThreads, 1)
        void rocmNemoChonkMQADSADecodeUniversalKernel(MQADSAMegakernelInvocation inv, ::llaminar2::NativeEmbeddingIQTables iq_tables)
        {
            __shared__ float s_reduce[16];
            __shared__ BatchQ8ProjSlot s_projs[5];
            __shared__ int s_all_q8;
            runNemoChonkMQADSABody<false, false>(inv, iq_tables, s_reduce, nullptr, s_projs, &s_all_q8);
        }

        __global__ __launch_bounds__(kMQAThreads, 1)
        void rocmNemoChonkMQADSAPrefillUniversalKernel(MQADSAMegakernelInvocation inv, ::llaminar2::NativeEmbeddingIQTables iq_tables)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkPrefillGemmShared s_gemm;
            runNemoChonkMQADSABody<true, false>(inv, iq_tables, s_reduce, &s_gemm, nullptr, nullptr);
        }

        bool isFastMQAInvocation(const MQADSAMegakernelInvocation &inv, bool use_prefill) noexcept
        {
            const auto checkMain = [&](const MatrixDesc &m) noexcept {
                return use_prefill ? isFastQ8MXFP4Matrix(m) : isStrictQ8Matrix(m);
            };
            return checkMain(inv.wq) && checkMain(inv.wk) &&
                   checkMain(inv.wv) && checkMain(inv.wo) &&
                   checkMain(inv.idx_q_b) && checkMain(inv.idx_k) &&
                   isFastQ8MXFP4Matrix(inv.idx_proj) &&
                   (inv.prev_epilogue.kind != PrevEpilogueKind::MoELatentUpWideResWrite &&
                    inv.prev_epilogue.kind != PrevEpilogueKind::MTPPlainResidualMoELatentUp
                        ? true
                        : checkMain(inv.prev_epilogue.latent_up));
        }
    } // namespace

    void launchNemoChonkMQADSA(const MQADSAMegakernelInvocation &inv, void *stream_ptr)
    {
        const hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
        if (!stream)
            throw std::invalid_argument("launchNemoChonkMQADSA requires an explicit non-null HIP stream");
        int device = 0;
        (void)hipGetDevice(&device);
        int cu_count = 0;
        cu_count = rocmHardwareMetadata().at(device).compute_units; // Immutable startup hardware authority
        const bool use_prefill = (inv.max_rows >= 16);
        const bool use_fast = isFastMQAInvocation(inv, use_prefill);
        const void *fn = use_fast
            ? (use_prefill ? reinterpret_cast<const void *>(rocmNemoChonkMQADSAPrefillFastKernel)
                           : reinterpret_cast<const void *>(rocmNemoChonkMQADSADecodeFastKernel))
            : (use_prefill ? reinterpret_cast<const void *>(rocmNemoChonkMQADSAPrefillUniversalKernel)
                           : reinterpret_cast<const void *>(rocmNemoChonkMQADSADecodeUniversalKernel));
        int max_blocks_per_cu = 0;
        (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, kMQAThreads, 0);
        const int max_coop = max(1, cu_count * max(1, max_blocks_per_cu));
        const int grid_blocks = max_coop;

        if (!inv.grid_barrier)
            throw std::invalid_argument("launchNemoChonkMQADSA requires non-null zero-initialized grid_barrier");
        if (use_fast)
        {
            if (use_prefill)
                hipLaunchKernelGGL(rocmNemoChonkMQADSAPrefillFastKernel, dim3(grid_blocks), dim3(kMQAThreads), 0, stream, inv);
            else
                hipLaunchKernelGGL(rocmNemoChonkMQADSADecodeFastKernel, dim3(grid_blocks), dim3(kMQAThreads), 0, stream, inv);
        }
        else
        {
            ::llaminar2::NativeEmbeddingIQTables iq_tables{};
            if (!rocmNativeEmbeddingIQTableView(device, &iq_tables))
                throw std::runtime_error("launchNemoChonkMQADSA: rocmNativeEmbeddingIQTableView failed");
            if (use_prefill)
                hipLaunchKernelGGL(rocmNemoChonkMQADSAPrefillUniversalKernel, dim3(grid_blocks), dim3(kMQAThreads), 0, stream, inv, iq_tables);
            else
                hipLaunchKernelGGL(rocmNemoChonkMQADSADecodeUniversalKernel, dim3(grid_blocks), dim3(kMQAThreads), 0, stream, inv, iq_tables);
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess)
            throw std::runtime_error(std::string("rocmNemoChonkMQADSAKernel launch failed: ") + hipGetErrorString(err));
    }

} // namespace llaminar2::rocm::nemochonk

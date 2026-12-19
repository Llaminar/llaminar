/**
 * @file CUDANemoChonkMQADSA.cu
 * @brief Persistent cooperative CUDA megakernel for NemoChonk NoPE Sparse MQA + DSA Lightning Indexer.
 */
#include "CUDANemoChonkMegakernels.h"
#include "CUDANemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::cuda::nemochonk
{
    namespace
    {
        constexpr int kMQAThreads = 256;

        template <bool kPrefill, bool kFastOnly>
        __device__ __forceinline__ void runNemoChonkMQADSABody(
            const MQADSAMegakernelInvocation &inv,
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
            const int qh = inv.local_q_heads;
            const int hd = inv.head_dim; // 256
            const int q_dim = qh * hd;
            const int past = inv.device_past_len ? *inv.device_past_len : inv.past_len;
            const int total_kv = past + M;

            // Derive scratch sub-pointers on demand to minimize register live-range pressure
            auto cur_ptr       = [&]() -> float * { return static_cast<float *>(inv.scratch); };
            auto Q_ptr         = [&]() -> float * { return cur_ptr() + static_cast<size_t>(M) * H; };
            auto K_ptr         = [&]() -> float * { return Q_ptr() + static_cast<size_t>(M) * q_dim; };
            auto V_ptr         = [&]() -> float * { return K_ptr() + static_cast<size_t>(M) * hd; };
            auto idx_k_raw_ptr = [&]() -> float * { return V_ptr() + static_cast<size_t>(M) * hd; };
            auto idx_q_ln_ptr  = [&]() -> float * { return idx_k_raw_ptr() + static_cast<size_t>(M) * inv.idx_dim; };
            auto idx_q_ptr     = [&]() -> float * { return idx_q_ln_ptr() + static_cast<size_t>(M) * H; };
            auto idx_w_ptr     = [&]() -> float * { return idx_q_ptr() + static_cast<size_t>(M) * inv.idx_heads * inv.idx_dim; };
            auto attn_out_ptr  = [&]() -> float * { return alignUp16Ptr<float>(idx_w_ptr() + static_cast<size_t>(M) * inv.idx_heads); };
            auto idx_scores_ptr = [&]() -> float * { return attn_out_ptr() + static_cast<size_t>(M) * q_dim; };
            auto idx_topk_ptr  = [&]() -> int32_t * { return reinterpret_cast<int32_t *>(idx_scores_ptr() + static_cast<size_t>(M) * max(1, total_kv)); };
            auto q8_codes_ptr  = [&]() -> int8_t * { return alignUp16Ptr<int8_t>(idx_topk_ptr() + static_cast<size_t>(M) * inv.idx_top_k); };
            auto q8_scales_ptr = [&]() -> float * { return alignUp16Ptr<float>(q8_codes_ptr() + static_cast<size_t>(M) * max(H, q_dim)); };
            auto q8_sums_ptr   = [&]() -> int32_t * { return alignUp16Ptr<int32_t>(q8_scales_ptr() + static_cast<size_t>(M) * (max(H, q_dim) >> 5)); };

            // 1-2. Fused PrevEpilogue + 12-CTA/row norm + Q8 quantization + fused shortcut norm!
            if constexpr (!kPrefill)
            {
                float *norm_ss = (inv.scratch_bytes >= 2048u)
                                     ? reinterpret_cast<float *>(static_cast<uint8_t *>(inv.scratch) + (inv.scratch_bytes - 2048u))
                                     : nullptr;
                const float *sc_rw = inv.has_moe_shortcut ? inv.hc_moe_read : nullptr;
                const float *sc_nw = inv.has_moe_shortcut ? inv.ffn_pre_exp_norm_w : nullptr;
                float *sc_out = inv.has_moe_shortcut ? inv.shortcut_out : nullptr;
                if (!inv.is_mtp_plain_residual &&
                    (inv.prev_epilogue.kind == PrevEpilogueKind::PlainWideResWrite ||
                     inv.prev_epilogue.kind == PrevEpilogueKind::None))
                {
                    cooperativeFusedWideResWriteReadNormQuantQ8CUDA(
                        inv.streams,
                        inv.prev_epilogue.kind == PrevEpilogueKind::PlainWideResWrite ? inv.prev_epilogue.hc_mix : nullptr,
                        inv.prev_epilogue.hc_write,
                        inv.prev_epilogue.prev_ar_buf,
                        inv.hc_attn_read, inv.attn_norm_w,
                        cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), kFastOnly ? nullptr : q8_sums_ptr(),
                        M, H, inv.rms_eps, s_reduce, &grid, norm_ss, sc_rw, sc_nw, sc_out);
                    grid.sync();
                }
                else
                {
                    const bool defer_wr = (!inv.is_mtp_plain_residual &&
                                           inv.prev_epilogue.kind == PrevEpilogueKind::MoELatentUpWideResWrite);
                    cooperativePrevEpilogue<kPrefill, kFastOnly, (!kPrefill && kFastOnly)>(
                        grid, inv.prev_epilogue, inv.streams, M, H, 768, cur_ptr(), s_reduce, s_gemm, norm_ss, defer_wr);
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
                        grid.sync();
                    }
                }
            }
            else
            {
                cooperativePrevEpilogue<kPrefill, kFastOnly, false>(
                    grid, inv.prev_epilogue, inv.streams, M, H, 768, cur_ptr(), s_reduce, s_gemm);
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
            const float idx_w_scale = rsqrtf(static_cast<float>(inv.idx_heads * inv.idx_dim));
            const int n_projs = use_sparse ? 5 : 4;

            if constexpr (!kPrefill)
            {
                // Batch ONLY the 4 big Q8_0 projections (wq, wk, wv, idx_k); run tiny idx_proj (N=4, Q8_0 or F32) separately!
                if (threadIdx.x == 0)
                {
                    int running = 0;
                    bool all_q8 = true;
                    fillBatchQ8SlotCUDA(s_projs[0], inv.wq,    Q_ptr(),         q_dim,       1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[1], inv.wk,    K_ptr(),         hd,          1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[2], inv.wv,    V_ptr(),         hd,          1.0f, running, all_q8);
                    fillBatchQ8SlotCUDA(s_projs[3], inv.idx_k, idx_k_raw_ptr(), inv.idx_dim, 1.0f, running, all_q8);
                    *s_all_q8 = all_q8 ? 1 : 0;
                }
                __syncthreads();

                if constexpr (kFastOnly)
                {
                    cooperativeMatmulBatchQ8DecodeCUDA(q8_codes_ptr(), q8_scales_ptr(), s_projs, 4, M);
                }
                else if (*s_all_q8)
                {
                    cooperativeMatmulBatchQ8DecodeCUDA(q8_codes_ptr(), q8_scales_ptr(), s_projs, 4, M);
                }
                else
                {
#pragma unroll 1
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
                        cooperativeMatmul<false, false, kFastOnly>(
                            cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), mw, dst, M, stride, 1.0f);
                    }
                }
                if (use_sparse)
                {
                    cooperativeMatmul<false, false, kFastOnly, false, false, false>(
                        cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.idx_proj, idx_w_ptr(), M, inv.idx_heads, idx_w_scale);
                }
            }
            else
            {
#pragma unroll 1
                for (int p = 0; p < n_projs; ++p)
                {
                    if (inv.kv_cache_only && (p == 0 || p >= 4))
                        continue;
                    MatrixDesc mw{};
                    float *dst = nullptr;
                    int stride = 0;
                    float al = 1.0f;
                    switch (p)
                    {
                    case 0: mw = inv.wq; dst = Q_ptr(); stride = q_dim; break;
                    case 1: mw = inv.wk; dst = K_ptr(); stride = hd; break;
                    case 2: mw = inv.wv; dst = V_ptr(); stride = hd; break;
                    case 3: mw = inv.idx_k; dst = idx_k_raw_ptr(); stride = inv.idx_dim; break;
                    default: mw = inv.idx_proj; dst = idx_w_ptr(); stride = inv.idx_heads; al = idx_w_scale; break;
                    }
                    cooperativeMatmul<false, kPrefill, kFastOnly>(
                        cur_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), mw, dst, M, stride, al, s_gemm);
                }
            }
            grid.sync();

            // 3. Append K, V to KV cache + LayerNorm(idx_k) to idx_k_cache
            const int gtid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
            const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
            for (int idx = gtid; idx < M * hd; idx += gstride)
            {
                const int t = idx / hd;
                const int d = idx - t * hd;
                const size_t dst = static_cast<size_t>(past + t) * hd + d;
                inv.kv_k_cache[dst] = K_ptr()[idx];
                inv.kv_v_cache[dst] = V_ptr()[idx];
            }
            for (int t = static_cast<int>(blockIdx.x); t < M; t += static_cast<int>(gridDim.x))
            {
                const float *src = idx_k_raw_ptr() + static_cast<size_t>(t) * inv.idx_dim;
                float *dst = inv.idx_k_cache + static_cast<size_t>(past + t) * inv.idx_dim;
                float sum = 0.0f;
                for (int d = static_cast<int>(threadIdx.x); d < inv.idx_dim; d += static_cast<int>(blockDim.x))
                    sum += src[d];
                const float mean = blockReduceSum(sum, s_reduce) / static_cast<float>(inv.idx_dim);
                float var = 0.0f;
                for (int d = static_cast<int>(threadIdx.x); d < inv.idx_dim; d += static_cast<int>(blockDim.x))
                {
                    const float diff = src[d] - mean;
                    var += diff * diff;
                }
                const float inv_std = rsqrtf(blockReduceSum(var, s_reduce) / static_cast<float>(inv.idx_dim) + inv.ln_eps);
                for (int d = static_cast<int>(threadIdx.x); d < inv.idx_dim; d += static_cast<int>(blockDim.x))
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

            // 4. DSA Lightning Indexer scoring & deterministic top-k selection when total_kv > 2048
            const int global_warp = gtid >> 5;
            const int total_warps = gstride >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;

            if (use_sparse)
            {
                cooperativeQuantizeRowsQ8(idx_q_ln_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, H);
                grid.sync();
                cooperativeMatmul<false, kPrefill, kFastOnly, false, false, (!kPrefill && kFastOnly)>(
                    idx_q_ln_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.idx_q_b, idx_q_ptr(), M, inv.idx_heads * inv.idx_dim, 1.0f, s_gemm);
                grid.sync();

                const int total_pairs = M * total_kv;
                for (int pair = global_warp; pair < total_pairs; pair += total_warps)
                {
                    const int t = pair / total_kv;
                    const int ik = pair - t * total_kv;
                    const int causal_len = past + t + 1;
                    if (ik >= causal_len)
                    {
                        if (lane == 0)
                            idx_scores_ptr()[pair] = -INFINITY;
                        continue;
                    }
                    const float *ik_vec = inv.idx_k_cache + static_cast<size_t>(ik) * inv.idx_dim;
                    const float *iq_t = idx_q_ptr() + static_cast<size_t>(t) * inv.idx_heads * inv.idx_dim;
                    const float *iw_t = idx_w_ptr() + static_cast<size_t>(t) * inv.idx_heads;
                    float total_sc = 0.0f;
                    for (int h = 0; h < inv.idx_heads; ++h)
                    {
                        const float *iq_h = iq_t + h * inv.idx_dim;
                        float dot = 0.0f;
                        for (int d = lane; d < inv.idx_dim; d += 32)
                            dot += iq_h[d] * ik_vec[d];
                        dot = warpReduceSum(dot);
                        total_sc += fmaxf(dot, 0.0f) * iw_t[h];
                    }
                    if (lane == 0)
                        idx_scores_ptr()[pair] = total_sc;
                }
                grid.sync();

                for (int t = static_cast<int>(blockIdx.x); t < M; t += static_cast<int>(gridDim.x))
                {
                    const int causal_len = past + t + 1;
                    if (causal_len <= inv.idx_top_k)
                        continue;
                    const float *sc = idx_scores_ptr() + static_cast<size_t>(t) * total_kv;
                    int32_t *out_k = idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k;
                    __shared__ float s_lo, s_hi;
                    float lmin = 1e30f, lmax = -1e30f;
                    for (int ik = static_cast<int>(threadIdx.x); ik < causal_len; ik += static_cast<int>(blockDim.x))
                    {
                        lmin = fminf(lmin, sc[ik]);
                        lmax = fmaxf(lmax, sc[ik]);
                    }
                    lmax = warpReduceMax(lmax);
                    lmin = -warpReduceMax(-lmin);
                    if (lane == 0)
                    {
                        s_reduce[threadIdx.x >> 5] = lmax;
                        s_reduce[8 + (threadIdx.x >> 5)] = lmin;
                    }
                    __syncthreads();
                    if (threadIdx.x == 0)
                    {
                        float gmax = -1e30f, gmin = 1e30f;
                        for (int w = 0; w < (static_cast<int>(blockDim.x) >> 5); ++w)
                        {
                            gmax = fmaxf(gmax, s_reduce[w]);
                            gmin = fminf(gmin, s_reduce[8 + w]);
                        }
                        s_lo = gmin;
                        s_hi = gmax;
                    }
                    __syncthreads();
                    float lo = s_lo, hi = s_hi;
                    for (int iter = 0; iter < 32; ++iter)
                    {
                        const float mid = 0.5f * (lo + hi);
                        int c_gt = 0;
                        for (int ik = static_cast<int>(threadIdx.x); ik < causal_len; ik += static_cast<int>(blockDim.x))
                            c_gt += (sc[ik] > mid) ? 1 : 0;
                        const int total_gt = static_cast<int>(blockReduceSum(static_cast<float>(c_gt), s_reduce));
                        if (total_gt >= inv.idx_top_k)
                            lo = mid;
                        else
                            hi = mid;
                    }
                    const float thresh = hi;
                    if (threadIdx.x == 0)
                    {
                        int written = 0;
                        for (int ik = 0; ik < causal_len && written < inv.idx_top_k; ++ik)
                            if (sc[ik] > thresh)
                                out_k[written++] = ik;
                        for (int ik = 0; ik < causal_len && written < inv.idx_top_k; ++ik)
                            if (sc[ik] == thresh)
                                out_k[written++] = ik;
                    }
                    __syncthreads();
                }
                grid.sync();
            }

            // 5. Barrier-free Warp32 NoPE MQA Attention
            const float attn_scale = rsqrtf(static_cast<float>(hd));
            const int total_qh = M * qh;

            if constexpr (!kPrefill)
            {
                // Shared-KV 8-head 16-split Flash-Decoding (8 warps = 8 Q heads per CTA sharing K/V in 2 KB SMEM = 8x less KV reads!)
                __shared__ alignas(16) float s_k_dec[256];
                __shared__ alignas(16) float s_v_dec[256];
                constexpr int kSplits = 16;
                constexpr float kLog2E = 1.4426950408889634f;
                const float attn_scale_log2 = attn_scale * kLog2E;
                float *split_buf = reinterpret_cast<float *>(
                    q8_sums_ptr() + static_cast<size_t>(M) * (max(H, q_dim) >> 5) * 4u);
                const int stride_s = hd + 2;
                const int tid_a = static_cast<int>(threadIdx.x);
                const int warp_in_cta = tid_a >> 5; // 0..7

                if (hd == 256)
                {
                    const int head_groups = (qh + 7) >> 3;
                    const int total_cta_tasks = M * head_groups * kSplits;
                    for (int ct = static_cast<int>(blockIdx.x); ct < total_cta_tasks; ct += static_cast<int>(gridDim.x))
                    {
                        const int sp = ct % kSplits;
                        const int thg = ct / kSplits;
                        const int t = thg / head_groups;
                        const int hg = thg - t * head_groups;
                        const int h = (hg << 3) + warp_in_cta;
                        const bool valid_h = (h < qh);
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

                        float4 qs0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 qs1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (valid_h)
                        {
                            const float *q_row = Q_ptr() + (static_cast<size_t>(t) * qh + h) * hd;
                            const float4 qv0 = __ldg(reinterpret_cast<const float4 *>(q_row) + lane);
                            const float4 qv1 = __ldg(reinterpret_cast<const float4 *>(q_row) + lane + 32);
                            qs0 = make_float4(qv0.x * attn_scale_log2, qv0.y * attn_scale_log2, qv0.z * attn_scale_log2, qv0.w * attn_scale_log2);
                            qs1 = make_float4(qv1.x * attn_scale_log2, qv1.y * attn_scale_log2, qv1.z * attn_scale_log2, qv1.w * attn_scale_log2);
                        }
                        float m_i = -INFINITY;
                        float l_i = 0.0f;
                        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                        for (int i = i_beg; i < i_end; ++i)
                        {
                            const int ik = sel ? sel[i] : i;
                            s_k_dec[tid_a] = __ldg(inv.kv_k_cache + static_cast<size_t>(ik) * hd + tid_a);
                            s_v_dec[tid_a] = __ldg(inv.kv_v_cache + static_cast<size_t>(ik) * hd + tid_a);
                            __syncthreads();
                            if (valid_h)
                            {
                                const float4 kv0 = reinterpret_cast<const float4 *>(s_k_dec)[lane];
                                const float4 kv1 = reinterpret_cast<const float4 *>(s_k_dec)[lane + 32];
                                const float dot =
                                    qs0.x * kv0.x + qs0.y * kv0.y + qs0.z * kv0.z + qs0.w * kv0.w +
                                    qs1.x * kv1.x + qs1.y * kv1.y + qs1.z * kv1.z + qs1.w * kv1.w;
                                const float score = warpReduceSum(dot);
                                const float m_new = fmaxf(m_i, score);
                                const float alpha = (i == i_beg) ? 0.0f : exp2f(m_i - m_new);
                                const float p = exp2f(score - m_new);
                                l_i = l_i * alpha + p;
                                const float4 vv0 = reinterpret_cast<const float4 *>(s_v_dec)[lane];
                                const float4 vv1 = reinterpret_cast<const float4 *>(s_v_dec)[lane + 32];
                                a0.x = a0.x * alpha + p * vv0.x;
                                a0.y = a0.y * alpha + p * vv0.y;
                                a0.z = a0.z * alpha + p * vv0.z;
                                a0.w = a0.w * alpha + p * vv0.w;
                                a1.x = a1.x * alpha + p * vv1.x;
                                a1.y = a1.y * alpha + p * vv1.y;
                                a1.z = a1.z * alpha + p * vv1.z;
                                a1.w = a1.w * alpha + p * vv1.w;
                                m_i = m_new;
                            }
                            __syncthreads();
                        }
                        if (valid_h)
                        {
                            if (n_splits == 1)
                            {
                                float4 *o_row4 = reinterpret_cast<float4 *>(attn_out_ptr() + (static_cast<size_t>(t) * qh + h) * hd);
                                const float inv_l = 1.0f / l_i;
                                o_row4[lane] = make_float4(a0.x * inv_l, a0.y * inv_l, a0.z * inv_l, a0.w * inv_l);
                                o_row4[lane + 32] = make_float4(a1.x * inv_l, a1.y * inv_l, a1.z * inv_l, a1.w * inv_l);
                            }
                            else
                            {
                                const int task = t * qh + h;
                                float *dst = split_buf + (static_cast<size_t>(task) * kSplits + sp) * stride_s;
                                const int d0 = lane << 2;
                                const int d1 = (lane + 32) << 2;
                                dst[d0 + 0] = a0.x; dst[d0 + 1] = a0.y; dst[d0 + 2] = a0.z; dst[d0 + 3] = a0.w;
                                dst[d1 + 0] = a1.x; dst[d1 + 1] = a1.y; dst[d1 + 2] = a1.z; dst[d1 + 3] = a1.w;
                                if (lane == 0)
                                {
                                    dst[hd + 0] = m_i;
                                    dst[hd + 1] = l_i;
                                }
                            }
                        }
                    }
                    grid.sync();

                    const int d0 = lane << 2;
                    const int d1 = (lane + 32) << 2;
                    for (int task = global_warp; task < total_qh; task += total_warps)
                    {
                        const int t = task / qh;
                        const int h = task - t * qh;
                        const int causal_len = past + t + 1;
                        const bool sparse_row = use_sparse && (causal_len > inv.idx_top_k);
                        const int n_attend = sparse_row ? inv.idx_top_k : causal_len;
                        if (n_attend < 64)
                            continue;
                        float m_tot = -INFINITY;
                        for (int sp = 0; sp < kSplits; ++sp)
                        {
                            const float *src = split_buf + (static_cast<size_t>(task) * kSplits + sp) * stride_s;
                            if (src[hd + 1] > 0.0f)
                                m_tot = fmaxf(m_tot, src[hd + 0]);
                        }
                        float l_tot = 0.0f;
                        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        for (int sp = 0; sp < kSplits; ++sp)
                        {
                            const float *src = split_buf + (static_cast<size_t>(task) * kSplits + sp) * stride_s;
                            const float ls = src[hd + 1];
                            if (ls <= 0.0f)
                                continue;
                            const float w = exp2f(src[hd + 0] - m_tot);
                            l_tot += ls * w;
                            a0.x += src[d0 + 0] * w; a0.y += src[d0 + 1] * w; a0.z += src[d0 + 2] * w; a0.w += src[d0 + 3] * w;
                            a1.x += src[d1 + 0] * w; a1.y += src[d1 + 1] * w; a1.z += src[d1 + 2] * w; a1.w += src[d1 + 3] * w;
                        }
                        float4 *o_row4 = reinterpret_cast<float4 *>(attn_out_ptr() + (static_cast<size_t>(t) * qh + h) * hd);
                        const float inv_l = 1.0f / l_tot;
                        o_row4[lane] = make_float4(a0.x * inv_l, a0.y * inv_l, a0.z * inv_l, a0.w * inv_l);
                        o_row4[lane + 32] = make_float4(a1.x * inv_l, a1.y * inv_l, a1.z * inv_l, a1.w * inv_l);
                    }
                    grid.sync();
                }
                else if constexpr (!kFastOnly)
                {
                    for (int task = global_warp; task < total_qh; task += total_warps)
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
                        for (int d = lane; d < hd; d += 32)
                            o_row[d] = 0.0f;
                        for (int i = 0; i < n_attend; ++i)
                        {
                            const int ik = sel ? sel[i] : i;
                            const float *k_row = inv.kv_k_cache + static_cast<size_t>(ik) * hd;
                            float dot = 0.0f;
                            for (int d = lane; d < hd; d += 32)
                                dot += q_row[d] * k_row[d];
                            const float score = warpReduceSum(dot) * attn_scale;
                            const float m_new = fmaxf(m_i, score);
                            const float alpha = (i == 0) ? 0.0f : expf(m_i - m_new);
                            const float p = expf(score - m_new);
                            l_i = l_i * alpha + p;
                            const float *v_row = inv.kv_v_cache + static_cast<size_t>(ik) * hd;
                            for (int d = lane; d < hd; d += 32)
                                o_row[d] = o_row[d] * alpha + p * v_row[d];
                            m_i = m_new;
                        }
                        const float inv_l = 1.0f / l_i;
                        for (int d = lane; d < hd; d += 32)
                            o_row[d] *= inv_l;
                    }
                    grid.sync();
                }
            }
            else
            {
                for (int task = global_warp; task < total_qh; task += total_warps)
                {
                    const int t = task / qh;
                    const int h = task - t * qh;
                    const int causal_len = past + t + 1;
                    const bool sparse_row = use_sparse && (causal_len > inv.idx_top_k);
                    const int n_attend = sparse_row ? inv.idx_top_k : causal_len;
                    const int32_t *sel = sparse_row ? (idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k) : nullptr;
                    const float *q_row = Q_ptr() + (static_cast<size_t>(t) * qh + h) * hd;

                    if (hd == 256)
                    {
                        const float4 qv0 = __ldg(reinterpret_cast<const float4 *>(q_row) + lane);
                        const float4 qv1 = __ldg(reinterpret_cast<const float4 *>(q_row) + lane + 32);
                        const float4 qs0 = make_float4(qv0.x * attn_scale, qv0.y * attn_scale, qv0.z * attn_scale, qv0.w * attn_scale);
                        const float4 qs1 = make_float4(qv1.x * attn_scale, qv1.y * attn_scale, qv1.z * attn_scale, qv1.w * attn_scale);
                        float m_i = -INFINITY;
                        float l_i = 0.0f;
                        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                        for (int i = 0; i < n_attend; ++i)
                        {
                            const int ik = sel ? sel[i] : i;
                            const float4 *k_row4 = reinterpret_cast<const float4 *>(inv.kv_k_cache + static_cast<size_t>(ik) * hd);
                            const float4 kv0 = __ldg(k_row4 + lane);
                            const float4 kv1 = __ldg(k_row4 + lane + 32);
                            const float dot =
                                qs0.x * kv0.x + qs0.y * kv0.y + qs0.z * kv0.z + qs0.w * kv0.w +
                                qs1.x * kv1.x + qs1.y * kv1.y + qs1.z * kv1.z + qs1.w * kv1.w;
                            const float score = warpReduceSum(dot);
                            const float m_new = fmaxf(m_i, score);
                            const float alpha = (i == 0) ? 0.0f : expf(m_i - m_new);
                            const float p = expf(score - m_new);
                            l_i = l_i * alpha + p;
                            const float4 *v_row4 = reinterpret_cast<const float4 *>(inv.kv_v_cache + static_cast<size_t>(ik) * hd);
                            const float4 vv0 = __ldg(v_row4 + lane);
                            const float4 vv1 = __ldg(v_row4 + lane + 32);
                            a0.x = a0.x * alpha + p * vv0.x;
                            a0.y = a0.y * alpha + p * vv0.y;
                            a0.z = a0.z * alpha + p * vv0.z;
                            a0.w = a0.w * alpha + p * vv0.w;
                            a1.x = a1.x * alpha + p * vv1.x;
                            a1.y = a1.y * alpha + p * vv1.y;
                            a1.z = a1.z * alpha + p * vv1.z;
                            a1.w = a1.w * alpha + p * vv1.w;
                            m_i = m_new;
                        }
                        float4 *o_row4 = reinterpret_cast<float4 *>(attn_out_ptr() + (static_cast<size_t>(t) * qh + h) * hd);
                        const float inv_l = 1.0f / l_i;
                        o_row4[lane] = make_float4(a0.x * inv_l, a0.y * inv_l, a0.z * inv_l, a0.w * inv_l);
                        o_row4[lane + 32] = make_float4(a1.x * inv_l, a1.y * inv_l, a1.z * inv_l, a1.w * inv_l);
                    }
                    else if constexpr (!kFastOnly)
                    {
                        float *o_row = attn_out_ptr() + (static_cast<size_t>(t) * qh + h) * hd;
                        float m_i = -INFINITY;
                        float l_i = 0.0f;
                        for (int d = lane; d < hd; d += 32)
                            o_row[d] = 0.0f;
                        for (int i = 0; i < n_attend; ++i)
                        {
                            const int ik = sel ? sel[i] : i;
                            const float *k_row = inv.kv_k_cache + static_cast<size_t>(ik) * hd;
                            float dot = 0.0f;
                            for (int d = lane; d < hd; d += 32)
                                dot += q_row[d] * k_row[d];
                            const float score = warpReduceSum(dot) * attn_scale;
                            const float m_new = fmaxf(m_i, score);
                            const float alpha = (i == 0) ? 0.0f : expf(m_i - m_new);
                            const float p = expf(score - m_new);
                            l_i = l_i * alpha + p;
                            const float *v_row = inv.kv_v_cache + static_cast<size_t>(ik) * hd;
                            for (int d = lane; d < hd; d += 32)
                                o_row[d] = o_row[d] * alpha + p * v_row[d];
                            m_i = m_new;
                        }
                        const float inv_l = 1.0f / l_i;
                        for (int d = lane; d < hd; d += 32)
                            o_row[d] *= inv_l;
                    }
                }
                grid.sync();
            }

            // 6. Quantize attn_out[M, q_dim] + Wo_local -> mixer_out [M, H]
            cooperativeQuantizeRowsQ8(attn_out_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), M, q_dim);
            grid.sync();
            cooperativeMatmul<false, kPrefill, kFastOnly, false, false, (!kPrefill && kFastOnly)>(
                attn_out_ptr(), q8_codes_ptr(), q8_scales_ptr(), q8_sums_ptr(), inv.wo, inv.mixer_out, M, H, 1.0f, s_gemm);
            if (inv.device_cached_tokens_mut && blockIdx.x == 0 && threadIdx.x == 0)
            {
                const int prev = *inv.device_cached_tokens_mut;
                const int next = prev + M;
                *inv.device_cached_tokens_mut = (inv.max_ctx > 0 && next > inv.max_ctx) ? inv.max_ctx : next;
                if (inv.device_ring_head_mut && inv.max_ctx > 0)
                    *inv.device_ring_head_mut = (*inv.device_ring_head_mut + M) % inv.max_ctx;
            }
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ >= 1200)
        __global__ __launch_bounds__(kMQAThreads, 2)
#else
        __global__ __launch_bounds__(kMQAThreads, 3)
#endif
        void cudaNemoChonkMQADSADecodeFastKernel(const __grid_constant__ MQADSAMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ BatchQ8ProjSlotCUDA s_projs[5];
            __shared__ int s_all_q8;
            runNemoChonkMQADSABody<false, true>(inv, s_reduce, nullptr, s_projs, &s_all_q8);
        }

        __global__ __launch_bounds__(kMQAThreads, 1)
        void cudaNemoChonkMQADSAPrefillFastKernel(const __grid_constant__ MQADSAMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkCUDAPrefillShared s_gemm;
            runNemoChonkMQADSABody<true, true>(inv, s_reduce, &s_gemm, nullptr, nullptr);
        }

        __global__ __launch_bounds__(kMQAThreads, 1)
        void cudaNemoChonkMQADSADecodeUniversalKernel(const __grid_constant__ MQADSAMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ BatchQ8ProjSlotCUDA s_projs[5];
            __shared__ int s_all_q8;
            runNemoChonkMQADSABody<false, false>(inv, s_reduce, nullptr, s_projs, &s_all_q8);
        }

        __global__ __launch_bounds__(kMQAThreads, 1)
        void cudaNemoChonkMQADSAPrefillUniversalKernel(const __grid_constant__ MQADSAMegakernelInvocation inv)
        {
            __shared__ float s_reduce[16];
            __shared__ NemoChonkCUDAPrefillShared s_gemm;
            runNemoChonkMQADSABody<true, false>(inv, s_reduce, &s_gemm, nullptr, nullptr);
        }
    } // namespace

    void launchNemoChonkMQADSA(const MQADSAMegakernelInvocation &inv, void *stream_ptr)
    {
        const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
        if (!stream)
            throw std::invalid_argument("launchNemoChonkMQADSA requires an explicit non-null CUDA stream");

        const bool is_prefill = (inv.max_rows > 16);
        const bool all_fast = (inv.head_dim == 256) && (is_prefill
            ? (isFastQ8OnlyMatrix(inv.wq) && isFastQ8OnlyMatrix(inv.wk) &&
               isFastQ8OnlyMatrix(inv.wv) && isFastQ8OnlyMatrix(inv.wo) &&
               isFastQ8OnlyMatrix(inv.idx_k) && isFastQ8OnlyMatrix(inv.idx_proj) &&
               isFastQ8OnlyMatrix(inv.idx_q_b) &&
               ((inv.prev_epilogue.kind != PrevEpilogueKind::MoELatentUpWideResWrite &&
                 inv.prev_epilogue.kind != PrevEpilogueKind::MTPPlainResidualMoELatentUp) ||
                isFastQ8OnlyMatrix(inv.prev_epilogue.latent_up)))
            : (isStrictQ8Matrix(inv.wq) && isStrictQ8Matrix(inv.wk) &&
               isStrictQ8Matrix(inv.wv) && isStrictQ8Matrix(inv.wo) &&
               isStrictQ8Matrix(inv.idx_k) && isFastQ8OnlyMatrix(inv.idx_proj) &&
               isStrictQ8Matrix(inv.idx_q_b) &&
               ((inv.prev_epilogue.kind != PrevEpilogueKind::MoELatentUpWideResWrite &&
                 inv.prev_epilogue.kind != PrevEpilogueKind::MTPPlainResidualMoELatentUp) ||
                isStrictQ8Matrix(inv.prev_epilogue.latent_up))));

        const void *kernel_fn = nullptr;
        if (is_prefill)
            kernel_fn = all_fast ? reinterpret_cast<const void *>(cudaNemoChonkMQADSAPrefillFastKernel)
                                 : reinterpret_cast<const void *>(cudaNemoChonkMQADSAPrefillUniversalKernel);
        else
            kernel_fn = all_fast ? reinterpret_cast<const void *>(cudaNemoChonkMQADSADecodeFastKernel)
                                 : reinterpret_cast<const void *>(cudaNemoChonkMQADSADecodeUniversalKernel);

        int device = 0;
        cudaGetDevice(&device);
        int sm_count = 0;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
        int max_blocks_per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel_fn, kMQAThreads, 0);
        const int grid_blocks = max(1, sm_count * max(1, max_blocks_per_sm));

        MQADSAMegakernelInvocation arg = inv;
        void *args[] = {&arg};
        const cudaError_t err = cudaLaunchCooperativeKernel(
            kernel_fn, dim3(grid_blocks), dim3(kMQAThreads), args, 0, stream);
        if (err != cudaSuccess)
            throw std::runtime_error(std::string("cudaNemoChonkMQADSAKernel launch failed: ") + cudaGetErrorString(err));
    }

} // namespace llaminar2::cuda::nemochonk

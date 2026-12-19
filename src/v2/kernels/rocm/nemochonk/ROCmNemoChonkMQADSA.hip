/**
 * @file ROCmNemoChonkMQADSA.hip
 * @brief Persistent cooperative ROCm/HIP megakernel for NemoChonk NoPE Sparse MQA + DSA Lightning Indexer.
 */
#include "ROCmNemoChonkMegakernels.h"
#include "ROCmNemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::rocm::nemochonk
{
    namespace
    {
        constexpr int kMQAThreads = 256;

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
            auto attn_out_ptr = [&]() { return idx_w_ptr() + static_cast<size_t>(M) * inv.idx_heads; };
            auto idx_scores_ptr = [&]() { return attn_out_ptr() + static_cast<size_t>(M) * q_dim; };
            auto idx_topk_ptr = [&]() { return reinterpret_cast<int32_t *>(idx_scores_ptr() + static_cast<size_t>(M) * max(1, total_kv)); };
            auto q8_codes_ptr = [&]() { return reinterpret_cast<int8_t *>(idx_topk_ptr() + static_cast<size_t>(M) * inv.idx_top_k); };
            const int max_k = max(H, q_dim);
            const int max_nb = max_k >> 5;
            auto q8_scales_ptr = [&]() { return reinterpret_cast<float *>(q8_codes_ptr() + static_cast<size_t>(M) * max_k); };
            auto q8_sums_ptr = [&]() { return reinterpret_cast<int32_t *>(q8_scales_ptr() + static_cast<size_t>(M) * max_nb); };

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

                const int global_subwarp = gtid >> 5;
                const int total_subwarps = gstride >> 5;
                const int lane = threadIdx.x & 31;
                const int total_pairs = M * total_kv;
                for (int pair = global_subwarp; pair < total_pairs; pair += total_subwarps)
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
                        dot = warp32ReduceSum(dot);
                        total_sc += fmaxf(dot, 0.0f) * iw_t[h];
                    }
                    if (lane == 0)
                        idx_scores_ptr()[pair] = total_sc;
                }
                grid.sync();

                for (int t = blockIdx.x; t < M; t += gridDim.x)
                {
                    const int causal_len = past + t + 1;
                    if (causal_len <= inv.idx_top_k)
                        continue;
                    const float *sc = idx_scores_ptr() + static_cast<size_t>(t) * total_kv;
                    int32_t *out_k = idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k;
                    __shared__ float s_lo, s_hi;
                    float lmin = 1e30f, lmax = -1e30f;
                    for (int ik = threadIdx.x; ik < causal_len; ik += blockDim.x)
                    {
                        lmin = fminf(lmin, sc[ik]);
                        lmax = fmaxf(lmax, sc[ik]);
                    }
                    lmax = waveReduceMax(lmax);
                    lmin = -waveReduceMax(-lmin);
                    const int wf = warpSize;
                    if ((threadIdx.x & (wf - 1)) == 0)
                    {
                        s_reduce[threadIdx.x / wf] = lmax;
                        s_reduce[8 + (threadIdx.x / wf)] = lmin;
                    }
                    __syncthreads();
                    if (threadIdx.x == 0)
                    {
                        float gmax = -1e30f, gmin = 1e30f;
                        for (int w = 0; w < (blockDim.x / wf); ++w)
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
                        for (int ik = threadIdx.x; ik < causal_len; ik += blockDim.x)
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
                // Place split-KV partials right after q8_sums in scratch (sized in mqaDsaScratchBytes for M <= 16)
                float *split_buf = reinterpret_cast<float *>(
                    q8_sums_ptr() + static_cast<size_t>(M) * (max(H, q_dim) >> 5) * 4u);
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

                    if (hd == 256)
                    {
                        const float q0 = q_row[wlane] * attn_scale;
                        const float q1 = q_row[wlane + 64] * attn_scale;
                        const float q2 = q_row[wlane + 128] * attn_scale;
                        const float q3 = q_row[wlane + 192] * attn_scale;

                        float m_i = -INFINITY;
                        float l_i = 0.0f;
                        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

                        for (int i = 0; i < n_attend; ++i)
                        {
                            const int ik = sel ? sel[i] : i;
                            const float *k_row = inv.kv_k_cache + static_cast<size_t>(ik) * hd;
                            const float dot = q0 * k_row[wlane] + q1 * k_row[wlane + 64] +
                                              q2 * k_row[wlane + 128] + q3 * k_row[wlane + 192];
                            const float score = waveReduceSum(dot);
                            const float m_new = fmaxf(m_i, score);
                            const float alpha = expf(m_i - m_new);
                            const float p = expf(score - m_new);
                            l_i = l_i * alpha + p;
                            const float *v_row = inv.kv_v_cache + static_cast<size_t>(ik) * hd;
                            a0 = a0 * alpha + p * v_row[wlane];
                            a1 = a1 * alpha + p * v_row[wlane + 64];
                            a2 = a2 * alpha + p * v_row[wlane + 128];
                            a3 = a3 * alpha + p * v_row[wlane + 192];
                            m_i = m_new;
                        }
                        const float inv_l = 1.0f / l_i;
                        o_row[wlane] = a0 * inv_l;
                        o_row[wlane + 64] = a1 * inv_l;
                        o_row[wlane + 128] = a2 * inv_l;
                        o_row[wlane + 192] = a3 * inv_l;
                    }
                    else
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
        (void)hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device);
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

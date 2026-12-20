/**
 * @file CUDANemoChonkMQADSA.cu
 * @brief Persistent cooperative CUDA megakernel for NemoChonk NoPE Sparse MQA + DSA Lightning Indexer.
 */
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "CUDANemoChonkMegakernels.h"
#include "CUDANemoChonkCommon.cuh"
#include <stdexcept>

namespace llaminar2::cuda::nemochonk
{
    namespace
    {
        constexpr int kMQAThreads = 256;
        constexpr int kDSARowTile = 64;

        __device__ __forceinline__ uint32_t floatToOrderedUint(float f)
        {
            if (isnan(f))
                return 0u;
            const uint32_t u = __float_as_uint(f);
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        }

        /** @brief 256-thread block exclusive prefix sum of binary flags in s_scan[16]; returns total block count. */
        __device__ __forceinline__ int blockBinaryPrefixSum256CUDA(int flag, int *s_scan, int &rank_out)
        {
            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;
            const uint32_t mask = __ballot_sync(0xffffffffu, flag != 0);
            const int w_rank = __popc(mask & ((1u << lane) - 1u));
            const int w_cnt = __popc(mask);
            if (lane == 0)
                s_scan[warp] = w_cnt;
            __syncthreads();
            if (tid == 0)
            {
                int acc = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                {
                    const int c = s_scan[w];
                    s_scan[w] = acc;
                    acc += c;
                }
                s_scan[8] = acc;
            }
            __syncthreads();
            rank_out = s_scan[warp] + w_rank;
            const int total = s_scan[8];
            __syncthreads();
            return total;
        }

        struct DSATileSmemCUDA
        {
            float ik[128][32]; // 16,384 B: transposed [d][k], loaded ONCE per 32-key tile across all idx_heads
            float iq[32][64];  //  8,192 B: transposed [d][q], 32-dim slice of all 64 queries
        };
        static_assert(sizeof(DSATileSmemCUDA) == 24576u);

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
            auto idx_topk_ptr  = [&]() -> int32_t * { return alignUp16Ptr<int32_t>(attn_out_ptr() + static_cast<size_t>(M) * q_dim); };
            auto q8_codes_ptr  = [&]() -> int8_t * { return alignUp16Ptr<int8_t>(idx_topk_ptr() + static_cast<size_t>(M) * inv.idx_top_k); };
            auto q8_scales_ptr = [&]() -> float * { return alignUp16Ptr<float>(q8_codes_ptr() + static_cast<size_t>(M) * max(H, q_dim)); };
            auto q8_sums_ptr   = [&]() -> int32_t * { return alignUp16Ptr<int32_t>(q8_scales_ptr() + static_cast<size_t>(M) * (max(H, q_dim) >> 5)); };
            auto split_buf_ptr = [&]() -> float * { return alignUp16Ptr<float>(q8_sums_ptr() + static_cast<size_t>(M) * (max(H, q_dim) >> 5) * 4u); };
            auto idx_scores_ptr = [&]() -> float * {
                const size_t split_floats = (M <= 16) ? (static_cast<size_t>(M) * qh * 32u * (static_cast<size_t>(hd) + 2u)) : 0u;
                return alignUp16Ptr<float>(split_buf_ptr() + split_floats);
            };
            auto radix_hist_ptr = [&]() -> int32_t * {
                const size_t score_rows = static_cast<size_t>(min(M, kDSARowTile));
                return alignUp16Ptr<int32_t>(idx_scores_ptr() + score_rows * static_cast<size_t>(max(1, total_kv)));
            };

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

                __shared__ int32_t s_hist[256];
                __shared__ int32_t s_scan[16];
                const int tid_s = static_cast<int>(threadIdx.x);

                if constexpr (!kPrefill)
                {
                    if (inv.idx_dim == 128)
                    {
                        for (int ik = global_warp; ik < total_kv; ik += total_warps)
                        {
                            const float4 ik4 = __ldg(reinterpret_cast<const float4 *>(inv.idx_k_cache + static_cast<size_t>(ik) * 128u) + lane);
                            for (int t = 0; t < M; ++t)
                            {
                                const int causal_len = past + t + 1;
                                if (ik >= causal_len)
                                {
                                    if (lane == 0)
                                        idx_scores_ptr()[static_cast<size_t>(t) * total_kv + ik] = -INFINITY;
                                    continue;
                                }
                                const float *iq_t = idx_q_ptr() + static_cast<size_t>(t) * inv.idx_heads * 128u;
                                const float *iw_t = idx_w_ptr() + static_cast<size_t>(t) * inv.idx_heads;
                                float total_sc = 0.0f;
                                for (int h = 0; h < inv.idx_heads; ++h)
                                {
                                    const float4 iq4 = __ldg(reinterpret_cast<const float4 *>(iq_t + static_cast<size_t>(h) * 128u) + lane);
                                    float dot = fmaf(iq4.w, ik4.w, fmaf(iq4.z, ik4.z, fmaf(iq4.y, ik4.y, iq4.x * ik4.x)));
                                    dot = warpReduceSum(dot);
                                    total_sc = fmaf(fmaxf(dot, 0.0f), __ldg(iw_t + h), total_sc);
                                }
                                if (lane == 0)
                                    idx_scores_ptr()[static_cast<size_t>(t) * total_kv + ik] = total_sc;
                            }
                        }
                    }
                    else
                    {
                        const int total_pairs = M * total_kv;
                        for (int pair = global_warp; pair < total_pairs; pair += total_warps)
                        {
                            const int t = pair / total_kv;
                            const int ik = pair - t * total_kv;
                            if (ik >= past + t + 1)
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
                                const float *iq_h = iq_t + static_cast<size_t>(h) * inv.idx_dim;
                                float dot = 0.0f;
                                for (int d = lane; d < inv.idx_dim; d += 32)
                                    dot += iq_h[d] * ik_vec[d];
                                dot = warpReduceSum(dot);
                                total_sc += fmaxf(dot, 0.0f) * iw_t[h];
                            }
                            if (lane == 0)
                                idx_scores_ptr()[pair] = total_sc;
                        }
                    }
                    grid.sync();

                    // Adaptive L2-resident radix top-k: 1 CTA in SMEM (0 grid.sync!) for L<=4096, <=32 CTAs (<=32 KB L2!) for L<=64K!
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
                                        const uint32_t key = floatToOrderedUint(__ldg(sc + ik));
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
                                    const int is_gt = (ik < causal_len && floatToOrderedUint(__ldg(sc + ik)) > thresh_key) ? 1 : 0;
                                    int rank = 0;
                                    const int n_gt = blockBinaryPrefixSum256CUDA(is_gt, s_scan, rank);
                                    if (is_gt && (written + rank) < inv.idx_top_k)
                                        out_k[written + rank] = ik;
                                    written += n_gt;
                                }
                                if (written < inv.idx_top_k)
                                {
                                    for (int base = 0; base < causal_len && written < inv.idx_top_k; base += 256)
                                    {
                                        const int ik = base + tid_s;
                                        const int is_eq = (ik < causal_len && floatToOrderedUint(__ldg(sc + ik)) == thresh_key) ? 1 : 0;
                                        int rank = 0;
                                        const int n_eq = blockBinaryPrefixSum256CUDA(is_eq, s_scan, rank);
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
                                    const uint32_t key = floatToOrderedUint(__ldg(sc + ik));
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
                                const uint32_t key = floatToOrderedUint(__ldg(sc + ik));
                                l_gt += (key > thresh_key) ? 1 : 0;
                                l_eq += (key == thresh_key) ? 1 : 0;
                            }
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1)
                            {
                                l_gt += __shfl_xor_sync(0xffffffffu, l_gt, off);
                                l_eq += __shfl_xor_sync(0xffffffffu, l_eq, off);
                            }
                            if (lane == 0)
                            {
                                s_scan[tid_s >> 5] = l_gt;
                                s_scan[8 + (tid_s >> 5)] = l_eq;
                            }
                            __syncthreads();
                            if (tid_s == 0)
                            {
                                int g_sum = 0, e_sum = 0;
#pragma unroll
                                for (int w = 0; w < 8; ++w)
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
                                    const uint32_t key = floatToOrderedUint(__ldg(sc + ik));
                                    is_gt = (key > thresh_key) ? 1 : 0;
                                    is_eq = (key == thresh_key) ? 1 : 0;
                                }
                                int gt_rank = 0, eq_rank = 0;
                                const int n_gt = blockBinaryPrefixSum256CUDA(is_gt, s_scan, gt_rank);
                                const int n_eq = blockBinaryPrefixSum256CUDA(is_eq, s_scan, eq_rank);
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
                    for (int t0 = 0; t0 < M; t0 += kDSARowTile)
                    {
                        const int tb = min(kDSARowTile, M - t0);
                        const int max_causal = past + t0 + tb;
                        if (max_causal <= inv.idx_top_k)
                            continue;

                        if (inv.idx_dim == 128 && inv.idx_heads <= 8 && s_gemm != nullptr)
                        {
                            // 64x32 transposed register-tiled DSA scorer (4x2 micro-tile per thread):
                            // loads ik[32][128] ONCE per kt tile across all idx_heads and uses 128-bit/64-bit SMEM loads.
                            auto *dsa_smem = reinterpret_cast<DSATileSmemCUDA *>(s_gemm);
                            const int n_ktiles = (max_causal + 31) >> 5;
                            const int qg = tid_s >> 4;
                            const int kg = tid_s & 15;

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
                                        ? __ldg(reinterpret_cast<const float4 *>(inv.idx_k_cache + static_cast<size_t>(ik0 + kr) * 128u) + d4)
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
                                                ? __ldg(reinterpret_cast<const float4 *>(
                                                            idx_q_ptr() + (static_cast<size_t>(t0 + qr) * inv.idx_heads + h) * 128u + d0) + d4)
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
                                    const float w0 = (q0 + 0 < tb) ? __ldg(idx_w_ptr() + static_cast<size_t>(t0 + q0 + 0) * inv.idx_heads + h) : 0.0f;
                                    const float w1 = (q0 + 1 < tb) ? __ldg(idx_w_ptr() + static_cast<size_t>(t0 + q0 + 1) * inv.idx_heads + h) : 0.0f;
                                    const float w2 = (q0 + 2 < tb) ? __ldg(idx_w_ptr() + static_cast<size_t>(t0 + q0 + 2) * inv.idx_heads + h) : 0.0f;
                                    const float w3 = (q0 + 3 < tb) ? __ldg(idx_w_ptr() + static_cast<size_t>(t0 + q0 + 3) * inv.idx_heads + h) : 0.0f;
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
                            const int total_pairs = tb * total_kv;
                            for (int pair = global_warp; pair < total_pairs; pair += total_warps)
                            {
                                const int lt = pair / total_kv;
                                const int ik = pair - lt * total_kv;
                                const int t = t0 + lt;
                                if (ik >= past + t + 1)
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
                                    const float *iq_h = iq_t + static_cast<size_t>(h) * inv.idx_dim;
                                    float dot = 0.0f;
                                    for (int d = lane; d < inv.idx_dim; d += 32)
                                        dot += iq_h[d] * ik_vec[d];
                                    dot = warpReduceSum(dot);
                                    total_sc += fmaxf(dot, 0.0f) * iw_t[h];
                                }
                                if (lane == 0)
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
                            const float *sc = idx_scores_ptr() + static_cast<size_t>(lt) * total_kv;
                            int32_t *out_k = idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k;
                            if (tid_s == 0)
                            {
                                s_prefix = 0u;
                                s_krem = inv.idx_top_k;
                            }
                            __syncthreads();

                            for (int pass = 0; pass < 4; ++pass)
                            {
                                const uint32_t prefix = s_prefix;
                                const int shift = 24 - pass * 8;
                                const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
                                s_hist[tid_s] = 0;
                                __syncthreads();
                                for (int ik = tid_s; ik < causal_len; ik += 256)
                                {
                                    const uint32_t key = floatToOrderedUint(__ldg(sc + ik));
                                    if ((key & mask) == prefix)
                                        atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1);
                                }
                                __syncthreads();
                                if (tid_s == 0)
                                {
                                    int k_rem = s_krem;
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
                                    s_prefix = prefix | (chosen << shift);
                                    s_krem = k_rem;
                                }
                                __syncthreads();
                            }

                            const uint32_t thresh_key = s_prefix;
                            int written = 0;
                            for (int base = 0; base < causal_len; base += 256)
                            {
                                const int ik = base + tid_s;
                                const int is_gt = (ik < causal_len && floatToOrderedUint(__ldg(sc + ik)) > thresh_key) ? 1 : 0;
                                int rank = 0;
                                const int n_gt = blockBinaryPrefixSum256CUDA(is_gt, s_scan, rank);
                                if (is_gt)
                                    out_k[written + rank] = ik;
                                written += n_gt;
                            }
                            if (written < inv.idx_top_k)
                            {
                                for (int base = 0; base < causal_len && written < inv.idx_top_k; base += 256)
                                {
                                    const int ik = base + tid_s;
                                    const int is_eq = (ik < causal_len && floatToOrderedUint(__ldg(sc + ik)) == thresh_key) ? 1 : 0;
                                    int rank = 0;
                                    const int n_eq = blockBinaryPrefixSum256CUDA(is_eq, s_scan, rank);
                                    if (is_eq && (written + rank) < inv.idx_top_k)
                                        out_k[written + rank] = ik;
                                    written += n_eq;
                                }
                            }
                            __syncthreads();
                        }
                        grid.sync();
                    }
                }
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
                float *split_buf = split_buf_ptr();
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
                if (hd == 256 && qh <= 32 && s_gemm != nullptr)
                {
                    // BK=8 Shared-KV Prefill MQA: 8 warps x 2 Q-heads = 16 Q-heads share ONE 8-key SMEM tile
                    // (16x less GDDR6X KV traffic, 8x fewer __syncthreads(), 8x fewer softmax rescales, 16 KB overlaid in s_gemm!)
                    constexpr float kLog2E = 1.44269504088896340736f;
                    constexpr int kBK = 8;
                    float4 *s_kv_k4 = reinterpret_cast<float4 *>(s_gemm);          // [8][64] float4 = 8 KB
                    float4 *s_kv_v4 = s_kv_k4 + kBK * 64;                          // [8][64] float4 = 8 KB (16 KB total <= 21 KB)
                    const int warp = static_cast<int>(threadIdx.x) >> 5;
                    const int tid_m = static_cast<int>(threadIdx.x);
                    const int h_groups = (qh + 15) >> 4;
                    const int total_cta_tasks = M * h_groups;
                    for (int task_cta = static_cast<int>(blockIdx.x); task_cta < total_cta_tasks; task_cta += static_cast<int>(gridDim.x))
                    {
                        const int t = task_cta / h_groups;
                        const int hg = task_cta - t * h_groups;
                        const int causal_len = past + t + 1;
                        const bool sparse_row = use_sparse && (causal_len > inv.idx_top_k);
                        const int n_attend = sparse_row ? inv.idx_top_k : causal_len;
                        const int32_t *sel = sparse_row ? (idx_topk_ptr() + static_cast<size_t>(t) * inv.idx_top_k) : nullptr;
                        const int h0 = hg * 16 + warp;
                        const int h1 = h0 + 8;
                        const bool v0 = (h0 < qh);
                        const bool v1 = (h1 < qh);

                        float4 q00 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), q01 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 q10 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), q11 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        if (v0)
                        {
                            const float4 *qr = reinterpret_cast<const float4 *>(Q_ptr() + (static_cast<size_t>(t) * qh + h0) * hd);
                            const float4 a = __ldg(qr + lane), b = __ldg(qr + lane + 32);
                            q00 = make_float4(a.x * attn_scale, a.y * attn_scale, a.z * attn_scale, a.w * attn_scale);
                            q01 = make_float4(b.x * attn_scale, b.y * attn_scale, b.z * attn_scale, b.w * attn_scale);
                        }
                        if (v1)
                        {
                            const float4 *qr = reinterpret_cast<const float4 *>(Q_ptr() + (static_cast<size_t>(t) * qh + h1) * hd);
                            const float4 a = __ldg(qr + lane), b = __ldg(qr + lane + 32);
                            q10 = make_float4(a.x * attn_scale, a.y * attn_scale, a.z * attn_scale, a.w * attn_scale);
                            q11 = make_float4(b.x * attn_scale, b.y * attn_scale, b.z * attn_scale, b.w * attn_scale);
                        }
                        float m0 = -INFINITY, l0 = 0.0f;
                        float m1 = -INFINITY, l1 = 0.0f;
                        float4 o00 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), o01 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        float4 o10 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), o11 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                        for (int i0 = 0; i0 < n_attend; i0 += kBK)
                        {
                            const int bk = min(kBK, n_attend - i0);
                            const int n_f4 = bk * 64;
                            for (int idx = tid_m; idx < n_f4; idx += 256)
                            {
                                const int kb = idx >> 6;
                                const int d4 = idx & 63;
                                const int ik = sel ? __ldg(sel + i0 + kb) : (i0 + kb);
                                s_kv_k4[idx] = __ldg(reinterpret_cast<const float4 *>(inv.kv_k_cache + static_cast<size_t>(ik) * hd) + d4);
                                s_kv_v4[idx] = __ldg(reinterpret_cast<const float4 *>(inv.kv_v_cache + static_cast<size_t>(ik) * hd) + d4);
                            }
                            __syncthreads();

                            if (v0)
                            {
                                float sc[kBK];
                                float m_tile = -INFINITY;
#pragma unroll
                                for (int kb = 0; kb < kBK; ++kb)
                                {
                                    if (kb < bk)
                                    {
                                        const float4 kv0 = s_kv_k4[kb * 64 + lane];
                                        const float4 kv1 = s_kv_k4[kb * 64 + lane + 32];
                                        const float dot =
                                            fmaf(q00.x, kv0.x, fmaf(q00.y, kv0.y, fmaf(q00.z, kv0.z, q00.w * kv0.w))) +
                                            fmaf(q01.x, kv1.x, fmaf(q01.y, kv1.y, fmaf(q01.z, kv1.z, q01.w * kv1.w)));
                                        const float s = warpReduceSum(dot);
                                        sc[kb] = s;
                                        m_tile = fmaxf(m_tile, s);
                                    }
                                }
                                const float m_new = fmaxf(m0, m_tile);
                                const float alpha = (i0 == 0) ? 0.0f : exp2f((m0 - m_new) * kLog2E);
                                l0 *= alpha;
                                o00.x *= alpha; o00.y *= alpha; o00.z *= alpha; o00.w *= alpha;
                                o01.x *= alpha; o01.y *= alpha; o01.z *= alpha; o01.w *= alpha;
#pragma unroll
                                for (int kb = 0; kb < kBK; ++kb)
                                {
                                    if (kb < bk)
                                    {
                                        const float p = exp2f((sc[kb] - m_new) * kLog2E);
                                        l0 += p;
                                        const float4 vv0 = s_kv_v4[kb * 64 + lane];
                                        const float4 vv1 = s_kv_v4[kb * 64 + lane + 32];
                                        o00.x = fmaf(p, vv0.x, o00.x); o00.y = fmaf(p, vv0.y, o00.y);
                                        o00.z = fmaf(p, vv0.z, o00.z); o00.w = fmaf(p, vv0.w, o00.w);
                                        o01.x = fmaf(p, vv1.x, o01.x); o01.y = fmaf(p, vv1.y, o01.y);
                                        o01.z = fmaf(p, vv1.z, o01.z); o01.w = fmaf(p, vv1.w, o01.w);
                                    }
                                }
                                m0 = m_new;
                            }
                            if (v1)
                            {
                                float sc[kBK];
                                float m_tile = -INFINITY;
#pragma unroll
                                for (int kb = 0; kb < kBK; ++kb)
                                {
                                    if (kb < bk)
                                    {
                                        const float4 kv0 = s_kv_k4[kb * 64 + lane];
                                        const float4 kv1 = s_kv_k4[kb * 64 + lane + 32];
                                        const float dot =
                                            fmaf(q10.x, kv0.x, fmaf(q10.y, kv0.y, fmaf(q10.z, kv0.z, q10.w * kv0.w))) +
                                            fmaf(q11.x, kv1.x, fmaf(q11.y, kv1.y, fmaf(q11.z, kv1.z, q11.w * kv1.w)));
                                        const float s = warpReduceSum(dot);
                                        sc[kb] = s;
                                        m_tile = fmaxf(m_tile, s);
                                    }
                                }
                                const float m_new = fmaxf(m1, m_tile);
                                const float alpha = (i0 == 0) ? 0.0f : exp2f((m1 - m_new) * kLog2E);
                                l1 *= alpha;
                                o10.x *= alpha; o10.y *= alpha; o10.z *= alpha; o10.w *= alpha;
                                o11.x *= alpha; o11.y *= alpha; o11.z *= alpha; o11.w *= alpha;
#pragma unroll
                                for (int kb = 0; kb < kBK; ++kb)
                                {
                                    if (kb < bk)
                                    {
                                        const float p = exp2f((sc[kb] - m_new) * kLog2E);
                                        l1 += p;
                                        const float4 vv0 = s_kv_v4[kb * 64 + lane];
                                        const float4 vv1 = s_kv_v4[kb * 64 + lane + 32];
                                        o10.x = fmaf(p, vv0.x, o10.x); o10.y = fmaf(p, vv0.y, o10.y);
                                        o10.z = fmaf(p, vv0.z, o10.z); o10.w = fmaf(p, vv0.w, o10.w);
                                        o11.x = fmaf(p, vv1.x, o11.x); o11.y = fmaf(p, vv1.y, o11.y);
                                        o11.z = fmaf(p, vv1.z, o11.z); o11.w = fmaf(p, vv1.w, o11.w);
                                    }
                                }
                                m1 = m_new;
                            }
                            __syncthreads();
                        }
                        if (v0)
                        {
                            float4 *o_row4 = reinterpret_cast<float4 *>(attn_out_ptr() + (static_cast<size_t>(t) * qh + h0) * hd);
                            const float inv_l = 1.0f / l0;
                            o_row4[lane] = make_float4(o00.x * inv_l, o00.y * inv_l, o00.z * inv_l, o00.w * inv_l);
                            o_row4[lane + 32] = make_float4(o01.x * inv_l, o01.y * inv_l, o01.z * inv_l, o01.w * inv_l);
                        }
                        if (v1)
                        {
                            float4 *o_row4 = reinterpret_cast<float4 *>(attn_out_ptr() + (static_cast<size_t>(t) * qh + h1) * hd);
                            const float inv_l = 1.0f / l1;
                            o_row4[lane] = make_float4(o10.x * inv_l, o10.y * inv_l, o10.z * inv_l, o10.w * inv_l);
                            o_row4[lane + 32] = make_float4(o11.x * inv_l, o11.y * inv_l, o11.z * inv_l, o11.w * inv_l);
                        }
                    }
                    grid.sync();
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

// sm_80: the Wave 5 adaptive L2-resident radix top-k needs > 128 regs under the A100 scheduler (12 B spill at 2 CTAs/SM),
// so A100 keeps 1 CTA/SM; sm_90/sm_12x fit 2 CTAs/SM and sm_86/sm_89 fit 3 CTAs/SM with 0B spills.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
        __global__ __launch_bounds__(kMQAThreads, 1)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ >= 1200)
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
        sm_count = cudaHardwareMetadata().at(device).sm_count; // Immutable startup hardware authority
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

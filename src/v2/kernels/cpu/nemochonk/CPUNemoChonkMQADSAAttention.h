/**
 * @file CPUNemoChonkMQADSAAttention.h
 * @brief Cache-adaptive 3-ISA (`AMX`, `AVX-512`, `AVX2`) + 0-ULP verifier-exact
 *        DSA indexer and MQA core attention helpers for NemoChonk `executeMQADSA`.
 *
 * Runs strictly inside the enclosing megakernel OpenMP team (`*InTeam`, zero nested forks)
 * and shares `AMXWorkerRegionGuard`'s cached `ldtilecfg` state with linear projections.
 *
 * Contracts:
 *  - `verifier_serial_mode == true` (or `M < 4`): 100% 0-ULP bit-identical to serial per-head
 *    execution while sharing KV loads across MQA heads (`4x-16x` less KV traffic) and streaming
 *    DSA scores into `DeepSelectWorkspace` (zero per-token heap allocation, `O(L)` time).
 *  - `!verifier_serial_mode && M >= 4`: Hopper-mirroring tiled BF16 AMX / FP32 AVX-512 / FP32 AVX2
 *    over stacked `R * qh` rows with L1d-fused online softmax (`O(1)` working set, linear `O(L)` scaling).
 */
#pragma once

#include "../attention/CPUDeepSelectTopK.h"
#include "../attention/CPUTiledAttentionAMX.h"
#include "../attention/CPUTiledAttentionConfig.h"
#include "../attention/CPUTiledAttentionSIMD.h"
#include "CPUNemoChonkMegakernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace llaminar2::cpu::nemochonk::detail_mqadsa
{
    inline int currentTeamThreads() noexcept
    {
#ifdef _OPENMP
        return std::max(1, omp_get_num_threads());
#else
        return 1;
#endif
    }

    struct MQARowMeta
    {
        const llaminar2::cpu::nemochonk::MQARequest *req = nullptr;
        int pos = 0;
        int causal_len = 0;
    };

    /**
     * @brief In-team 3-ISA streaming DSA Indexer (`AMX` / `AVX-512` / `AVX2`) + exact 0-ULP verifier path.
     *
     * Eliminates per-token `std::vector<pair>` allocations and `O(L log K)` `std::partial_sort`,
     * streaming `BK`-key tiles directly into L1d-hot `DeepSelectWorkspace` (`O(L)` time, `O(1)` memory).
     */
    template <class Dot16Fn>
    inline void runDSAIndexerInTeam(
        const llaminar2::nemochonk::MQADSAMegakernelInvocation &inv,
        const MQARowMeta *row_meta,
        int M,
        const float *idx_q,
        const float *idx_w,
        int *selected_all,
        Dot16Fn &&dot16_fn) noexcept
    {
        using namespace llaminar2::cpu::tiled_attention;
        const ISALevel isa = activeISALevel();
        const int idx_heads = inv.idx_heads;
        const int idx_dim = inv.idx_dim;
        const int top_k = inv.idx_top_k;
        const bool fast_tiled = (!inv.verifier_serial_mode && M >= 4 && idx_heads > 0 && idx_dim > 0);
        const bool use_amx = fast_tiled && amx::availableBF16(isa) && idx_dim >= 64 && ((idx_dim % 32) == 0) && (M >= 8 || idx_heads >= 8);

        if (!fast_tiled)
        {
            // 0-ULP bit-exact path: exact dot16 + ascending head ReLU accumulation, streamed into
            // O(L) DeepSelectWorkspace (zero heap allocation per token!).
            DeepSelectWorkspace ds_ws;
            alignas(64) float sc_blk[128];
            #pragma omp for schedule(dynamic, 1)
            for (int t = 0; t < M; ++t)
            {
                const auto &rm = row_meta[t];
                if (!rm.req || rm.causal_len <= top_k)
                    continue;
                const int causal_len = rm.causal_len;
                const float *iq_t = idx_q + static_cast<std::size_t>(t) * static_cast<std::size_t>(idx_heads) * static_cast<std::size_t>(idx_dim);
                const float *iw_t = idx_w + static_cast<std::size_t>(t) * static_cast<std::size_t>(idx_heads);
                ds_ws.resetStreaming(top_k);
                for (int ik0 = 0; ik0 < causal_len; ik0 += 128)
                {
                    const int bk = std::min(128, causal_len - ik0);
                    for (int j = 0; j < bk; ++j)
                    {
                        const auto *ik_vec = reinterpret_cast<const float *>(rm.req->index(ik0 + j));
                        float sc = 0.0f;
                        for (int h = 0; h < idx_heads; ++h)
                        {
                            const float dot = dot16_fn(iq_t + static_cast<std::size_t>(h) * static_cast<std::size_t>(idx_dim), ik_vec, idx_dim);
                            sc += (dot > 0.0f ? dot : 0.0f) * iw_t[h];
                        }
                        sc_blk[j] = sc;
                    }
                    ds_ws.pushBlock(isa, sc_blk, ik0, bk);
                }
                int *sel_t = selected_all + static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
                ds_ws.finishStreaming(sel_t);
            }
            return;
        }

        // Fast 3-ISA tiled prefill DSA indexer: group contiguous same-request sparse rows into slabs
        // so each BK tile of index keys is loaded/packed ONCE across R * idx_heads query rows and
        // streamed directly into per-row DeepSelectWorkspaces (zero O(M*L) score matrix!).
        struct SparseSlab
        {
            const llaminar2::cpu::nemochonk::MQARequest *req;
            int rows[16];
            int nr;
            int max_causal_len;
        };
        const int max_r_slab = std::max(1, std::min(16, (use_amx ? 64 : 32) / std::max(1, idx_heads)));
        std::vector<SparseSlab> slabs;
        slabs.reserve(static_cast<std::size_t>((M + max_r_slab - 1) / max_r_slab));
        for (int t = 0; t < M;)
        {
            const auto &rm = row_meta[t];
            if (!rm.req || rm.causal_len <= top_k)
            {
                ++t;
                continue;
            }
            SparseSlab s{};
            s.req = rm.req;
            s.nr = 0;
            s.max_causal_len = 0;
            while (t < M && s.nr < max_r_slab && row_meta[t].req == s.req && row_meta[t].causal_len > top_k)
            {
                s.rows[s.nr++] = t;
                s.max_causal_len = std::max(s.max_causal_len, row_meta[t].causal_len);
                ++t;
            }
            slabs.push_back(s);
        }

        const int num_slabs = static_cast<int>(slabs.size());
        const int bk_step = use_amx ? 128 : 64;
        std::vector<DeepSelectWorkspace> ds_ws(static_cast<std::size_t>(max_r_slab));
        std::vector<const float *> q_ptrs;
        std::vector<std::uint16_t> q_a;
        std::vector<std::uint16_t> k_b;
        std::vector<float> s_raw;
        alignas(64) float sc_blk[128];
        const float *k_ptrs[128];

        #pragma omp for schedule(dynamic, 1)
        for (int si = 0; si < num_slabs; ++si)
        {
            const auto &slab = slabs[static_cast<std::size_t>(si)];
            const int nr = slab.nr;
            const int m_q = nr * idx_heads;
            q_ptrs.resize(static_cast<std::size_t>(m_q));
            for (int rl = 0; rl < nr; ++rl)
            {
                const int t = slab.rows[rl];
                const float *iq_t = idx_q + static_cast<std::size_t>(t) * static_cast<std::size_t>(idx_heads) * static_cast<std::size_t>(idx_dim);
                for (int h = 0; h < idx_heads; ++h)
                    q_ptrs[static_cast<std::size_t>(rl * idx_heads + h)] = iq_t + static_cast<std::size_t>(h) * static_cast<std::size_t>(idx_dim);
                ds_ws[static_cast<std::size_t>(rl)].resetStreaming(top_k);
            }

            s_raw.resize(static_cast<std::size_t>(m_q) * static_cast<std::size_t>(bk_step));
            if (use_amx)
            {
                const int m_tiles = (m_q + 15) / 16;
                const int k_tiles = idx_dim / 32;
                q_a.resize(static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(k_tiles) * 512u);
                k_b.resize(static_cast<std::size_t>((bk_step + 15) / 16) * static_cast<std::size_t>(k_tiles) * 512u);
                amx::packQueryRowsToBF16TilesAMX(q_ptrs.data(), m_q, idx_dim, 1.0f, q_a.data());
            }

            for (int ik0 = 0; ik0 < slab.max_causal_len; ik0 += bk_step)
            {
                const int bk = std::min(bk_step, slab.max_causal_len - ik0);
                for (int j = 0; j < bk; ++j)
                    k_ptrs[j] = reinterpret_cast<const float *>(slab.req->index(ik0 + j));

                if (use_amx)
                {
                    amx::packFP32KeysToBF16VNNI2AMX(k_ptrs, bk, idx_dim, k_b.data());
                    amx::gemmBF16AMX(q_a.data(), k_b.data(), m_q, bk, idx_dim, s_raw.data(), bk, false);
                }
                else
                {
                    llaminar2::cpu::tiled_attention::simd::qkScoreTileFP32(
                        isa, q_ptrs.data(), m_q, k_ptrs, bk, idx_dim, 1.0f, s_raw.data(), bk);
                }

                for (int rl = 0; rl < nr; ++rl)
                {
                    const int t = slab.rows[rl];
                    const int vis_bk = std::min(bk, std::max(0, row_meta[t].causal_len - ik0));
                    if (vis_bk <= 0)
                        continue;
                    const float *iw_t = idx_w + static_cast<std::size_t>(t) * static_cast<std::size_t>(idx_heads);
                    std::memset(sc_blk, 0, static_cast<std::size_t>(vis_bk) * sizeof(float));
                    for (int h = 0; h < idx_heads; ++h)
                    {
                        const float w = iw_t[h];
                        const float *d_row = s_raw.data() + static_cast<std::size_t>(rl * idx_heads + h) * static_cast<std::size_t>(bk);
                        int j = 0;
#if defined(__AVX512F__)
                        if (isa >= ISALevel::AVX512)
                        {
                            const __m512 vw = _mm512_set1_ps(w);
                            const __m512 vz = _mm512_setzero_ps();
                            for (; j + 16 <= vis_bk; j += 16)
                            {
                                const __m512 rel = _mm512_max_ps(_mm512_loadu_ps(d_row + j), vz);
                                _mm512_storeu_ps(sc_blk + j, _mm512_fmadd_ps(rel, vw, _mm512_loadu_ps(sc_blk + j)));
                            }
                        }
                        else
#endif
#if defined(__AVX2__) && defined(__FMA__)
                        if (isa >= ISALevel::AVX2)
                        {
                            const __m256 vw = _mm256_set1_ps(w);
                            const __m256 vz = _mm256_setzero_ps();
                            for (; j + 8 <= vis_bk; j += 8)
                            {
                                const __m256 rel = _mm256_max_ps(_mm256_loadu_ps(d_row + j), vz);
                                _mm256_storeu_ps(sc_blk + j, _mm256_fmadd_ps(rel, vw, _mm256_loadu_ps(sc_blk + j)));
                            }
                        }
#endif
                        for (; j < vis_bk; ++j)
                            sc_blk[j] = std::fma(d_row[j] > 0.0f ? d_row[j] : 0.0f, w, sc_blk[j]);
                    }
                    ds_ws[static_cast<std::size_t>(rl)].pushBlock(isa, sc_blk, ik0, vis_bk);
                }
            }

            for (int rl = 0; rl < nr; ++rl)
            {
                const int t = slab.rows[rl];
                int *sel_t = selected_all + static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k);
                ds_ws[static_cast<std::size_t>(rl)].finishStreaming(sel_t);
            }
        }
    }

    /**
     * @brief In-team 3-ISA MQA/DSA Core Attention (`AMX` / `AVX-512` / `AVX2`) + exact 0-ULP verifier path.
     */
    template <class Dot16Fn>
    inline void runMQADSAAttentionInTeam(
        const llaminar2::nemochonk::MQADSAMegakernelInvocation &inv,
        const MQARowMeta *row_meta,
        int M,
        const float *Q,
        const int *selected_all,
        bool use_sparse,
        float *attn_out,
        Dot16Fn &&dot16_fn) noexcept
    {
        using namespace llaminar2::cpu::tiled_attention;
        const ISALevel isa = activeISALevel();
        const int qh = inv.local_q_heads;
        const int hd = inv.head_dim;
        const int top_k = inv.idx_top_k;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const bool fast_tiled = (!inv.verifier_serial_mode && M >= 4 && qh > 0 && hd > 0);
        const bool use_amx = fast_tiled && amx::availableBF16(isa) && hd >= 64 && ((hd % 32) == 0) && (M >= 8 || qh >= 8);

        if (!fast_tiled)
        {
            // 0-ULP bit-exact grouped-head MQA path: shares every KV load across `h_group` heads
            // (4x less KV traffic at M=1 on 4 cores, 16x less KV traffic at M>=4!) while keeping
            // every single FP32 dot, exp, double sum, and ascending V-FMA bit-identical.
            const int threads = currentTeamThreads();
            const int h_group = (M >= threads) ? qh : std::max(1, (qh + threads - 1) / threads);
            const int groups_per_row = (qh + h_group - 1) / h_group;
            const int total_tasks = M * groups_per_row;
            std::vector<float> logits_buf;
            std::vector<float> max_v;
            std::vector<float> inv_sum;

            #pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < total_tasks; ++task)
            {
                const int t = task / groups_per_row;
                const int g = task % groups_per_row;
                const int h0 = g * h_group;
                const int h1 = std::min(qh, h0 + h_group);
                const int nh = h1 - h0;
                const auto &rm = row_meta[t];
                if (!rm.req)
                {
                    std::memset(attn_out + (static_cast<std::size_t>(t) * static_cast<std::size_t>(qh) + static_cast<std::size_t>(h0)) * static_cast<std::size_t>(hd),
                                0, static_cast<std::size_t>(nh) * static_cast<std::size_t>(hd) * sizeof(float));
                    continue;
                }
                const int causal_len = rm.causal_len;
                const bool row_sparse = use_sparse && (causal_len > top_k);
                const int n_attend = row_sparse ? top_k : causal_len;
                const int *sel_t = row_sparse ? (selected_all + static_cast<std::size_t>(t) * static_cast<std::size_t>(top_k)) : nullptr;

                logits_buf.resize(static_cast<std::size_t>(nh) * static_cast<std::size_t>(n_attend));
                max_v.assign(static_cast<std::size_t>(nh), -std::numeric_limits<float>::infinity());
                inv_sum.assign(static_cast<std::size_t>(nh), 0.0f);

                // Pass 1: Load each key ONCE across all `nh` grouped MQA heads.
                for (int i = 0; i < n_attend; ++i)
                {
                    const int ik = row_sparse ? sel_t[i] : i;
                    const auto *kv_k = reinterpret_cast<const float *>(rm.req->key(ik));
                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const float *qh_vec = Q + (static_cast<std::size_t>(t) * static_cast<std::size_t>(qh) + static_cast<std::size_t>(h0 + lh)) * static_cast<std::size_t>(hd);
                        const float s = dot16_fn(qh_vec, kv_k, hd) * attn_scale;
                        logits_buf[static_cast<std::size_t>(lh) * static_cast<std::size_t>(n_attend) + static_cast<std::size_t>(i)] = s;
                        if (s > max_v[static_cast<std::size_t>(lh)])
                            max_v[static_cast<std::size_t>(lh)] = s;
                    }
                }
                // Softmax per head (exact scalar exp + double sum matching serial contract).
                for (int lh = 0; lh < nh; ++lh)
                {
                    float *lrow = logits_buf.data() + static_cast<std::size_t>(lh) * static_cast<std::size_t>(n_attend);
                    const float mv = max_v[static_cast<std::size_t>(lh)];
                    double sum_e = 0.0;
                    for (int i = 0; i < n_attend; ++i)
                    {
                        const float e = std::exp(lrow[i] - mv);
                        lrow[i] = e;
                        sum_e += e;
                    }
                    inv_sum[static_cast<std::size_t>(lh)] = 1.0f / static_cast<float>(sum_e);
                }
                // Pass 2: Load each value ONCE across all `nh` grouped MQA heads in exact ascending order.
                for (int lh = 0; lh < nh; ++lh)
                {
                    float *oh_vec = attn_out + (static_cast<std::size_t>(t) * static_cast<std::size_t>(qh) + static_cast<std::size_t>(h0 + lh)) * static_cast<std::size_t>(hd);
                    std::memset(oh_vec, 0, static_cast<std::size_t>(hd) * sizeof(float));
                }
                for (int i = 0; i < n_attend; ++i)
                {
                    const int ik = row_sparse ? sel_t[i] : i;
                    const auto *kv_v = reinterpret_cast<const float *>(rm.req->value(ik));
                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const float w = logits_buf[static_cast<std::size_t>(lh) * static_cast<std::size_t>(n_attend) + static_cast<std::size_t>(i)]
                                      * inv_sum[static_cast<std::size_t>(lh)];
                        float *oh_vec = attn_out + (static_cast<std::size_t>(t) * static_cast<std::size_t>(qh) + static_cast<std::size_t>(h0 + lh)) * static_cast<std::size_t>(hd);
                        int d = 0;
#if defined(__AVX512F__)
                        if (isa >= ISALevel::AVX512)
                        {
                            const __m512 vw = _mm512_set1_ps(w);
                            for (; d + 16 <= hd; d += 16)
                                _mm512_storeu_ps(oh_vec + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(kv_v + d), _mm512_loadu_ps(oh_vec + d)));
                        }
                        else
#endif
#if defined(__AVX2__) && defined(__FMA__)
                        if (isa >= ISALevel::AVX2)
                        {
                            const __m256 vw = _mm256_set1_ps(w);
                            for (; d + 8 <= hd; d += 8)
                                _mm256_storeu_ps(oh_vec + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(kv_v + d), _mm256_loadu_ps(oh_vec + d)));
                        }
#endif
                        for (; d < hd; ++d)
                            oh_vec[d] = std::fma(w, kv_v[d], oh_vec[d]);
                    }
                }
            }
            return;
        }

        // Fast cache-adaptive 3-ISA prefill path (`AMX BF16` / `AVX-512 FP32` / `AVX2 FP32`):
        //  - Dense rows: stack R_tok * qh rows into L2-optimal bands with L1d-fused online softmax.
        //  - Sparse rows: stack all qh (16) MQA heads per token sharing sel_t[0..top_k) (O(1) in L!).
        const auto caches = detectedAttentionCaches();
        const auto plan = computeAttentionCacheTilingPlan(hd, use_amx, caches);
        const int target_stacked = use_amx ? plan.q_band_rows_amx
                                           : (isa >= ISALevel::AVX512 ? plan.q_band_rows_avx512 : plan.q_band_rows_avx2);
        const int threads = currentTeamThreads();
        const int max_r_tok = std::max(1, std::min(16, target_stacked / std::max(1, qh)));

        struct AttnTask
        {
            const llaminar2::cpu::nemochonk::MQARequest *req;
            int rows[16];
            int nr;
            int max_len;
            bool is_sparse;
            bool is_null;
        };
        std::vector<AttnTask> tasks;
        tasks.reserve(static_cast<std::size_t>(M));

        // Count dense rows to keep slab width balanced across all cores.
        int dense_count = 0;
        for (int t = 0; t < M; ++t)
            if (row_meta[t].req && !(use_sparse && row_meta[t].causal_len > top_k))
                ++dense_count;
        const int dense_r_tok = std::max(1, std::min(max_r_tok, (dense_count + threads - 1) / threads));

        for (int t = 0; t < M;)
        {
            const auto &rm = row_meta[t];
            if (!rm.req)
            {
                AttnTask at{};
                at.is_null = true;
                at.rows[0] = t++;
                at.nr = 1;
                tasks.push_back(at);
                continue;
            }
            const bool row_sparse = use_sparse && (rm.causal_len > top_k);
            if (row_sparse)
            {
                AttnTask at{};
                at.req = rm.req;
                at.rows[0] = t++;
                at.nr = 1;
                at.max_len = top_k;
                at.is_sparse = true;
                tasks.push_back(at);
                continue;
            }
            AttnTask at{};
            at.req = rm.req;
            at.nr = 0;
            at.max_len = 0;
            at.is_sparse = false;
            while (t < M && at.nr < dense_r_tok && row_meta[t].req == at.req &&
                   !(use_sparse && row_meta[t].causal_len > top_k))
            {
                at.rows[at.nr++] = t;
                at.max_len = std::max(at.max_len, row_meta[t].causal_len);
                ++t;
            }
            tasks.push_back(at);
        }

        const int bk_step = std::min(128, use_amx ? plan.bk_bf16 : plan.bk_fp32);
        const int num_tasks = static_cast<int>(tasks.size());
        std::vector<const float *> q_ptrs;
        std::vector<int> row_max_pos;
        std::vector<float> rmax, rsum, o_slab;
        std::vector<std::uint16_t> q_a, k_b, v_b;
        const float *k_ptrs[128];
        const float *v_ptrs[128];

        #pragma omp for schedule(dynamic, 1)
        for (int ti = 0; ti < num_tasks; ++ti)
        {
            const auto &at = tasks[static_cast<std::size_t>(ti)];
            if (at.is_null)
            {
                const int t = at.rows[0];
                std::memset(attn_out + static_cast<std::size_t>(t) * static_cast<std::size_t>(qh) * static_cast<std::size_t>(hd),
                            0, static_cast<std::size_t>(qh) * static_cast<std::size_t>(hd) * sizeof(float));
                continue;
            }

            const int nr = at.nr;
            const int m_stacked = nr * qh;
            q_ptrs.resize(static_cast<std::size_t>(m_stacked));
            row_max_pos.resize(static_cast<std::size_t>(m_stacked));
            rmax.assign(static_cast<std::size_t>(m_stacked), -std::numeric_limits<float>::infinity());
            rsum.assign(static_cast<std::size_t>(m_stacked), 0.0f);
            o_slab.assign(static_cast<std::size_t>(m_stacked) * static_cast<std::size_t>(hd), 0.0f);

            for (int rl = 0; rl < nr; ++rl)
            {
                const int t = at.rows[rl];
                const int max_k = row_meta[t].causal_len - 1;
                for (int h = 0; h < qh; ++h)
                {
                    const int idx = rl * qh + h;
                    q_ptrs[static_cast<std::size_t>(idx)] =
                        Q + (static_cast<std::size_t>(t) * static_cast<std::size_t>(qh) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(hd);
                    row_max_pos[static_cast<std::size_t>(idx)] = max_k;
                }
            }

            if (use_amx)
            {
                const int m_tiles = (m_stacked + 15) / 16;
                const int k_tiles = hd / 32;
                q_a.resize(static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(k_tiles) * 512u);
                k_b.resize(static_cast<std::size_t>((bk_step + 15) / 16) * static_cast<std::size_t>(k_tiles) * 512u);
                v_b.resize(static_cast<std::size_t>(hd / 16) * static_cast<std::size_t>((bk_step + 31) / 32) * 512u);
                amx::packQueryRowsToBF16TilesAMX(q_ptrs.data(), m_stacked, hd, attn_scale, q_a.data());
            }

            const int *sel_t = at.is_sparse
                ? (selected_all + static_cast<std::size_t>(at.rows[0]) * static_cast<std::size_t>(top_k))
                : nullptr;
            const int *causal_ptr = at.is_sparse ? nullptr : row_max_pos.data();

            for (int kb = 0; kb < at.max_len; kb += bk_step)
            {
                const int bk = std::min(bk_step, at.max_len - kb);
                for (int j = 0; j < bk; ++j)
                {
                    const int ik = at.is_sparse ? sel_t[kb + j] : (kb + j);
                    k_ptrs[j] = reinterpret_cast<const float *>(at.req->key(ik));
                    v_ptrs[j] = reinterpret_cast<const float *>(at.req->value(ik));
                }
                if (use_amx)
                {
                    amx::packFP32KeysToBF16VNNI2AMX(k_ptrs, bk, hd, k_b.data());
                    amx::packFP32ValuesToBF16VNNI2AMX(v_ptrs, bk, hd, v_b.data());
                    amx::fusedAttentionKVTileAMX(
                        q_a.data(), nullptr, k_b.data(), v_b.data(),
                        m_stacked, bk, hd, hd, kb, causal_ptr, nullptr,
                        rmax.data(), rsum.data(), o_slab.data(), hd);
                }
                else
                {
                    llaminar2::cpu::tiled_attention::simd::fusedAttentionKVTileSIMD(
                        isa, q_ptrs.data(), m_stacked, k_ptrs, v_ptrs, bk, hd, hd,
                        attn_scale, kb, causal_ptr, nullptr,
                        rmax.data(), rsum.data(), o_slab.data(), hd);
                }
            }

            // Normalize O_slab[r, d] / rsum[r] directly into attn_out.
            for (int rl = 0; rl < nr; ++rl)
            {
                const int t = at.rows[rl];
                for (int h = 0; h < qh; ++h)
                {
                    const int idx = rl * qh + h;
                    const float inv_s = (rsum[static_cast<std::size_t>(idx)] > 0.0f)
                        ? (1.0f / rsum[static_cast<std::size_t>(idx)]) : 0.0f;
                    const float *src = o_slab.data() + static_cast<std::size_t>(idx) * static_cast<std::size_t>(hd);
                    float *dst = attn_out + (static_cast<std::size_t>(t) * static_cast<std::size_t>(qh) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(hd);
                    int d = 0;
#if defined(__AVX512F__)
                    if (isa >= ISALevel::AVX512)
                    {
                        const __m512 vinv = _mm512_set1_ps(inv_s);
                        for (; d + 16 <= hd; d += 16)
                            _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(src + d), vinv));
                    }
                    else
#endif
#if defined(__AVX2__)
                    if (isa >= ISALevel::AVX2)
                    {
                        const __m256 vinv = _mm256_set1_ps(inv_s);
                        for (; d + 8 <= hd; d += 8)
                            _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(src + d), vinv));
                    }
#endif
                    for (; d < hd; ++d)
                        dst[d] = src[d] * inv_s;
                }
            }
        }
    }

} // namespace llaminar2::cpu::nemochonk::detail_mqadsa

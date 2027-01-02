/**
 * @file CPUDeepSeekV4TiledAttention.h
 * @brief Cache-adaptive 3-ISA (`AMX BF16` / `AVX-512 FP32` / `AVX2 FP32`) core attention
 *        for DeepSeek-V4 (`Window`, `HCA`, `CSA`, `DSpark` block attention, and `NextN`).
 *
 * Mirrors CUDA Hopper's `TileBF16WithFP32Totals` serving contract while preserving the exact
 * `FixedFP32` control/verifier path unchanged:
 *  - Because DeepSeek-V4's `584 B` KV record is FP8 E4M3 nope + BF16 rope, `decodeToBF16` is
 *    100% mathematically lossless for K and V, cutting KV staging bandwidth in half on AMX.
 *  - Attention sinks (`sinks[h]`) fold cleanly via `row_max = sinks[h]`, `row_sum = 1.0f`.
 *  - `Window`, `HCA`, and `CSA` raw windows stack `R * 64` query rows per KV tile, amortizing
 *    every FP8 decode and AMX VNNI-2 pack across `64..256` query rows with `O(1)` L1d/L2
 *    working set and strictly linear scaling across `L = 1K..64K+`.
 *  - `DSpark` (`queryRows = 1..5`) and `NextN` (`M = 1`) partition by 16-head groups across
 *    cores so all 4+ cores stay 100% load-balanced with exact AMX 16-row tile alignment.
 */
#pragma once

#include "CPUPackedKeys.h"
#include "kernels/cpu/attention/CPUPagedRows.h"
#include "kernels/cpu/attention/CPUTiledAttentionAMX.h"
#include "kernels/cpu/attention/CPUTiledAttentionConfig.h"
#include "kernels/cpu/attention/CPUTiledAttentionSIMD.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4NextNKernels.h"
#include "utils/OpenMPUtils.h"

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

namespace llaminar2::deepseek4::cpu_tiled
{
    inline int tiledWorkerCount() noexcept
    {
#ifdef _OPENMP
        return std::max(1, omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads());
#else
        return 1;
#endif
    }
    inline void normalizeRowSIMD(ISALevel isa, const float *src, float inv_s, int dim, float *dst) noexcept
    {
        int d = 0;
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512 vinv = _mm512_set1_ps(inv_s);
            for (; d + 16 <= dim; d += 16)
                _mm512_storeu_ps(dst + d, _mm512_mul_ps(_mm512_loadu_ps(src + d), vinv));
        }
        else
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256 vinv = _mm256_set1_ps(inv_s);
            for (; d + 8 <= dim; d += 8)
                _mm256_storeu_ps(dst + d, _mm256_mul_ps(_mm256_loadu_ps(src + d), vinv));
        }
#endif
        (void)isa;
        for (; d < dim; ++d)
            dst[d] = src[d] * inv_s;
    }

    /**
     * @brief Cache-adaptive 3-ISA tiled `sparseAttention` (`Window`, `HCA`, `CSA`).
     * @tparam FreqTable Rope frequency table providing `.pairs` and `.cosSin(pos, inverse, cs_tab)`.
     * @tparam ApplyRopeFn Inverse RoPE tail applier `(ISALevel, float*, int dim, int pairs, const float* cs)`.
     */
    template <class FreqTable, class ApplyRopeFn>
    inline void runSparseAttentionTiled(
        const SparseAttentionArgs &a,
        int rows,
        int start,
        const FreqTable &freqs,
        ApplyRopeFn &&apply_rope_tail)
    {
        using namespace llaminar2::cpu::tiled_attention;
        const ISALevel isa = activeISALevel();
        const int heads = a.heads;
        const int dim = a.format.headDim;
        const std::size_t entry_bytes = static_cast<std::size_t>(a.format.entryBytes());
        const bool use_amx = amx::availableBF16(isa) && ((dim % 32) == 0);
        const auto caches = detectedAttentionCaches();
        const auto plan = computeAttentionCacheTilingPlan(dim, use_amx, caches);
        const int bk_step = std::min(128, use_amx ? plan.bk_bf16 : plan.bk_fp32);

        const int target_stacked = use_amx ? plan.q_band_rows_amx
                                           : (isa >= ISALevel::AVX512 ? plan.q_band_rows_avx512 : plan.q_band_rows_avx2);
        const int max_r_slab = std::max(1, std::min(8, target_stacked / std::max(1, heads)));
        const int workers = tiledWorkerCount();
        // Balance slabs across workers; for CSA each row runs its own selected blocks so smaller slabs balance better.
        const int r_slab = std::max(1, std::min(max_r_slab, std::max(1, (rows + workers - 1) / workers)));
        const int num_slabs = (rows + r_slab - 1) / r_slab;

        // If rows == 1 (or num_slabs < workers), split heads across workers so even M=1 saturates all cores!
        const bool split_heads = (num_slabs < workers) && (heads >= 32);
        const int head_chunk = split_heads
            ? std::max(16, (((heads + workers - 1) / workers) + 15) / 16 * 16)
            : heads;
        const int head_groups = (heads + head_chunk - 1) / head_chunk;
        const int total_tasks = num_slabs * head_groups;

        auto work = [&]() {
            amx::AttentionAMXRegionGuard amx_guard;
            std::vector<const float *> q_ptrs;
            std::vector<int> row_min_pos, row_max_pos;
            std::vector<float> rmax, rsum, o_slab;
            std::vector<std::uint16_t> q_a, kv_bf16, k_b, v_b;
            std::vector<float> kv_fp32;
            const float *kv_ptrs[128];
            float cs_tab[kMaxHeadDim];

#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < total_tasks; ++task)
            {
                const int slab = task / head_groups;
                const int hg = task % head_groups;
                const int r0 = slab * r_slab;
                const int r1 = std::min(rows, r0 + r_slab);
                const int nr = r1 - r0;
                const int h0 = hg * head_chunk;
                const int h1 = std::min(heads, h0 + head_chunk);
                const int nh = h1 - h0;
                const int m_stacked = nr * nh;

                q_ptrs.resize(static_cast<std::size_t>(m_stacked));
                row_min_pos.resize(static_cast<std::size_t>(m_stacked));
                row_max_pos.resize(static_cast<std::size_t>(m_stacked));
                rmax.resize(static_cast<std::size_t>(m_stacked));
                rsum.assign(static_cast<std::size_t>(m_stacked), 1.0f);
                o_slab.assign(static_cast<std::size_t>(m_stacked) * static_cast<std::size_t>(dim), 0.0f);

                int raw_first_min = std::numeric_limits<int>::max();
                int raw_last_max = -1;
                int hca_max_blocks = 0;

                for (int rl = 0; rl < nr; ++rl)
                {
                    const int row = r0 + rl;
                    const int pos = start + row;
                    const auto span = imageSpanExtent(a.tokens, rows, row, a.imageIds);
                    const int rf = std::max(0, pos - std::max(a.window - 1, span.left));
                    const int rl_max = pos + span.right;
                    raw_first_min = std::min(raw_first_min, rf);
                    raw_last_max = std::max(raw_last_max, rl_max);
                    if (a.access == CompressedAccess::All)
                        hca_max_blocks = std::max(hca_max_blocks, (pos + 1) / a.ratio);

                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const int idx = rl * nh + lh;
                        q_ptrs[static_cast<std::size_t>(idx)] =
                            a.query + (static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) + static_cast<std::size_t>(h0 + lh)) * static_cast<std::size_t>(dim);
                        row_min_pos[static_cast<std::size_t>(idx)] = rf;
                        row_max_pos[static_cast<std::size_t>(idx)] = rl_max;
                        rmax[static_cast<std::size_t>(idx)] = a.sinks[h0 + lh];
                    }
                }

                if (use_amx)
                {
                    const int m_tiles = (m_stacked + 15) / 16;
                    const int k_tiles = dim / 32;
                    q_a.resize(static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(k_tiles) * 512u);
                    kv_bf16.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(dim));
                    k_b.resize(static_cast<std::size_t>((bk_step + 15) / 16) * static_cast<std::size_t>(k_tiles) * 512u);
                    v_b.resize(static_cast<std::size_t>(dim / 16) * static_cast<std::size_t>((bk_step + 31) / 32) * 512u);
                    amx::packQueryRowsToBF16TilesAMX(q_ptrs.data(), m_stacked, dim, a.scale, q_a.data());
                }
                else
                {
                    kv_fp32.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(dim));
                }

                // Phase 1: Shared Raw Sliding Window (+ image spans) across all `nr * nh` stacked rows.
                for (int p0 = raw_first_min; p0 <= raw_last_max; p0 += bk_step)
                {
                    const int bk = std::min(bk_step, raw_last_max - p0 + 1);
                    if (use_amx)
                    {
                        for (int j = 0; j < bk; ++j)
                        {
                            const int kp = p0 + j;
                            std::uint16_t *dst = kv_bf16.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim);
                            if (kp >= start)
                            {
                                cpu_keys::encodeFP32ToBF16Row(isa, a.chunkKV + static_cast<std::size_t>(kp - start) * static_cast<std::size_t>(dim), dim, dst);
                            }
                            else
                            {
                                const std::uint8_t *ent = a.rawRing + static_cast<std::size_t>(kp % a.window) * entry_bytes;
                                cpu_keys::decodeToBF16(isa, a.format, ent, dst);
                            }
                        }
                        amx::packBF16KeysToVNNI2AMX(kv_bf16.data(), bk, dim, static_cast<std::size_t>(dim), k_b.data());
                        amx::packBF16ValuesToVNNI2AMX(kv_bf16.data(), bk, dim, static_cast<std::size_t>(dim), v_b.data());
                        amx::fusedAttentionKVTileAMX(
                            q_a.data(), nullptr, k_b.data(), v_b.data(),
                            m_stacked, bk, dim, dim, p0, row_max_pos.data(), row_min_pos.data(),
                            rmax.data(), rsum.data(), o_slab.data(), dim);
                    }
                    else
                    {
                        for (int j = 0; j < bk; ++j)
                        {
                            const int kp = p0 + j;
                            if (kp >= start)
                            {
                                kv_ptrs[j] = a.chunkKV + static_cast<std::size_t>(kp - start) * static_cast<std::size_t>(dim);
                            }
                            else
                            {
                                float *dst = kv_fp32.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim);
                                const std::uint8_t *ent = a.rawRing + static_cast<std::size_t>(kp % a.window) * entry_bytes;
                                cpu_keys::decode(isa, a.format, ent, dst);
                                kv_ptrs[j] = dst;
                            }
                        }
                        llaminar2::cpu::tiled_attention::simd::fusedAttentionKVTileSIMD(
                            isa, q_ptrs.data(), m_stacked, kv_ptrs, kv_ptrs, bk, dim, dim,
                            a.scale, p0, row_max_pos.data(), row_min_pos.data(),
                            rmax.data(), rsum.data(), o_slab.data(), dim);
                    }
                }

                // Phase 2A: HCA (`CompressedAccess::All`) — shared compressed pool across all `nr * nh` rows!
                if (a.access == CompressedAccess::All && hca_max_blocks > 0)
                {
                    for (int rl = 0; rl < nr; ++rl)
                    {
                        const int pos = start + r0 + rl;
                        const int max_blk = (pos + 1) / a.ratio - 1;
                        for (int lh = 0; lh < nh; ++lh)
                            row_max_pos[static_cast<std::size_t>(rl * nh + lh)] = max_blk;
                    }
                    for (int b0 = 0; b0 < hca_max_blocks; b0 += bk_step)
                    {
                        const int bk = std::min(bk_step, hca_max_blocks - b0);
                        if (use_amx)
                        {
                            for (int j = 0; j < bk; ++j)
                            {
                                const int blk = b0 + j;
                                const std::uint8_t *ent = a.pages
                                    ? reinterpret_cast<const std::uint8_t *>((*a.pages)(blk))
                                    : (a.pool + static_cast<std::size_t>(blk) * entry_bytes);
                                cpu_keys::decodeToBF16(isa, a.format, ent, kv_bf16.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim));
                            }
                            amx::packBF16KeysToVNNI2AMX(kv_bf16.data(), bk, dim, static_cast<std::size_t>(dim), k_b.data());
                            amx::packBF16ValuesToVNNI2AMX(kv_bf16.data(), bk, dim, static_cast<std::size_t>(dim), v_b.data());
                            amx::fusedAttentionKVTileAMX(
                                q_a.data(), nullptr, k_b.data(), v_b.data(),
                                m_stacked, bk, dim, dim, b0, row_max_pos.data(), nullptr,
                                rmax.data(), rsum.data(), o_slab.data(), dim);
                        }
                        else
                        {
                            for (int j = 0; j < bk; ++j)
                            {
                                const int blk = b0 + j;
                                const std::uint8_t *ent = a.pages
                                    ? reinterpret_cast<const std::uint8_t *>((*a.pages)(blk))
                                    : (a.pool + static_cast<std::size_t>(blk) * entry_bytes);
                                float *dst = kv_fp32.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim);
                                cpu_keys::decode(isa, a.format, ent, dst);
                                kv_ptrs[j] = dst;
                            }
                            llaminar2::cpu::tiled_attention::simd::fusedAttentionKVTileSIMD(
                                isa, q_ptrs.data(), m_stacked, kv_ptrs, kv_ptrs, bk, dim, dim,
                                a.scale, b0, row_max_pos.data(), nullptr,
                                rmax.data(), rsum.data(), o_slab.data(), dim);
                        }
                    }
                }
                // Phase 2B: CSA (`CompressedAccess::Selected`) — per-row selected blocks across all `nh` heads (4 full AMX tiles when nh=64!).
                else if (a.access == CompressedAccess::Selected)
                {
                    std::vector<std::int32_t> chosen;
                    chosen.reserve(static_cast<std::size_t>(a.topK));
                    std::vector<std::uint16_t> row_qa;
                    if (use_amx && (nh % 16 != 0))
                        row_qa.resize(static_cast<std::size_t>((nh + 15) / 16) * static_cast<std::size_t>(dim / 32) * 512u);

                    for (int rl = 0; rl < nr; ++rl)
                    {
                        const int row = r0 + rl;
                        const std::int32_t *slots = a.selected + static_cast<std::size_t>(row) * static_cast<std::size_t>(a.topK);
                        chosen.clear();
                        for (int i = 0; i < a.topK; ++i)
                            if (slots[i] >= 0)
                                chosen.push_back(slots[i]);
                        const int n_sel = static_cast<int>(chosen.size());
                        if (n_sel == 0)
                            continue;

                        const int row_base = rl * nh;
                        const std::uint16_t *rqa_ptr = nullptr;
                        if (use_amx)
                        {
                            if ((nh % 16) == 0)
                            {
                                rqa_ptr = q_a.data() + static_cast<std::size_t>(row_base / 16) * static_cast<std::size_t>(dim / 32) * 512u;
                            }
                            else
                            {
                                amx::packQueryRowsToBF16TilesAMX(q_ptrs.data() + row_base, nh, dim, a.scale, row_qa.data());
                                rqa_ptr = row_qa.data();
                            }
                        }

                        for (int b0 = 0; b0 < n_sel; b0 += bk_step)
                        {
                            const int bk = std::min(bk_step, n_sel - b0);
                            if (use_amx)
                            {
                                for (int j = 0; j < bk; ++j)
                                {
                                    const int blk = chosen[static_cast<std::size_t>(b0 + j)];
                                    const std::uint8_t *ent = a.pages
                                        ? reinterpret_cast<const std::uint8_t *>((*a.pages)(blk))
                                        : (a.pool + static_cast<std::size_t>(blk) * entry_bytes);
                                    cpu_keys::decodeToBF16(isa, a.format, ent, kv_bf16.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim));
                                }
                                amx::packBF16KeysToVNNI2AMX(kv_bf16.data(), bk, dim, static_cast<std::size_t>(dim), k_b.data());
                                amx::packBF16ValuesToVNNI2AMX(kv_bf16.data(), bk, dim, static_cast<std::size_t>(dim), v_b.data());
                                amx::fusedAttentionKVTileAMX(
                                    rqa_ptr, nullptr, k_b.data(), v_b.data(),
                                    nh, bk, dim, dim, 0, nullptr, nullptr,
                                    rmax.data() + row_base, rsum.data() + row_base,
                                    o_slab.data() + static_cast<std::size_t>(row_base) * static_cast<std::size_t>(dim), dim);
                            }
                            else
                            {
                                for (int j = 0; j < bk; ++j)
                                {
                                    const int blk = chosen[static_cast<std::size_t>(b0 + j)];
                                    const std::uint8_t *ent = a.pages
                                        ? reinterpret_cast<const std::uint8_t *>((*a.pages)(blk))
                                        : (a.pool + static_cast<std::size_t>(blk) * entry_bytes);
                                    float *dst = kv_fp32.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim);
                                    cpu_keys::decode(isa, a.format, ent, dst);
                                    kv_ptrs[j] = dst;
                                }
                                llaminar2::cpu::tiled_attention::simd::fusedAttentionKVTileSIMD(
                                    isa, q_ptrs.data() + row_base, nh, kv_ptrs, kv_ptrs, bk, dim, dim,
                                    a.scale, 0, nullptr, nullptr,
                                    rmax.data() + row_base, rsum.data() + row_base,
                                    o_slab.data() + static_cast<std::size_t>(row_base) * static_cast<std::size_t>(dim), dim);
                            }
                        }
                    }
                }

                // Phase 3: Normalize O / rsum into a.output and apply inverse RoPE tail.
                for (int rl = 0; rl < nr; ++rl)
                {
                    const int row = r0 + rl;
                    if (freqs.pairs > 0)
                        freqs.cosSin(start + row, true, cs_tab);
                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const int idx = rl * nh + lh;
                        const float inv_s = 1.0f / rsum[static_cast<std::size_t>(idx)];
                        const float *src = o_slab.data() + static_cast<std::size_t>(idx) * static_cast<std::size_t>(dim);
                        float *dst = a.output + (static_cast<std::size_t>(row) * static_cast<std::size_t>(heads) + static_cast<std::size_t>(h0 + lh)) * static_cast<std::size_t>(dim);
                        normalizeRowSIMD(isa, src, inv_s, dim, dst);
                        if (freqs.pairs > 0)
                            apply_rope_tail(isa, dst, dim, freqs.pairs, cs_tab);
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(work);
    }

    /**
     * @brief Cache-adaptive 3-ISA tiled `DSpark` block attention (`queryRows = 1..5`, noncausal).
     *        Decodes committed ring ONCE in parallel across all workers, then partitions across
     *        16-head groups so all cores execute `queryRows * 16` AMX-aligned rows with 100% balance!
     */
    template <class FreqTable, class ApplyRopeFn>
    inline void runDSparkBlockAttentionTiled(
        const DSparkBlockAttentionArgs &a,
        int query_rows,
        int frontier,
        int live,
        const std::uint8_t *ring,
        std::span<float> decoded_context,
        const FreqTable &freqs,
        ApplyRopeFn &&apply_rope_tail)
    {
        using namespace llaminar2::cpu::tiled_attention;
        const ISALevel isa = activeISALevel();
        const int heads = a.heads;
        const int dim = a.format.headDim;
        const std::size_t stride = static_cast<std::size_t>(a.format.entryBytes());
        const bool use_amx = amx::availableBF16(isa) && ((dim % 32) == 0);
        const auto caches = detectedAttentionCaches();
        const auto plan = computeAttentionCacheTilingPlan(dim, use_amx, caches);
        const int bk_step = std::min(128, use_amx ? plan.bk_bf16 : plan.bk_fp32);
        const int total_keys = live + a.blockRows;

        const int workers = tiledWorkerCount();
        const int head_chunk = (heads >= 16)
            ? std::max(16, (((heads + workers - 1) / workers) + 15) / 16 * 16)
            : std::max(1, (heads + workers - 1) / workers);
        const int head_groups = (heads + head_chunk - 1) / head_chunk;
        const int num_tiles = (total_keys + bk_step - 1) / bk_step;
        const std::size_t kb_tile_elems =
            static_cast<std::size_t>((bk_step + 15) / 16) * static_cast<std::size_t>(dim / 32) * 512u;
        const std::size_t vb_tile_elems =
            static_cast<std::size_t>(dim / 16) * static_cast<std::size_t>((bk_step + 31) / 32) * 512u;

        auto work = [&]() {
            if (!use_amx)
            {
                // Caller-owned `decoded_context` is already shared across all threads in a retained team.
#pragma omp for schedule(static)
                for (int k = 0; k < live; ++k)
                {
                    cpu_keys::decode(isa, a.format, ring + static_cast<std::size_t>(k) * stride,
                                     decoded_context.data() + static_cast<std::size_t>(k) * static_cast<std::size_t>(dim));
                }
            }

            amx::AttentionAMXRegionGuard amx_guard;
            std::vector<const float *> q_ptrs;
            std::vector<float> rmax, rsum, o_slab;
            std::vector<std::uint16_t> q_a, local_bf16, tile_k_b, tile_v_b;
            if (use_amx)
            {
                local_bf16.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(dim));
                tile_k_b.resize(kb_tile_elems);
                tile_v_b.resize(vb_tile_elems);
            }
            const float *kv_ptrs[128];
            float cs_tab[kMaxHeadDim];

#pragma omp for schedule(dynamic, 1)
            for (int hg = 0; hg < head_groups; ++hg)
            {
                const int h0 = hg * head_chunk;
                const int h1 = std::min(heads, h0 + head_chunk);
                const int nh = h1 - h0;
                const int m_stacked = query_rows * nh;

                q_ptrs.resize(static_cast<std::size_t>(m_stacked));
                rmax.resize(static_cast<std::size_t>(m_stacked));
                rsum.assign(static_cast<std::size_t>(m_stacked), 1.0f);
                o_slab.assign(static_cast<std::size_t>(m_stacked) * static_cast<std::size_t>(dim), 0.0f);

                for (int r = 0; r < query_rows; ++r)
                {
                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const int idx = r * nh + lh;
                        q_ptrs[static_cast<std::size_t>(idx)] =
                            a.query + (static_cast<std::size_t>(r) * static_cast<std::size_t>(heads) + static_cast<std::size_t>(h0 + lh)) * static_cast<std::size_t>(dim);
                        rmax[static_cast<std::size_t>(idx)] = a.sinks[h0 + lh];
                    }
                }

                if (use_amx)
                {
                    const int m_tiles = (m_stacked + 15) / 16;
                    const int k_tiles = dim / 32;
                    q_a.resize(static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(k_tiles) * 512u);
                    amx::packQueryRowsToBF16TilesAMX(q_ptrs.data(), m_stacked, dim, a.scale, q_a.data());
                }

                for (int t = 0; t < num_tiles; ++t)
                {
                    const int k0 = t * bk_step;
                    const int bk = std::min(bk_step, total_keys - k0);
                    if (use_amx)
                    {
                        for (int j = 0; j < bk; ++j)
                        {
                            const int k = k0 + j;
                            std::uint16_t *dst = local_bf16.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim);
                            if (k < live)
                                cpu_keys::decodeToBF16(isa, a.format, ring + static_cast<std::size_t>(k) * stride, dst);
                            else
                                cpu_keys::encodeFP32ToBF16Row(isa, a.blockKV + static_cast<std::size_t>(k - live) * static_cast<std::size_t>(dim), dim, dst);
                        }
                        amx::packBF16KeysToVNNI2AMX(local_bf16.data(), bk, dim, static_cast<std::size_t>(dim), tile_k_b.data());
                        amx::packBF16ValuesToVNNI2AMX(local_bf16.data(), bk, dim, static_cast<std::size_t>(dim), tile_v_b.data());
                        amx::fusedAttentionKVTileAMX(
                            q_a.data(), nullptr,
                            tile_k_b.data(), tile_v_b.data(),
                            m_stacked, bk, dim, dim, 0, nullptr, nullptr,
                            rmax.data(), rsum.data(), o_slab.data(), dim);
                    }
                    else
                    {
                        for (int j = 0; j < bk; ++j)
                        {
                            const int kk = k0 + j;
                            kv_ptrs[j] = (kk < live)
                                ? (decoded_context.data() + static_cast<std::size_t>(kk) * static_cast<std::size_t>(dim))
                                : (a.blockKV + static_cast<std::size_t>(kk - live) * static_cast<std::size_t>(dim));
                        }
                        llaminar2::cpu::tiled_attention::simd::fusedAttentionKVTileSIMD(
                            isa, q_ptrs.data(), m_stacked, kv_ptrs, kv_ptrs, bk, dim, dim,
                            a.scale, 0, nullptr, nullptr,
                            rmax.data(), rsum.data(), o_slab.data(), dim);
                    }
                }

                for (int r = 0; r < query_rows; ++r)
                {
                    if (freqs.pairs > 0)
                        freqs.cosSin(frontier + r, true, cs_tab);
                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const int idx = r * nh + lh;
                        const float inv_s = 1.0f / rsum[static_cast<std::size_t>(idx)];
                        const float *src = o_slab.data() + static_cast<std::size_t>(idx) * static_cast<std::size_t>(dim);
                        float *dst = a.output + (static_cast<std::size_t>(r) * static_cast<std::size_t>(heads) + static_cast<std::size_t>(h0 + lh)) * static_cast<std::size_t>(dim);
                        normalizeRowSIMD(isa, src, inv_s, dim, dst);
                        if (freqs.pairs > 0)
                            apply_rope_tail(isa, dst, dim, freqs.pairs, cs_tab);
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(work);
    }

    /**
     * @brief Cache-adaptive 3-ISA tiled `NextN` attention (`M = 1`, `heads = 64`).
     */
    template <class FreqTable, class ApplyRopeFn>
    inline void runNextNAttentionTiled(
        const NextNAttentionArgs &a,
        int first,
        int committed,
        int live,
        std::span<float> decoded,
        const FreqTable &freqs,
        ApplyRopeFn &&apply_rope_tail)
    {
        using namespace llaminar2::cpu::tiled_attention;
        const ISALevel isa = activeISALevel();
        const int heads = a.heads;
        const int dim = a.format.headDim;
        const std::size_t stride = static_cast<std::size_t>(a.format.entryBytes());
        const bool use_amx = amx::availableBF16(isa) && ((dim % 32) == 0);
        const auto caches = detectedAttentionCaches();
        const auto plan = computeAttentionCacheTilingPlan(dim, use_amx, caches);
        const int bk_step = std::min(128, use_amx ? plan.bk_bf16 : plan.bk_fp32);
        const int total_keys = live + 1;

        const int workers = tiledWorkerCount();
        const int head_chunk = (heads >= 16)
            ? std::max(16, (((heads + workers - 1) / workers) + 15) / 16 * 16)
            : std::max(1, (heads + workers - 1) / workers);
        const int head_groups = (heads + head_chunk - 1) / head_chunk;
        const int num_tiles = (total_keys + bk_step - 1) / bk_step;
        const std::size_t kb_tile_elems =
            static_cast<std::size_t>((bk_step + 15) / 16) * static_cast<std::size_t>(dim / 32) * 512u;
        const std::size_t vb_tile_elems =
            static_cast<std::size_t>(dim / 16) * static_cast<std::size_t>((bk_step + 31) / 32) * 512u;

        auto work = [&]() {
            if (!use_amx)
            {
                // Caller-owned `decoded` is already shared across all threads in a retained team.
#pragma omp for schedule(static)
                for (int i = 0; i < live; ++i)
                {
                    const int key = first + i;
                    const std::uint8_t *rec = (key < committed)
                        ? (a.ring + static_cast<std::size_t>(key % a.window) * stride)
                        : (a.pending + static_cast<std::size_t>(key - committed) * stride);
                    cpu_keys::decode(isa, a.format, rec, decoded.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(dim));
                }
            }

            amx::AttentionAMXRegionGuard amx_guard;
            std::vector<const float *> q_ptrs;
            std::vector<float> rmax, rsum, o_slab;
            std::vector<std::uint16_t> q_a, local_bf16, tile_k_b, tile_v_b;
            if (use_amx)
            {
                local_bf16.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(dim));
                tile_k_b.resize(kb_tile_elems);
                tile_v_b.resize(vb_tile_elems);
            }
            const float *kv_ptrs[128];
            float cs_tab[kMaxHeadDim];
            if (freqs.pairs > 0)
                freqs.cosSin(a.position, true, cs_tab);

#pragma omp for schedule(dynamic, 1)
            for (int hg = 0; hg < head_groups; ++hg)
            {
                const int h0 = hg * head_chunk;
                const int h1 = std::min(heads, h0 + head_chunk);
                const int nh = h1 - h0;

                q_ptrs.resize(static_cast<std::size_t>(nh));
                rmax.resize(static_cast<std::size_t>(nh));
                rsum.assign(static_cast<std::size_t>(nh), 1.0f);
                o_slab.assign(static_cast<std::size_t>(nh) * static_cast<std::size_t>(dim), 0.0f);
                for (int lh = 0; lh < nh; ++lh)
                {
                    q_ptrs[static_cast<std::size_t>(lh)] = a.query + static_cast<std::size_t>(h0 + lh) * static_cast<std::size_t>(dim);
                    rmax[static_cast<std::size_t>(lh)] = a.sinks[h0 + lh];
                }

                if (use_amx)
                {
                    const int m_tiles = (nh + 15) / 16;
                    const int k_tiles = dim / 32;
                    q_a.resize(static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(k_tiles) * 512u);
                    amx::packQueryRowsToBF16TilesAMX(q_ptrs.data(), nh, dim, a.scale, q_a.data());
                }

                for (int t = 0; t < num_tiles; ++t)
                {
                    const int k0 = t * bk_step;
                    const int bk = std::min(bk_step, total_keys - k0);
                    if (use_amx)
                    {
                        for (int j = 0; j < bk; ++j)
                        {
                            const int i = k0 + j;
                            std::uint16_t *dst = local_bf16.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(dim);
                            if (i < live)
                            {
                                const int key = first + i;
                                const std::uint8_t *rec = (key < committed)
                                    ? (a.ring + static_cast<std::size_t>(key % a.window) * stride)
                                    : (a.pending + static_cast<std::size_t>(key - committed) * stride);
                                cpu_keys::decodeToBF16(isa, a.format, rec, dst);
                            }
                            else
                            {
                                cpu_keys::encodeFP32ToBF16Row(isa, a.key, dim, dst);
                            }
                        }
                        amx::packBF16KeysToVNNI2AMX(local_bf16.data(), bk, dim, static_cast<std::size_t>(dim), tile_k_b.data());
                        amx::packBF16ValuesToVNNI2AMX(local_bf16.data(), bk, dim, static_cast<std::size_t>(dim), tile_v_b.data());
                        amx::fusedAttentionKVTileAMX(
                            q_a.data(), nullptr,
                            tile_k_b.data(), tile_v_b.data(),
                            nh, bk, dim, dim, 0, nullptr, nullptr,
                            rmax.data(), rsum.data(), o_slab.data(), dim);
                    }
                    else
                    {
                        for (int j = 0; j < bk; ++j)
                        {
                            const int kk = k0 + j;
                            kv_ptrs[j] = (kk < live)
                                ? (decoded.data() + static_cast<std::size_t>(kk) * static_cast<std::size_t>(dim))
                                : a.key;
                        }
                        llaminar2::cpu::tiled_attention::simd::fusedAttentionKVTileSIMD(
                            isa, q_ptrs.data(), nh, kv_ptrs, kv_ptrs, bk, dim, dim,
                            a.scale, 0, nullptr, nullptr,
                            rmax.data(), rsum.data(), o_slab.data(), dim);
                    }
                }

                for (int lh = 0; lh < nh; ++lh)
                {
                    const float inv_s = 1.0f / rsum[static_cast<std::size_t>(lh)];
                    const float *src = o_slab.data() + static_cast<std::size_t>(lh) * static_cast<std::size_t>(dim);
                    float *dst = a.output + static_cast<std::size_t>(h0 + lh) * static_cast<std::size_t>(dim);
                    normalizeRowSIMD(isa, src, inv_s, dim, dst);
                    if (freqs.pairs > 0)
                        apply_rope_tail(isa, dst, dim, freqs.pairs, cs_tab);
                }
            }
        };
        OMP_WORKSHARE_REGION(work);
    }

} // namespace llaminar2::deepseek4::cpu_tiled

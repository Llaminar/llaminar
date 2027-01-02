/**
 * @file CPUQwenSparseTiledPrefill.h
 * @brief Cache-adaptive 3-ISA (`AMX BF16` / `AVX-512 FP32` / `AVX2 FP32`) tiled core attention
 *        for Qwen4Exp / QFN QSA serving prefill across all native KV cache codecs.
 *
 * Stacks `R` consecutive query rows x `G` GQA heads sharing a single KV head over their shared
 * selected-token prefix `[0, common)` so each native KV row (`FP32`, `FP16`, `BF16`, `Q8_1` +/-
 * Hadamard, `Q16_1` +/- rotation, `AQ8`, `TQ4`, `TQ8`) is decoded ONCE per L1d/L2 tile and
 * reused across up to `192` stacked query rows on AMX (`TDPBF16PS`) or `48..96` stacked rows on
 * AVX-512 (`6x4` ZMM) / AVX2 (`4x3` YMM). Each row's non-shared tail `[common, count[r])` folds
 * into the exact same `(rmax, rsum, O)` online-softmax accumulators across its `G` heads (`G = 12`
 * on QFN -> 1 full AMX tile / 2 AVX-512 strips / 3 AVX2 strips) before post-normalization inverse
 * rotation and fused sigmoid gating.
 */
#pragma once

#include "CPUQwenSparseExecution.h"
#include "CPUTiledAttentionAMX.h"
#include "CPUTiledAttentionConfig.h"
#include "CPUTiledAttentionSIMD.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace llaminar2::qwen4exp::cpu_sparse::tiled_prefill
{
    namespace detail
    {
        [[gnu::always_inline]] inline std::uint16_t fp32ToBF16RNEScalar(float v) noexcept
        {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
            const std::uint32_t lsb = (bits >> 16) & 1u;
            return static_cast<std::uint16_t>((bits + 0x7fffu + lsb) >> 16);
        }

#if defined(__AVX512F__)
        [[gnu::always_inline]] inline void storeFP32x16ToBF16AVX512(__m512 v, std::uint16_t *dst) noexcept
        {
            const __m512i bits = _mm512_castps_si512(v);
            const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
            const __m512i rounded = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7fff), lsb));
            const __m256i bf16 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), bf16);
        }
#endif

        /** @brief Decode `bk` selected rows of a native QSA KV bank into contiguous BF16 `[bk, 256]`. */
        inline void decodeQSABankSliceToBF16(
            const native_bank::Binding &bank,
            int kvHead,
            const std::int32_t *selected,
            int i0,
            int bk,
            int origin,
            int capacity,
            std::uint16_t *dst_bf16,
            ISALevel isa) noexcept
        {
            withDecoder(bank, kvHead, [&](const auto &decoder) {
                using DecT = std::remove_cvref_t<decltype(decoder)>;
                constexpr bool is_bf16 = std::is_same_v<DecT, native::Decoder<TensorType::BF16>>;
                for (int j = 0; j < bk; ++j)
                {
#if defined(__AVX512F__) || defined(__AVX2__)
                    if (j + 2 < bk)
                    {
                        const auto *pb = decoder.row(qwen4exp::detail::physicalRow(selected[i0 + j + 2], origin, capacity)).rawBytes();
                        _mm_prefetch(reinterpret_cast<const char *>(pb), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(pb + 128), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(pb + 256), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(pb + 384), _MM_HINT_T0);
                    }
#endif
                    const auto row = decoder.row(qwen4exp::detail::physicalRow(selected[i0 + j], origin, capacity));
                    std::uint16_t *out = dst_bf16 + static_cast<std::size_t>(j) * 256u;
#if defined(__AVX512F__)
                    if (isa == ISALevel::AVX512)
                    {
                        if constexpr (is_bf16)
                        {
                            const auto *src = reinterpret_cast<const std::uint16_t *>(row.rawBytes());
                            const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
                            const __m512 flt_max = _mm512_set1_ps(std::numeric_limits<float>::max());
                            for (int c = 0; c < 256; c += 16)
                            {
                                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + c));
                                const __m512 f = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
                                const __m512 mag = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(f), abs_mask));
                                if (__builtin_expect(_mm512_cmp_ps_mask(mag, flt_max, _CMP_LE_OQ) != 0xffffu, 0))
                                    native::rejectCodec();
                                _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + c), raw);
                            }
                        }
                        else
                        {
                            for (int c = 0; c < 256; c += 16)
                                storeFP32x16ToBF16AVX512(row.read16AVX512(c), out + c);
                        }
                        continue;
                    }
#endif
                    (void)isa;
                    (void)is_bf16;
                    alignas(32) float tmp[8];
                    for (int c = 0; c < 256; c += 8)
                    {
                        native::store8(tmp, row.read(c));
                        for (int u = 0; u < 8; ++u)
                            out[c + u] = fp32ToBF16RNEScalar(tmp[u]);
                    }
                }
            });
        }

        /** @brief Decode `bk` selected rows of a native QSA KV bank into contiguous FP32 `[bk, 256]`. */
        inline void decodeQSABankSliceToFP32(
            const native_bank::Binding &bank,
            int kvHead,
            const std::int32_t *selected,
            int i0,
            int bk,
            int origin,
            int capacity,
            float *dst_fp32,
            ISALevel isa) noexcept
        {
            withDecoder(bank, kvHead, [&](const auto &decoder) {
                for (int j = 0; j < bk; ++j)
                {
#if defined(__AVX512F__) || defined(__AVX2__)
                    if (j + 2 < bk)
                    {
                        const auto *pb = decoder.row(qwen4exp::detail::physicalRow(selected[i0 + j + 2], origin, capacity)).rawBytes();
                        _mm_prefetch(reinterpret_cast<const char *>(pb), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(pb + 128), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(pb + 256), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(pb + 384), _MM_HINT_T0);
                    }
#endif
                    const auto row = decoder.row(qwen4exp::detail::physicalRow(selected[i0 + j], origin, capacity));
                    float *out = dst_fp32 + static_cast<std::size_t>(j) * 256u;
#if defined(__AVX512F__)
                    if (isa == ISALevel::AVX512)
                    {
                        for (int c = 0; c < 256; c += 16)
                            _mm512_storeu_ps(out + c, row.read16AVX512(c));
                        continue;
                    }
#endif
                    (void)isa;
                    for (int c = 0; c < 256; c += 8)
                        native::store8(out + c, row.read(c));
                }
            });
        }

        /** @brief Measure longest exact shared prefix across `nr` sorted selected-index rows. */
        inline int computeCommonSelectedPrefix(const std::int32_t *const *selected, int nr, int min_count) noexcept
        {
            if (nr <= 1 || min_count <= 0)
                return min_count;
            int common = 0;
#if defined(__AVX512F__)
            const int vec_end = min_count & ~15;
            for (; common < vec_end; common += 16)
            {
                const __m512i v0 = _mm512_loadu_si512(selected[0] + common);
                __mmask16 all_eq = 0xffffu;
                for (int r = 1; r < nr; ++r)
                    all_eq &= _mm512_cmpeq_epi32_mask(v0, _mm512_loadu_si512(selected[r] + common));
                if (all_eq != 0xffffu)
                    return common + std::countr_zero(static_cast<unsigned>(~all_eq) & 0xffffu);
            }
#elif defined(__AVX2__)
            const int vec_end = min_count & ~7;
            for (; common < vec_end; common += 8)
            {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(selected[0] + common));
                __m256i all_eq = _mm256_set1_epi32(-1);
                for (int r = 1; r < nr; ++r)
                    all_eq = _mm256_and_si256(
                        all_eq,
                        _mm256_cmpeq_epi32(v0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(selected[r] + common))));
                const unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(all_eq)));
                if (mask != 0xffu)
                    return common + std::countr_zero((~mask) & 0xffu);
            }
#endif
            for (; common < min_count; ++common)
            {
                const std::int32_t tok = selected[0][common];
                for (int r = 1; r < nr; ++r)
                    if (selected[r][common] != tok)
                        return common;
            }
            return common;
        }

        /** @brief Apply `output = R^T * weighted` for TQ4/TQ8 rotated value banks. */
        inline void applyRotatedValueInverse(
            const float *weighted,
            const float *rotation_row_major,
            float *output,
            ISALevel isa) noexcept
        {
            std::fill_n(output, 256, 0.0f);
            for (int base = 0; base < 256; base += 8)
            {
                const auto frag = native::load8(weighted + base);
                if (!native::finite8(frag))
                    native::rejectCodec();
                transposeFragment(frag, rotation_row_major, base, output, isa, std::make_integer_sequence<unsigned, 8>{});
            }
        }
    } // namespace detail

    /**
     * @brief Execute QFN / Qwen4Exp selected-index prefill attention across all 3 ISAs (`AMX`,
     *        `AVX-512`, `AVX2`) and all native KV cache codecs inside the caller's OpenMP team.
     */
    inline void executeTiledPrefill(const Invocation &invocation)
    {
        using namespace ::llaminar2::cpu::tiled_attention;
        const QwenSparseAttention &p = invocation.params();
        const QwenSparseReplay &replay = invocation.replay();
        const ISALevel isa = invocation.isa();
        const int live_rows = invocation.liveRows();
        const int query_heads = invocation.queryHeads();
        const int head_start = invocation.queryHeadStart();
        const int gqa = invocation.gqaGroupSize();
        if (live_rows <= 0 || query_heads <= 0)
            return;

        constexpr int kDim = QwenSparseHeadDim; // 256
        constexpr float kScale = 0.0625f;       // 1 / sqrt(256)
        const bool use_amx = amx::availableBF16(isa);
        const auto caches = detectedAttentionCaches();
        const auto plan = computeAttentionCacheTilingPlan(kDim, false, caches);
        const int bk_step = std::min(128, use_amx ? plan.bk_bf16 : plan.bk_fp32);

        // Partition participant-local query heads into maximal contiguous same-KV-head spans.
        struct KVHeadSpan { int head_begin; int head_count; int kv_head; };
        std::array<KVHeadSpan, 32> spans{};
        int span_count = 0;
        for (int h = 0; h < query_heads;)
        {
            const int global_kv = (head_start + h) / gqa;
            const int kv_end = std::min(query_heads, (global_kv + 1) * gqa - head_start);
            if (span_count < static_cast<int>(spans.size()))
                spans[static_cast<std::size_t>(span_count)] = {h, kv_end - h, global_kv - p.kv_head_start};
            ++span_count;
            h = kv_end;
        }
        if (span_count <= 0 || span_count > static_cast<int>(spans.size()))
            native::rejectCodec();

        int max_nh = 1;
        for (int s = 0; s < span_count; ++s)
            max_nh = std::max(max_nh, spans[static_cast<std::size_t>(s)].head_count);

        const int target_stacked = use_amx
            ? plan.q_band_rows_amx
            : (isa >= ISALevel::AVX512 ? plan.q_band_rows_avx512 : plan.q_band_rows_avx2);
        const int max_r_slab = std::clamp(target_stacked / std::max(1, max_nh), 1, 16);
#ifdef _OPENMP
        const int workers = std::max(1, omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads());
#else
        const int workers = 1;
#endif
        // Aim for >= 2 waves across workers for snake/boustrophedon load balance on causal prefill.
        const int target_slabs = std::max(1, (2 * workers + span_count - 1) / span_count);
        const int r_slab = std::max(1, std::min(max_r_slab, (live_rows + target_slabs - 1) / target_slabs));
        const int num_slabs = (live_rows + r_slab - 1) / r_slab;
        const int total_tasks = num_slabs * span_count;

        const bool key_rotated = qwen4exp::detail::isRotated(p.kv.keys);
        const bool val_rotated = qwen4exp::detail::isRotated(p.kv.values);
        const bool key_q8_hadamard = (p.kv.keys.codec == TensorType::Q8_1 &&
                                      p.kv.keys.q81_hadamard_basis != kv_hadamard::KVHadamardBasis::None);
        const bool val_q8_hadamard = (p.kv.values.codec == TensorType::Q8_1 &&
                                      p.kv.values.q81_hadamard_basis != kv_hadamard::KVHadamardBasis::None);
        const bool need_q_transform = key_rotated || (p.kv_rotation != nullptr) || key_q8_hadamard;

        auto work = [&]() {
            amx::AttentionAMXRegionGuard amx_guard;
            std::vector<const float *> q_ptrs;
            std::vector<float> q_rot_buf;
            std::vector<float> rmax, rsum, o_slab;
            std::vector<std::uint16_t> q_a, row_qa, k_bf16, v_bf16, k_b, v_b;
            std::vector<float> k_fp32, v_fp32;
            const float *k_ptrs[128];
            const float *v_ptrs[128];
            const std::int32_t *sel_ptrs[16];
            int counts[16];
            int origins[16];
            int capacities[16];

#ifdef _OPENMP
            const int nt = std::max(1, omp_get_num_threads());
            const int tid = omp_get_thread_num();
#else
            const int nt = 1;
            const int tid = 0;
#endif
            // Heaviest-first snake wave assignment pairs heavy tail rows with light prefix rows (<1% skew).
            for (int wave = 0; wave * nt < total_tasks; ++wave)
            {
                const int rem = total_tasks - wave * nt;
                const int idx_in_wave = (wave & 1) ? (nt - 1 - tid) : tid;
                if (idx_in_wave >= rem)
                    continue;
                const int task = total_tasks - 1 - (wave * nt + idx_in_wave);
                const int slab = task / span_count;
                const auto &span = spans[static_cast<std::size_t>(task % span_count)];
                const int r0 = slab * r_slab;
                const int nr = std::min(r_slab, live_rows - r0);
                const int nh = span.head_count;
                const int m_stacked = nr * nh;

                bool same_mapping = true;
                int min_count = QwenSparseSelected;
                for (int rl = 0; rl < nr; ++rl)
                {
                    const int row = r0 + rl;
                    counts[rl] = p.selected_count[row];
                    if (counts[rl] <= 0 || counts[rl] > QwenSparseSelected)
                        native::rejectCodec();
                    sel_ptrs[rl] = p.selected + static_cast<std::size_t>(row) * static_cast<std::size_t>(QwenSparseSelected);
                    if (!qwen4exp::detail::resolveMapping(p.kv, replay, row, p.token_capacity, origins[rl], capacities[rl]))
                        native::rejectCodec();
                    if (rl > 0 && (origins[rl] != origins[0] || capacities[rl] != capacities[0]))
                        same_mapping = false;
                    min_count = std::min(min_count, counts[rl]);
                }

                const int common = same_mapping ? detail::computeCommonSelectedPrefix(sel_ptrs, nr, min_count) : 0;

                q_ptrs.resize(static_cast<std::size_t>(m_stacked));
                if (need_q_transform)
                    q_rot_buf.resize(static_cast<std::size_t>(m_stacked) * static_cast<std::size_t>(kDim));
                rmax.assign(static_cast<std::size_t>(m_stacked), -std::numeric_limits<float>::infinity());
                rsum.assign(static_cast<std::size_t>(m_stacked), 0.0f);
                o_slab.assign(static_cast<std::size_t>(m_stacked) * static_cast<std::size_t>(kDim), 0.0f);

                for (int rl = 0; rl < nr; ++rl)
                {
                    const int row = r0 + rl;
                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const int idx = rl * nh + lh;
                        const int rowHead = row * query_heads + span.head_begin + lh;
                        const float *q = p.query + static_cast<std::size_t>(rowHead) * static_cast<std::size_t>(kDim);
                        if (need_q_transform)
                        {
                            float *dst_q = q_rot_buf.data() + static_cast<std::size_t>(idx) * static_cast<std::size_t>(kDim);
                            if (key_rotated)
                            {
                                const float *rot = p.kv.keys.rotations[span.kv_head];
                                for (int c = 0; c < kDim; ++c)
                                {
                                    dst_q[c] = native::dot<kDim>(rot + static_cast<std::size_t>(c) * kDim, q, isa);
                                    if (!std::isfinite(dst_q[c]))
                                        native::rejectCodec();
                                }
                            }
                            else if (p.kv_rotation)
                            {
                                std::copy_n(q, kDim, dst_q);
                                p.kv_rotation->rotate_inplace(dst_q, kDim);
                                for (int c = 0; c < kDim; ++c)
                                    if (!std::isfinite(dst_q[c]))
                                        native::rejectCodec();
                            }
                            else
                            {
                                kv_hadamard::applyForwardHadamardHost(
                                    q, dst_q, kDim, p.kv.keys.q81_hadamard_basis, p.kv.keys.q81_hadamard_rotary_dim);
                                for (int c = 0; c < kDim; ++c)
                                    if (!std::isfinite(dst_q[c]))
                                        native::rejectCodec();
                            }
                            q_ptrs[static_cast<std::size_t>(idx)] = dst_q;
                        }
                        else
                        {
                            q_ptrs[static_cast<std::size_t>(idx)] = q;
                        }
                    }
                }

                if (use_amx)
                {
                    const int k_tiles = kDim / 32;
                    k_bf16.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(kDim));
                    v_bf16.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(kDim));
                    k_b.resize(static_cast<std::size_t>((bk_step + 15) / 16) * static_cast<std::size_t>(k_tiles) * 512u);
                    v_b.resize(static_cast<std::size_t>(kDim / 16) * static_cast<std::size_t>((bk_step + 31) / 32) * 512u);
                    if (common > 0)
                    {
                        const int m_tiles = (m_stacked + 15) / 16;
                        q_a.resize(static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(k_tiles) * 512u);
                        amx::packQueryRowsToBF16TilesAMX(q_ptrs.data(), m_stacked, kDim, kScale, q_a.data());
                    }
                    row_qa.resize(static_cast<std::size_t>((nh + 15) / 16) * static_cast<std::size_t>(k_tiles) * 512u);
                }
                else
                {
                    k_fp32.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(kDim));
                    v_fp32.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(kDim));
                    for (int j = 0; j < bk_step; ++j)
                    {
                        k_ptrs[j] = k_fp32.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(kDim);
                        v_ptrs[j] = v_fp32.data() + static_cast<std::size_t>(j) * static_cast<std::size_t>(kDim);
                    }
                }

                // Phase 1: Shared-prefix sweep across ALL `nr * nh` stacked rows (amortizes KV decode nr x!).
                if (common > 0)
                {
                    for (int i0 = 0; i0 < common; i0 += bk_step)
                    {
                        const int bk = std::min(bk_step, common - i0);
                        if (use_amx)
                        {
                            detail::decodeQSABankSliceToBF16(
                                invocation.keysBinding(), span.kv_head, sel_ptrs[0], i0, bk, origins[0], capacities[0], k_bf16.data(), isa);
                            detail::decodeQSABankSliceToBF16(
                                invocation.valuesBinding(), span.kv_head, sel_ptrs[0], i0, bk, origins[0], capacities[0], v_bf16.data(), isa);
                            amx::packBF16KeysToVNNI2AMX(k_bf16.data(), bk, kDim, static_cast<std::size_t>(kDim), k_b.data());
                            amx::packBF16ValuesToVNNI2AMX(v_bf16.data(), bk, kDim, static_cast<std::size_t>(kDim), v_b.data());
                            amx::fusedAttentionKVTileAMX(
                                q_a.data(), nullptr, k_b.data(), v_b.data(),
                                m_stacked, bk, kDim, kDim, 0, nullptr, nullptr,
                                rmax.data(), rsum.data(), o_slab.data(), kDim);
                        }
                        else
                        {
                            detail::decodeQSABankSliceToFP32(
                                invocation.keysBinding(), span.kv_head, sel_ptrs[0], i0, bk, origins[0], capacities[0], k_fp32.data(), isa);
                            detail::decodeQSABankSliceToFP32(
                                invocation.valuesBinding(), span.kv_head, sel_ptrs[0], i0, bk, origins[0], capacities[0], v_fp32.data(), isa);
                            simd::fusedAttentionKVTileSIMD(
                                isa, q_ptrs.data(), m_stacked, k_ptrs, v_ptrs, bk, kDim, kDim,
                                kScale, 0, nullptr, nullptr, rmax.data(), rsum.data(), o_slab.data(), kDim);
                        }
                    }
                }

                // Phase 2: Per-row tail `[common, counts[rl])` across all `nh` heads (12 heads = 1 AMX tile / 2 AVX-512 strips).
                for (int rl = 0; rl < nr; ++rl)
                {
                    if (counts[rl] <= common)
                        continue;
                    const int row_base = rl * nh;
                    if (use_amx)
                        amx::packQueryRowsToBF16TilesAMX(q_ptrs.data() + row_base, nh, kDim, kScale, row_qa.data());

                    for (int i0 = common; i0 < counts[rl]; i0 += bk_step)
                    {
                        const int bk = std::min(bk_step, counts[rl] - i0);
                        if (use_amx)
                        {
                            detail::decodeQSABankSliceToBF16(
                                invocation.keysBinding(), span.kv_head, sel_ptrs[rl], i0, bk, origins[rl], capacities[rl], k_bf16.data(), isa);
                            detail::decodeQSABankSliceToBF16(
                                invocation.valuesBinding(), span.kv_head, sel_ptrs[rl], i0, bk, origins[rl], capacities[rl], v_bf16.data(), isa);
                            amx::packBF16KeysToVNNI2AMX(k_bf16.data(), bk, kDim, static_cast<std::size_t>(kDim), k_b.data());
                            amx::packBF16ValuesToVNNI2AMX(v_bf16.data(), bk, kDim, static_cast<std::size_t>(kDim), v_b.data());
                            amx::fusedAttentionKVTileAMX(
                                row_qa.data(), nullptr, k_b.data(), v_b.data(),
                                nh, bk, kDim, kDim, 0, nullptr, nullptr,
                                rmax.data() + row_base, rsum.data() + row_base,
                                o_slab.data() + static_cast<std::size_t>(row_base) * static_cast<std::size_t>(kDim), kDim);
                        }
                        else
                        {
                            detail::decodeQSABankSliceToFP32(
                                invocation.keysBinding(), span.kv_head, sel_ptrs[rl], i0, bk, origins[rl], capacities[rl], k_fp32.data(), isa);
                            detail::decodeQSABankSliceToFP32(
                                invocation.valuesBinding(), span.kv_head, sel_ptrs[rl], i0, bk, origins[rl], capacities[rl], v_fp32.data(), isa);
                            simd::fusedAttentionKVTileSIMD(
                                isa, q_ptrs.data() + row_base, nh, k_ptrs, v_ptrs, bk, kDim, kDim,
                                kScale, 0, nullptr, nullptr,
                                rmax.data() + row_base, rsum.data() + row_base,
                                o_slab.data() + static_cast<std::size_t>(row_base) * static_cast<std::size_t>(kDim), kDim);
                        }
                    }
                }

                // Phase 3: Normalize, apply optional inverse basis rotation + sigmoid gate + finiteness check.
                alignas(64) float norm_tmp[kDim];
                for (int rl = 0; rl < nr; ++rl)
                {
                    const int row = r0 + rl;
                    const int cnt = counts[rl];
                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const int idx = rl * nh + lh;
                        const float denom = rsum[static_cast<std::size_t>(idx)];
                        if (!std::isfinite(denom) || denom <= 0.0f)
                            native::rejectCodec();
                        const int rowHead = row * query_heads + span.head_begin + lh;
                        const float *src = o_slab.data() + static_cast<std::size_t>(idx) * static_cast<std::size_t>(kDim);
                        float *out = p.output + static_cast<std::size_t>(rowHead) * static_cast<std::size_t>(kDim);
                        if (val_rotated)
                        {
                            qsaDivRow(src, norm_tmp, kDim, denom, isa);
                            detail::applyRotatedValueInverse(norm_tmp, p.kv.values.rotations[span.kv_head], out, isa);
                        }
                        else
                        {
                            qsaDivRow(src, out, kDim, denom, isa);
                            if (p.kv_rotation)
                                p.kv_rotation->inverse_rotate_inplace(out, kDim);
                            else if (val_q8_hadamard)
                                kv_hadamard::applyInverseHadamardHost(out, out, kDim, p.kv.values.q81_hadamard_basis, 0);
                        }
                        const float *gate_row = p.gate ? (p.gate + static_cast<std::size_t>(rowHead) * static_cast<std::size_t>(kDim)) : nullptr;
                        qsaApplyGateAndCheckFinite(out, gate_row, kDim, isa);
                        if (p.observations)
                            p.observations[rowHead] = {
                                static_cast<std::uint64_t>(cnt) * static_cast<std::uint64_t>(kDim),
                                static_cast<std::uint64_t>(cnt) * static_cast<std::uint64_t>(kDim),
                                static_cast<std::uint32_t>(cnt)};
                    }
                }
            }
            ::llaminar2::cpu::retainedTeamBarrier();
        };
        OMP_WORKSHARE_REGION(work);
    }
} // namespace llaminar2::qwen4exp::cpu_sparse::tiled_prefill

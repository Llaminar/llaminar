/**
 * @file CPUFlashAttentionTiledPrefill.h
 * @brief Cache-adaptive 3-ISA (`AMX BF16` / `AVX-512 FP32` / `AVX2 FP32`) tiled online-softmax
 *        prefill engine for dense / GQA `CPUFlashAttentionKernelT` across `FP32`, `FP16`, `BF16`,
 *        and `Q8_1` (+/- Hadamard) KV caches.
 *
 * Strictly opt-in via `AttentionPrefillArithmetic::TiledServingPrefill` (default `CanonicalFP32`
 * keeps every existing 0-ULP decode, grouped verifier, and replay unit test byte-identical).
 *
 * Design guarantees:
 *  - **Linear context scaling (`O(M * L)` with constant `O(1)` L1d/L2 working set):** Streams
 *    KV in runtime cache-adaptive tiles (`BK = 32..128` via `cpu_cache_observation()`), never
 *    materializing an `O(L)` score buffer or per-token allocation.
 *  - **Single-OpenMP-team megakernel compliant:** Uses `OMP_WORKSHARE_REGION` + worker-scoped
 *    `AttentionAMXRegionGuard` with heaviest-first snake (boustrophedon) wave assignment across
 *    `(query_slab, kv_head_span)` tasks for `< 1%` causal triangular load skew.
 *  - **`-ffp-contract` invariant:** Contains zero open `a * b + c` floating-point contractions so
 *    `V2_Integration_CPUAttentionArithmeticOrder` passes with 0 differing functions.
 */
#pragma once

#include "CPUFP32PagedKVView.h"
#include "../CPURetainedTeamBarrier.h"
#include "CPUTiledAttentionAMX.h"
#include "CPUTiledAttentionConfig.h"
#include "CPUTiledAttentionSIMD.h"
#include "../../attention/AttentionExecutionPolicy.h"
#include "../../../tensors/FP16Utils.h"
#include "../../../tensors/BlockStructures.h"
#include "../../../utils/OpenMPUtils.h"

#include <algorithm>
#include <array>
#include <bit>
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

namespace llaminar2::cpu::flash_tiled_prefill
{
    /** @brief Admission gate for opt-in CPU serving tiled prefill. */
    [[nodiscard]] inline bool canRunTiledServingPrefill(
        int seq_len,
        int kv_len,
        int head_dim,
        const float *mask,
        const attention::AttentionExecutionPolicy &policy) noexcept
    {
        return policy.prefill_arithmetic == attention::AttentionPrefillArithmetic::TiledServingPrefill &&
               !policy.key_cache.transformsOnRead() &&
               seq_len >= 16 &&
               kv_len > 0 &&
               mask == nullptr &&
               head_dim >= 32 &&
               (head_dim % 16) == 0;
    }

    namespace detail
    {
        [[gnu::always_inline]] inline std::uint16_t fp32ToBF16RNE(float v) noexcept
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

        inline void decodeFP16RowToFP32(ISALevel isa, const std::uint16_t *src, int dim, float *dst) noexcept
        {
            int d = 0;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                for (; d + 16 <= dim; d += 16)
                    _mm512_storeu_ps(dst + d, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + d))));
            }
            else
#endif
#if defined(__AVX2__) && defined(__F16C__)
            if (isa >= ISALevel::AVX2)
            {
                for (; d + 8 <= dim; d += 8)
                    _mm256_storeu_ps(dst + d, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + d))));
            }
#endif
            (void)isa;
            for (; d < dim; ++d)
                dst[d] = fp16_to_fp32(src[d]);
        }

        inline void decodeFP16RowToBF16(ISALevel isa, const std::uint16_t *src, int dim, std::uint16_t *dst) noexcept
        {
            int d = 0;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                for (; d + 16 <= dim; d += 16)
                {
                    const __m512 f = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + d)));
                    storeFP32x16ToBF16AVX512(f, dst + d);
                }
            }
#endif
            (void)isa;
            for (; d < dim; ++d)
                dst[d] = fp32ToBF16RNE(fp16_to_fp32(src[d]));
        }

        inline void decodeBF16RowToFP32(ISALevel isa, const std::uint16_t *src, int dim, float *dst) noexcept
        {
            int d = 0;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                for (; d + 16 <= dim; d += 16)
                {
                    const __m512i u32 = _mm512_slli_epi32(
                        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + d))), 16);
                    _mm512_storeu_ps(dst + d, _mm512_castsi512_ps(u32));
                }
            }
            else
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                for (; d + 8 <= dim; d += 8)
                {
                    const __m256i u32 = _mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + d))), 16);
                    _mm256_storeu_ps(dst + d, _mm256_castsi256_ps(u32));
                }
            }
#endif
            (void)isa;
            for (; d < dim; ++d)
                dst[d] = std::bit_cast<float>(static_cast<std::uint32_t>(src[d]) << 16);
        }

        inline void decodeQ81RowToFP32(ISALevel isa, const Q8_1Block *blocks, int dim, float *dst) noexcept
        {
            const int n_blocks = (dim + 31) / 32;
            for (int b = 0; b < n_blocks; ++b)
            {
                const float scale = fp16_to_fp32(blocks[b].d);
                const std::int8_t *qs = blocks[b].qs;
                const int base = b * 32;
                const int rem = std::min(32, dim - base);
#if defined(__AVX512F__)
                if (isa >= ISALevel::AVX512 && rem == 32)
                {
                    const __m512 vs = _mm512_set1_ps(scale);
                    const __m512 f0 = _mm512_mul_ps(vs, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)))));
                    const __m512 f1 = _mm512_mul_ps(vs, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qs + 16)))));
                    _mm512_storeu_ps(dst + base, f0);
                    _mm512_storeu_ps(dst + base + 16, f1);
                    continue;
                }
#endif
#if defined(__AVX2__)
                if (isa >= ISALevel::AVX2 && rem == 32)
                {
                    const __m256 vs = _mm256_set1_ps(scale);
                    for (int off = 0; off < 32; off += 8)
                    {
                        const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + off));
                        const __m256 f = _mm256_mul_ps(vs, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)));
                        _mm256_storeu_ps(dst + base + off, f);
                    }
                    continue;
                }
#endif
                (void)isa;
                for (int i = 0; i < rem; ++i)
                    dst[base + i] = scale * static_cast<float>(qs[i]);
            }
        }

        inline void decodeQ81RowToBF16(ISALevel isa, const Q8_1Block *blocks, int dim, std::uint16_t *dst) noexcept
        {
            const int n_blocks = (dim + 31) / 32;
            for (int b = 0; b < n_blocks; ++b)
            {
                const float scale = fp16_to_fp32(blocks[b].d);
                const std::int8_t *qs = blocks[b].qs;
                const int base = b * 32;
                const int rem = std::min(32, dim - base);
#if defined(__AVX512F__)
                if (isa >= ISALevel::AVX512 && rem == 32)
                {
                    const __m512 vs = _mm512_set1_ps(scale);
                    const __m512 f0 = _mm512_mul_ps(vs, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qs)))));
                    const __m512 f1 = _mm512_mul_ps(vs, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(qs + 16)))));
                    storeFP32x16ToBF16AVX512(f0, dst + base);
                    storeFP32x16ToBF16AVX512(f1, dst + base + 16);
                    continue;
                }
#endif
                (void)isa;
                for (int i = 0; i < rem; ++i)
                    dst[base + i] = fp32ToBF16RNE(scale * static_cast<float>(qs[i]));
            }
        }

        inline void normalizeRow(ISALevel isa, const float *src, float inv_s, int dim, float *dst) noexcept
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
    } // namespace detail

    /**
     * @brief Core cache-adaptive 3-ISA dense/GQA tiled prefill driver.
     *
     * @tparam FillAMXFn `(int kv_head, int k0, int bk, std::uint16_t *k_b, std::uint16_t *v_b, std::uint16_t *scratch_k_bf16, std::uint16_t *scratch_v_bf16)`
     * @tparam FillSIMDFn `(int kv_head, int k0, int bk, float *k_buf, float *v_buf, const float **k_ptrs, const float **v_ptrs)`
     */
    template <class FillAMXFn, class FillSIMDFn>
    inline void runDenseTiledPrefill(
        const float *Q,
        float *output,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        int head_start,
        int gqa_n_rep,
        const kv_hadamard::KVHadamardQ81Policy &q81_hadamard,
        FillAMXFn &&fill_tile_amx,
        FillSIMDFn &&fill_tile_simd)
    {
        using namespace ::llaminar2::cpu::tiled_attention;
        const ISALevel isa = activeISALevel();
        const int heads_per_kv = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const std::size_t q_row_stride = static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(head_dim);

        const bool use_amx = amx::availableBF16(isa) && ((head_dim % 32) == 0);
        const auto caches = detectedAttentionCaches();
        const auto plan = computeAttentionCacheTilingPlan(head_dim, false, caches);
        const int bk_step = std::min(128, use_amx ? plan.bk_bf16 : plan.bk_fp32);

        // Group contiguous participant-local query heads sharing one KV head.
        struct KVHeadSpan { int head_begin; int head_count; int kv_head; };
        std::vector<KVHeadSpan> spans;
        spans.reserve(static_cast<std::size_t>(n_kv_heads));
        for (int h = 0; h < n_heads;)
        {
            const int kv_h = (gqa_n_rep > 0) ? ((head_start + h) / heads_per_kv) : (h / heads_per_kv);
            int h_end = h + 1;
            while (h_end < n_heads)
            {
                const int next_kv = (gqa_n_rep > 0) ? ((head_start + h_end) / heads_per_kv) : (h_end / heads_per_kv);
                if (next_kv != kv_h)
                    break;
                ++h_end;
            }
            spans.push_back({h, h_end - h, kv_h});
            h = h_end;
        }
        const int span_count = static_cast<int>(spans.size());
        int max_nh = 1;
        for (const auto &sp : spans)
            max_nh = std::max(max_nh, sp.head_count);

        const int target_stacked = use_amx
            ? plan.q_band_rows_amx
            : (isa >= ISALevel::AVX512 ? plan.q_band_rows_avx512 : plan.q_band_rows_avx2);
        const int max_r_slab = std::clamp(target_stacked / std::max(1, max_nh), 1, 64);
#ifdef _OPENMP
        const int workers = std::max(1, omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads());
#else
        const int workers = 1;
#endif
        const int target_slabs = std::max(1, (2 * workers + span_count - 1) / span_count);
        const int r_slab = std::max(1, std::min(max_r_slab, (seq_len + target_slabs - 1) / target_slabs));
        const int num_slabs = (seq_len + r_slab - 1) / r_slab;
        const int total_tasks = num_slabs * span_count;

        const bool rotate_q = (q81_hadamard.k_basis != kv_hadamard::KVHadamardBasis::None);
        const bool rotate_v = (q81_hadamard.v_basis != kv_hadamard::KVHadamardBasis::None);

        auto work = [&]() {
            amx::AttentionAMXRegionGuard amx_guard;
            std::vector<const float *> q_ptrs;
            std::vector<float> q_rot_buf;
            std::vector<int> row_min_pos, row_max_pos;
            std::vector<float> rmax, rsum, o_slab;
            std::vector<std::uint16_t> q_a, k_b, v_b, k_bf16, v_bf16;
            std::vector<float> k_fp32, v_fp32;
            const float *k_ptrs[128];
            const float *v_ptrs[128];

#ifdef _OPENMP
            const int nt = std::max(1, omp_get_num_threads());
            const int tid = omp_get_thread_num();
#else
            const int nt = 1;
            const int tid = 0;
#endif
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
                const int nr = std::min(r_slab, seq_len - r0);
                const int nh = span.head_count;
                const int m_stacked = nr * nh;

                q_ptrs.resize(static_cast<std::size_t>(m_stacked));
                if (rotate_q)
                    q_rot_buf.resize(static_cast<std::size_t>(m_stacked) * static_cast<std::size_t>(head_dim));
                row_min_pos.resize(static_cast<std::size_t>(m_stacked));
                row_max_pos.resize(static_cast<std::size_t>(m_stacked));
                rmax.assign(static_cast<std::size_t>(m_stacked), -std::numeric_limits<float>::infinity());
                rsum.assign(static_cast<std::size_t>(m_stacked), 0.0f);
                o_slab.assign(static_cast<std::size_t>(m_stacked) * static_cast<std::size_t>(head_dim), 0.0f);

                int slab_min_k = kv_len;
                int slab_max_k = -1;
                int common_min_k = 0;
                int common_max_k = kv_len - 1;

                for (int rl = 0; rl < nr; ++rl)
                {
                    const int q_pos = r0 + rl;
                    const int abs_pos = position_offset + q_pos;
                    const int min_k = (window_size > 0) ? std::max(0, abs_pos - window_size + 1) : 0;
                    const int max_k = causal ? std::min(kv_len - 1, abs_pos) : (kv_len - 1);
                    if (min_k <= max_k)
                    {
                        slab_min_k = std::min(slab_min_k, min_k);
                        slab_max_k = std::max(slab_max_k, max_k);
                    }
                    common_min_k = std::max(common_min_k, min_k);
                    common_max_k = std::min(common_max_k, max_k);

                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const int idx = rl * nh + lh;
                        const float *raw_q = Q + static_cast<std::size_t>(q_pos) * q_row_stride +
                                             static_cast<std::size_t>(span.head_begin + lh) * static_cast<std::size_t>(head_dim);
                        if (rotate_q)
                        {
                            float *dst_q = q_rot_buf.data() + static_cast<std::size_t>(idx) * static_cast<std::size_t>(head_dim);
                            kv_hadamard::applyForwardHadamardHost(
                                raw_q, dst_q, head_dim, q81_hadamard.k_basis, q81_hadamard.rotary_dim);
                            q_ptrs[static_cast<std::size_t>(idx)] = dst_q;
                        }
                        else
                        {
                            q_ptrs[static_cast<std::size_t>(idx)] = raw_q;
                        }
                        row_min_pos[static_cast<std::size_t>(idx)] = min_k;
                        row_max_pos[static_cast<std::size_t>(idx)] = max_k;
                    }
                }

                if (slab_min_k <= slab_max_k)
                {
                    if (use_amx)
                    {
                        const int m_tiles = (m_stacked + 15) / 16;
                        const int k_tiles = head_dim / 32;
                        q_a.resize(static_cast<std::size_t>(m_tiles) * static_cast<std::size_t>(k_tiles) * 512u);
                        k_b.resize(static_cast<std::size_t>((bk_step + 15) / 16) * static_cast<std::size_t>(k_tiles) * 512u);
                        v_b.resize(static_cast<std::size_t>(head_dim / 16) * static_cast<std::size_t>((bk_step + 31) / 32) * 512u);
                        k_bf16.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(head_dim));
                        v_bf16.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(head_dim));
                        amx::packQueryRowsToBF16TilesAMX(q_ptrs.data(), m_stacked, head_dim, scale, q_a.data());
                    }
                    else
                    {
                        k_fp32.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(head_dim));
                        v_fp32.resize(static_cast<std::size_t>(bk_step) * static_cast<std::size_t>(head_dim));
                    }

                    for (int k0 = slab_min_k; k0 <= slab_max_k; k0 += bk_step)
                    {
                        const int bk = std::min(bk_step, slab_max_k - k0 + 1);
                        const bool full_visible = (k0 >= common_min_k) && (k0 + bk - 1 <= common_max_k);
                        const int *max_ptr = full_visible ? nullptr : row_max_pos.data();
                        const int *min_ptr = (full_visible || window_size <= 0) ? nullptr : row_min_pos.data();

                        if (use_amx)
                        {
                            fill_tile_amx(span.kv_head, k0, bk, k_b.data(), v_b.data(), k_bf16.data(), v_bf16.data());
                            amx::fusedAttentionKVTileAMX(
                                q_a.data(), nullptr, k_b.data(), v_b.data(),
                                m_stacked, bk, head_dim, head_dim, k0, max_ptr, min_ptr,
                                rmax.data(), rsum.data(), o_slab.data(), head_dim);
                        }
                        else
                        {
                            fill_tile_simd(span.kv_head, k0, bk, k_fp32.data(), v_fp32.data(), k_ptrs, v_ptrs);
                            simd::fusedAttentionKVTileSIMD(
                                isa, q_ptrs.data(), m_stacked, k_ptrs, v_ptrs, bk, head_dim, head_dim,
                                scale, k0, max_ptr, min_ptr,
                                rmax.data(), rsum.data(), o_slab.data(), head_dim);
                        }
                    }
                }

                // Write normalized output (and optional Q8_1 V inverse Hadamard).
                for (int rl = 0; rl < nr; ++rl)
                {
                    const int q_pos = r0 + rl;
                    for (int lh = 0; lh < nh; ++lh)
                    {
                        const int idx = rl * nh + lh;
                        const float denom = rsum[static_cast<std::size_t>(idx)];
                        float *dst = output + static_cast<std::size_t>(q_pos) * q_row_stride +
                                     static_cast<std::size_t>(span.head_begin + lh) * static_cast<std::size_t>(head_dim);
                        if (denom > 0.0f)
                        {
                            const float *src = o_slab.data() + static_cast<std::size_t>(idx) * static_cast<std::size_t>(head_dim);
                            detail::normalizeRow(isa, src, 1.0f / denom, head_dim, dst);
                            if (rotate_v)
                                kv_hadamard::applyInverseHadamardHost(dst, dst, head_dim, q81_hadamard.v_basis, 0);
                        }
                        else
                        {
                            std::memset(dst, 0, static_cast<std::size_t>(head_dim) * sizeof(float));
                        }
                    }
                }
            }
            ::llaminar2::cpu::retainedTeamBarrier();
        };
        OMP_WORKSHARE_REGION(work);
    }

    /** @brief Dense FP32 KV tiled serving prefill entrypoint. */
    inline void runFP32(
        const float *Q,
        const float *K,
        const float *V,
        float *output,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        int head_start,
        int gqa_n_rep,
        const attention::AttentionKVLogicalView &kv_logical_view)
    {
        const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * static_cast<std::size_t>(head_dim);
        runDenseTiledPrefill(
            Q, output, seq_len, kv_len, n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset, head_start, gqa_n_rep, {},
            [&](int kv_head, int k0, int bk, std::uint16_t *k_b, std::uint16_t *v_b, std::uint16_t *, std::uint16_t *) noexcept {
                const float *kp[128];
                const float *vp[128];
                const std::size_t h_off = static_cast<std::size_t>(kv_head) * static_cast<std::size_t>(head_dim);
                for (int j = 0; j < bk; ++j)
                {
                    const std::size_t phys = static_cast<std::size_t>(kv_logical_view.physicalRow(k0 + j));
                    kp[j] = K + phys * kv_stride + h_off;
                    vp[j] = V + phys * kv_stride + h_off;
                }
                ::llaminar2::cpu::tiled_attention::amx::packFP32KeysToBF16VNNI2AMX(kp, bk, head_dim, k_b);
                ::llaminar2::cpu::tiled_attention::amx::packFP32ValuesToBF16VNNI2AMX(vp, bk, head_dim, v_b);
            },
            [&](int kv_head, int k0, int bk, float *, float *, const float **k_ptrs, const float **v_ptrs) noexcept {
                const std::size_t h_off = static_cast<std::size_t>(kv_head) * static_cast<std::size_t>(head_dim);
                for (int j = 0; j < bk; ++j)
                {
                    const std::size_t phys = static_cast<std::size_t>(kv_logical_view.physicalRow(k0 + j));
                    k_ptrs[j] = K + phys * kv_stride + h_off;
                    v_ptrs[j] = V + phys * kv_stride + h_off;
                }
            });
    }

    /** @brief Dense native 16-bit (`is_bf16 == true` for BF16, `false` for FP16) KV tiled serving prefill. */
    template <bool IsBF16>
    inline void runNative16(
        const float *Q,
        const std::uint16_t *K,
        const std::uint16_t *V,
        float *output,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        int head_start,
        int gqa_n_rep,
        const attention::AttentionKVLogicalView &kv_logical_view)
    {
        const ISALevel isa = activeISALevel();
        const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * static_cast<std::size_t>(head_dim);
        runDenseTiledPrefill(
            Q, output, seq_len, kv_len, n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset, head_start, gqa_n_rep, {},
            [&](int kv_head, int k0, int bk, std::uint16_t *k_b, std::uint16_t *v_b, std::uint16_t *k_bf16, std::uint16_t *v_bf16) noexcept {
                const std::size_t h_off = static_cast<std::size_t>(kv_head) * static_cast<std::size_t>(head_dim);
                if constexpr (IsBF16)
                {
                    if (kv_logical_view.isContiguous())
                    {
                        const std::uint16_t *k_src = K + static_cast<std::size_t>(k0) * kv_stride + h_off;
                        const std::uint16_t *v_src = V + static_cast<std::size_t>(k0) * kv_stride + h_off;
                        ::llaminar2::cpu::tiled_attention::amx::packBF16KeysToVNNI2AMX(k_src, bk, head_dim, kv_stride, k_b);
                        ::llaminar2::cpu::tiled_attention::amx::packBF16ValuesToVNNI2AMX(v_src, bk, head_dim, kv_stride, v_b);
                        return;
                    }
                    for (int j = 0; j < bk; ++j)
                    {
                        const std::size_t phys = static_cast<std::size_t>(kv_logical_view.physicalRow(k0 + j));
                        std::memcpy(k_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim),
                                    K + phys * kv_stride + h_off, static_cast<std::size_t>(head_dim) * sizeof(std::uint16_t));
                        std::memcpy(v_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim),
                                    V + phys * kv_stride + h_off, static_cast<std::size_t>(head_dim) * sizeof(std::uint16_t));
                    }
                }
                else
                {
                    for (int j = 0; j < bk; ++j)
                    {
                        const std::size_t phys = static_cast<std::size_t>(kv_logical_view.physicalRow(k0 + j));
                        detail::decodeFP16RowToBF16(isa, K + phys * kv_stride + h_off, head_dim,
                                                    k_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim));
                        detail::decodeFP16RowToBF16(isa, V + phys * kv_stride + h_off, head_dim,
                                                    v_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim));
                    }
                }
                ::llaminar2::cpu::tiled_attention::amx::packBF16KeysToVNNI2AMX(k_bf16, bk, head_dim, static_cast<std::size_t>(head_dim), k_b);
                ::llaminar2::cpu::tiled_attention::amx::packBF16ValuesToVNNI2AMX(v_bf16, bk, head_dim, static_cast<std::size_t>(head_dim), v_b);
            },
            [&](int kv_head, int k0, int bk, float *k_buf, float *v_buf, const float **k_ptrs, const float **v_ptrs) noexcept {
                const std::size_t h_off = static_cast<std::size_t>(kv_head) * static_cast<std::size_t>(head_dim);
                for (int j = 0; j < bk; ++j)
                {
                    const std::size_t phys = static_cast<std::size_t>(kv_logical_view.physicalRow(k0 + j));
                    float *kd = k_buf + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
                    float *vd = v_buf + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
                    if constexpr (IsBF16)
                    {
                        detail::decodeBF16RowToFP32(isa, K + phys * kv_stride + h_off, head_dim, kd);
                        detail::decodeBF16RowToFP32(isa, V + phys * kv_stride + h_off, head_dim, vd);
                    }
                    else
                    {
                        detail::decodeFP16RowToFP32(isa, K + phys * kv_stride + h_off, head_dim, kd);
                        detail::decodeFP16RowToFP32(isa, V + phys * kv_stride + h_off, head_dim, vd);
                    }
                    k_ptrs[j] = kd;
                    v_ptrs[j] = vd;
                }
            });
    }

    /** @brief Dense Q8_1 (+/- Hadamard, POSITION_MAJOR or HEAD_MAJOR) KV tiled serving prefill. */
    inline void runQ81(
        const float *Q,
        const Q8_1Block *k_blocks,
        const Q8_1Block *v_blocks,
        float *output,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        int head_start,
        int gqa_n_rep,
        bool is_head_major,
        std::size_t rows_per_head,
        std::size_t blocks_per_head,
        std::size_t blocks_per_kv_row,
        const kv_hadamard::KVHadamardQ81Policy &q81_hadamard,
        const attention::AttentionKVLogicalView &kv_logical_view)
    {
        const ISALevel isa = activeISALevel();
        auto blockPtr = [&](const Q8_1Block *base, int kv_head, int logical_row) noexcept -> const Q8_1Block * {
            const std::size_t phys = static_cast<std::size_t>(kv_logical_view.physicalRow(logical_row));
            if (is_head_major)
                return base + (static_cast<std::size_t>(kv_head) * rows_per_head + phys) * blocks_per_head;
            return base + phys * blocks_per_kv_row + static_cast<std::size_t>(kv_head) * blocks_per_head;
        };
        runDenseTiledPrefill(
            Q, output, seq_len, kv_len, n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset, head_start, gqa_n_rep, q81_hadamard,
            [&](int kv_head, int k0, int bk, std::uint16_t *k_b, std::uint16_t *v_b, std::uint16_t *k_bf16, std::uint16_t *v_bf16) noexcept {
                for (int j = 0; j < bk; ++j)
                {
                    detail::decodeQ81RowToBF16(isa, blockPtr(k_blocks, kv_head, k0 + j), head_dim,
                                               k_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim));
                    detail::decodeQ81RowToBF16(isa, blockPtr(v_blocks, kv_head, k0 + j), head_dim,
                                               v_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim));
                }
                ::llaminar2::cpu::tiled_attention::amx::packBF16KeysToVNNI2AMX(k_bf16, bk, head_dim, static_cast<std::size_t>(head_dim), k_b);
                ::llaminar2::cpu::tiled_attention::amx::packBF16ValuesToVNNI2AMX(v_bf16, bk, head_dim, static_cast<std::size_t>(head_dim), v_b);
            },
            [&](int kv_head, int k0, int bk, float *k_buf, float *v_buf, const float **k_ptrs, const float **v_ptrs) noexcept {
                for (int j = 0; j < bk; ++j)
                {
                    float *kd = k_buf + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
                    float *vd = v_buf + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
                    detail::decodeQ81RowToFP32(isa, blockPtr(k_blocks, kv_head, k0 + j), head_dim, kd);
                    detail::decodeQ81RowToFP32(isa, blockPtr(v_blocks, kv_head, k0 + j), head_dim, vd);
                    k_ptrs[j] = kd;
                    v_ptrs[j] = vd;
                }
            });
    }

    /** @brief Paged FP32 KV pool tiled serving prefill (`CPUNativePagedKVView` continuous batching). */
    inline void runFP32Paged(
        const float *Q,
        const CPUNativePagedKVView &paged,
        float *output,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        int head_start,
        int gqa_n_rep)
    {
        const ISALevel isa = activeISALevel();
        runDenseTiledPrefill(
            Q, output, seq_len, kv_len, n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset, head_start, gqa_n_rep, {},
            [&](int kv_head, int k0, int bk, std::uint16_t *k_b, std::uint16_t *v_b, std::uint16_t *k_bf16, std::uint16_t *v_bf16) {
                auto k_rows = paged.rowsOf(kv_head, false);
                auto v_rows = paged.rowsOf(kv_head, true);
                for (int j = 0; j < bk; ++j)
                {
                    const auto *ks = reinterpret_cast<const float *>(k_rows(k0 + j));
                    const auto *vs = reinterpret_cast<const float *>(v_rows(k0 + j));
                    std::uint16_t *kd = k_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
                    std::uint16_t *vd = v_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
                    int d = 0;
#if defined(__AVX512F__)
                    if (isa >= ISALevel::AVX512)
                    {
                        for (; d + 16 <= head_dim; d += 16)
                        {
                            detail::storeFP32x16ToBF16AVX512(_mm512_loadu_ps(ks + d), kd + d);
                            detail::storeFP32x16ToBF16AVX512(_mm512_loadu_ps(vs + d), vd + d);
                        }
                    }
#endif
                    (void)isa;
                    for (; d < head_dim; ++d)
                    {
                        kd[d] = detail::fp32ToBF16RNE(ks[d]);
                        vd[d] = detail::fp32ToBF16RNE(vs[d]);
                    }
                }
                ::llaminar2::cpu::tiled_attention::amx::packBF16KeysToVNNI2AMX(k_bf16, bk, head_dim, static_cast<std::size_t>(head_dim), k_b);
                ::llaminar2::cpu::tiled_attention::amx::packBF16ValuesToVNNI2AMX(v_bf16, bk, head_dim, static_cast<std::size_t>(head_dim), v_b);
            },
            [&](int kv_head, int k0, int bk, float *, float *, const float **k_ptrs, const float **v_ptrs) {
                auto k_rows = paged.rowsOf(kv_head, false);
                auto v_rows = paged.rowsOf(kv_head, true);
                for (int j = 0; j < bk; ++j)
                {
                    k_ptrs[j] = reinterpret_cast<const float *>(k_rows(k0 + j));
                    v_ptrs[j] = reinterpret_cast<const float *>(v_rows(k0 + j));
                }
            });
    }

    /** @brief Paged FP16 KV pool tiled serving prefill (`CPUNativePagedKVView` continuous batching). */
    inline void runFP16Paged(
        const float *Q,
        const CPUNativePagedKVView &paged,
        float *output,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        bool causal,
        int window_size,
        int position_offset,
        int head_start,
        int gqa_n_rep)
    {
        const ISALevel isa = activeISALevel();
        runDenseTiledPrefill(
            Q, output, seq_len, kv_len, n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset, head_start, gqa_n_rep, {},
            [&](int kv_head, int k0, int bk, std::uint16_t *k_b, std::uint16_t *v_b, std::uint16_t *k_bf16, std::uint16_t *v_bf16) {
                auto k_rows = paged.rowsOf(kv_head, false);
                auto v_rows = paged.rowsOf(kv_head, true);
                for (int j = 0; j < bk; ++j)
                {
                    detail::decodeFP16RowToBF16(isa, reinterpret_cast<const std::uint16_t *>(k_rows(k0 + j)), head_dim,
                                                k_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim));
                    detail::decodeFP16RowToBF16(isa, reinterpret_cast<const std::uint16_t *>(v_rows(k0 + j)), head_dim,
                                                v_bf16 + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim));
                }
                ::llaminar2::cpu::tiled_attention::amx::packBF16KeysToVNNI2AMX(k_bf16, bk, head_dim, static_cast<std::size_t>(head_dim), k_b);
                ::llaminar2::cpu::tiled_attention::amx::packBF16ValuesToVNNI2AMX(v_bf16, bk, head_dim, static_cast<std::size_t>(head_dim), v_b);
            },
            [&](int kv_head, int k0, int bk, float *k_buf, float *v_buf, const float **k_ptrs, const float **v_ptrs) {
                auto k_rows = paged.rowsOf(kv_head, false);
                auto v_rows = paged.rowsOf(kv_head, true);
                for (int j = 0; j < bk; ++j)
                {
                    float *kd = k_buf + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
                    float *vd = v_buf + static_cast<std::size_t>(j) * static_cast<std::size_t>(head_dim);
                    detail::decodeFP16RowToFP32(isa, reinterpret_cast<const std::uint16_t *>(k_rows(k0 + j)), head_dim, kd);
                    detail::decodeFP16RowToFP32(isa, reinterpret_cast<const std::uint16_t *>(v_rows(k0 + j)), head_dim, vd);
                    k_ptrs[j] = kd;
                    v_ptrs[j] = vd;
                }
            });
    }
} // namespace llaminar2::cpu::flash_tiled_prefill

/**
 * @file CPUBF16BlockedGemmAVX2.h
 * @brief Zero-spill AVX2+FMA 6x16 L1d-blocked prefill GEMM for FP32 x BF16/FP16 weights.
 *
 * Mirrors CPUBF16BlockedGemmAVX512.h for AVX2-only x86 hosts (and AVX-512 hosts running
 * under forced AVX2): packs A into [Kc, 6] and unpacks transposed BF16/FP16 B strips into
 * L1d-resident [Kc, 16] FP32 panels via vectorized 8x8 AVX2 in-register transposes (avoiding
 * 4 KiB L1d set-conflict thrashing on power-of-2 K), then runs a zero-spill 6x16 FMA kernel
 * (12 YMM accumulators + 2 B vectors + 2 A broadcasts = 16 YMMs).
 *
 * Every output element executes the exact same ascending-K `Kc=128` FMA sequence regardless
 * of worker count or bundle grouping, preserving 0-ULP determinism across thread counts and
 * single vs fused-bundle invocations.
 */
#pragma once

#if defined(__AVX2__) && defined(__FMA__)

#include "tensors/Tensors.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace llaminar2::gemm::bf16_avx2
{
    inline constexpr int kBlockedMr = 6;
    inline constexpr int kBlockedNr = 16;
    inline constexpr int kBlockedKc = 128;

    struct BlockedFP16BF16ProjectionDescAVX2
    {
        const std::uint16_t *weight = nullptr;
        float *output = nullptr;
        int n = 0;
        int n_tiles = 0;
        int prefix_n_tiles = 0;
    };

    template <TensorType WeightType>
    [[gnu::always_inline]] inline __m256 loadWeight8AVX2(const std::uint16_t *ptr) noexcept
    {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ptr));
        if constexpr (WeightType == TensorType::FP16)
            return _mm256_cvtph_ps(raw);
        else
            return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
    }

    template <TensorType WeightType>
    [[gnu::always_inline]] inline float loadWeightScalarAVX2(std::uint16_t bits) noexcept
    {
        if constexpr (WeightType == TensorType::FP16)
        {
            return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(bits))));
        }
        else
        {
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            float f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        }
    }

    /** @brief Transpose 8 rows x 8 FP32 columns in registers into 8 rows x 8 columns. */
    [[gnu::always_inline]] inline void transpose8x8AVX2(
        __m256 &r0, __m256 &r1, __m256 &r2, __m256 &r3,
        __m256 &r4, __m256 &r5, __m256 &r6, __m256 &r7) noexcept
    {
        const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
        const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
        const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
        const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
        const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
        const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
        const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
        const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

        const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
        const __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
        const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
        const __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
        const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
        const __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
        const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
        const __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xEE);

        r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
        r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
        r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
        r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
        r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
        r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
        r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
        r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
    }

    /** @brief Pack transposed BF16/FP16 B[col0..col0+n_live, k0..k0+kc] into [kc][16] FP32. */
    template <TensorType WeightType>
    inline void packBPanel16AVX2(
        const std::uint16_t *weight,
        int col0,
        int n_live,
        int k0,
        int kc,
        int K,
        float (*b_pack)[kBlockedNr]) noexcept
    {
        const std::size_t ldb = static_cast<std::size_t>(K);
        const int kc8 = kc & ~7;
        for (int half = 0; half < 2; ++half)
        {
            const int c_off = half * 8;
            const int live_h = std::clamp(n_live - c_off, 0, 8);
            if (live_h == 8)
            {
                const std::uint16_t *w0 = weight + static_cast<std::size_t>(col0 + c_off + 0) * ldb + k0;
                const std::uint16_t *w1 = w0 + ldb;
                const std::uint16_t *w2 = w1 + ldb;
                const std::uint16_t *w3 = w2 + ldb;
                const std::uint16_t *w4 = w3 + ldb;
                const std::uint16_t *w5 = w4 + ldb;
                const std::uint16_t *w6 = w5 + ldb;
                const std::uint16_t *w7 = w6 + ldb;
                for (int kk = 0; kk < kc8; kk += 8)
                {
                    __m256 r0 = loadWeight8AVX2<WeightType>(w0 + kk);
                    __m256 r1 = loadWeight8AVX2<WeightType>(w1 + kk);
                    __m256 r2 = loadWeight8AVX2<WeightType>(w2 + kk);
                    __m256 r3 = loadWeight8AVX2<WeightType>(w3 + kk);
                    __m256 r4 = loadWeight8AVX2<WeightType>(w4 + kk);
                    __m256 r5 = loadWeight8AVX2<WeightType>(w5 + kk);
                    __m256 r6 = loadWeight8AVX2<WeightType>(w6 + kk);
                    __m256 r7 = loadWeight8AVX2<WeightType>(w7 + kk);
                    transpose8x8AVX2(r0, r1, r2, r3, r4, r5, r6, r7);
                    _mm256_store_ps(b_pack[kk + 0] + c_off, r0);
                    _mm256_store_ps(b_pack[kk + 1] + c_off, r1);
                    _mm256_store_ps(b_pack[kk + 2] + c_off, r2);
                    _mm256_store_ps(b_pack[kk + 3] + c_off, r3);
                    _mm256_store_ps(b_pack[kk + 4] + c_off, r4);
                    _mm256_store_ps(b_pack[kk + 5] + c_off, r5);
                    _mm256_store_ps(b_pack[kk + 6] + c_off, r6);
                    _mm256_store_ps(b_pack[kk + 7] + c_off, r7);
                }
                for (int kk = kc8; kk < kc; ++kk)
                {
                    b_pack[kk][c_off + 0] = loadWeightScalarAVX2<WeightType>(w0[kk]);
                    b_pack[kk][c_off + 1] = loadWeightScalarAVX2<WeightType>(w1[kk]);
                    b_pack[kk][c_off + 2] = loadWeightScalarAVX2<WeightType>(w2[kk]);
                    b_pack[kk][c_off + 3] = loadWeightScalarAVX2<WeightType>(w3[kk]);
                    b_pack[kk][c_off + 4] = loadWeightScalarAVX2<WeightType>(w4[kk]);
                    b_pack[kk][c_off + 5] = loadWeightScalarAVX2<WeightType>(w5[kk]);
                    b_pack[kk][c_off + 6] = loadWeightScalarAVX2<WeightType>(w6[kk]);
                    b_pack[kk][c_off + 7] = loadWeightScalarAVX2<WeightType>(w7[kk]);
                }
            }
            else if (live_h == 0)
            {
                const __m256 z = _mm256_setzero_ps();
                for (int kk = 0; kk < kc; ++kk)
                    _mm256_store_ps(b_pack[kk] + c_off, z);
            }
            else
            {
                for (int kk = 0; kk < kc; ++kk)
                {
                    for (int c = 0; c < live_h; ++c)
                        b_pack[kk][c_off + c] = loadWeightScalarAVX2<WeightType>(
                            weight[static_cast<std::size_t>(col0 + c_off + c) * ldb + k0 + kk]);
                    for (int c = live_h; c < 8; ++c)
                        b_pack[kk][c_off + c] = 0.0f;
                }
            }
        }
    }

    /** @brief Pack up to 6 rows of FP32 A[r0..r0+lr, k0..k0+kc] into contiguous [kc][6] layout. */
    inline void packATile6AVX2(
        const float *A,
        int r0,
        int lr,
        int k0,
        int kc,
        int K,
        float *a_pack) noexcept
    {
        const std::size_t lda = static_cast<std::size_t>(K);
        if (lr == 6)
        {
            const float *p0 = A + static_cast<std::size_t>(r0 + 0) * lda + k0;
            const float *p1 = p0 + lda;
            const float *p2 = p1 + lda;
            const float *p3 = p2 + lda;
            const float *p4 = p3 + lda;
            const float *p5 = p4 + lda;
            for (int kk = 0; kk < kc; ++kk)
            {
                float *dst = a_pack + static_cast<std::size_t>(kk) * kBlockedMr;
                dst[0] = p0[kk];
                dst[1] = p1[kk];
                dst[2] = p2[kk];
                dst[3] = p3[kk];
                dst[4] = p4[kk];
                dst[5] = p5[kk];
            }
            return;
        }
        for (int kk = 0; kk < kc; ++kk)
        {
            float *dst = a_pack + static_cast<std::size_t>(kk) * kBlockedMr;
            for (int r = 0; r < lr; ++r)
                dst[r] = A[static_cast<std::size_t>(r0 + r) * lda + k0 + kk];
            for (int r = lr; r < kBlockedMr; ++r)
                dst[r] = 0.0f;
        }
    }

    /** @brief Zero-spill AVX2+FMA Rx16 microkernel (R in 1..6): 2*R accs + 2 B + 2 A <= 16 YMMs. */
    template <int R>
    [[gnu::noinline]] inline void microkernelRx16AVX2(
        const float *__restrict__ a_pack,
        const float (*__restrict__ b_pack)[kBlockedNr],
        int kc,
        float *__restrict__ c_tile,
        bool first_k) noexcept
    {
        static_assert(R >= 1 && R <= kBlockedMr);
        __m256 c0[R], c1[R];
        if (first_k)
        {
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                c0[r] = _mm256_setzero_ps();
                c1[r] = _mm256_setzero_ps();
            }
        }
        else
        {
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                c0[r] = _mm256_load_ps(c_tile + r * kBlockedNr + 0);
                c1[r] = _mm256_load_ps(c_tile + r * kBlockedNr + 8);
            }
        }
        const float *ap = a_pack;
        const float *bp = &b_pack[0][0];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (int kk = 0; kk < kc; ++kk, ap += kBlockedMr, bp += kBlockedNr)
        {
            const __m256 b0 = _mm256_load_ps(bp + 0);
            const __m256 b1 = _mm256_load_ps(bp + 8);
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                const __m256 av = _mm256_broadcast_ss(ap + r);
                c0[r] = _mm256_fmadd_ps(av, b0, c0[r]);
                c1[r] = _mm256_fmadd_ps(av, b1, c1[r]);
            }
        }
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r)
        {
            _mm256_store_ps(c_tile + r * kBlockedNr + 0, c0[r]);
            _mm256_store_ps(c_tile + r * kBlockedNr + 8, c1[r]);
        }
    }

    inline void dispatchMicrokernelRx16AVX2(
        int lr, const float *a_pack, const float (*b_pack)[kBlockedNr],
        int kc, float *c_tile, bool first_k) noexcept
    {
        switch (lr)
        {
        case 6: microkernelRx16AVX2<6>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 5: microkernelRx16AVX2<5>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 4: microkernelRx16AVX2<4>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 3: microkernelRx16AVX2<3>(a_pack, b_pack, kc, c_tile, first_k); break;
        case 2: microkernelRx16AVX2<2>(a_pack, b_pack, kc, c_tile, first_k); break;
        default: microkernelRx16AVX2<1>(a_pack, b_pack, kc, c_tile, first_k); break;
        }
    }

    inline void scatterCTileRx16AVX2(
        const float *c_tile, int lr, float *c_dst, std::size_t ldc, int n_live) noexcept
    {
        if (n_live == kBlockedNr)
        {
            for (int r = 0; r < lr; ++r)
            {
                float *dst = c_dst + static_cast<std::size_t>(r) * ldc;
                const float *src = c_tile + r * kBlockedNr;
                _mm256_storeu_ps(dst + 0, _mm256_load_ps(src + 0));
                _mm256_storeu_ps(dst + 8, _mm256_load_ps(src + 8));
            }
            return;
        }
        const __m256i idx = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i m0 = _mm256_cmpgt_epi32(_mm256_set1_epi32(n_live), idx);
        const __m256i m1 = _mm256_cmpgt_epi32(_mm256_set1_epi32(n_live - 8), idx);
        for (int r = 0; r < lr; ++r)
        {
            float *dst = c_dst + static_cast<std::size_t>(r) * ldc;
            const float *src = c_tile + r * kBlockedNr;
            if (n_live >= 8)
                _mm256_storeu_ps(dst + 0, _mm256_load_ps(src + 0));
            else
                _mm256_maskstore_ps(dst + 0, m0, _mm256_load_ps(src + 0));
            if (n_live > 8)
                _mm256_maskstore_ps(dst + 8, m1, _mm256_load_ps(src + 8));
        }
    }

    /**
     * @brief Single-OMP blocked 6x16 AVX2 prefill for 1..16 FP32 x BF16/FP16 projections sharing A.
     *
     * Every (row, col) accumulates in the exact same ascending-K `Kc=128` FMA order regardless
     * of thread count or single vs fused-bundle invocation.
     */
    template <TensorType WeightType>
    inline bool run_fp32x16_blocked_bundle_prefill_avx2(
        const float *A,
        const BlockedFP16BF16ProjectionDescAVX2 *descs,
        int num_projs,
        int M,
        int K) noexcept
    {
        static_assert(WeightType == TensorType::BF16 || WeightType == TensorType::FP16);
        if (!A || !descs || num_projs <= 0 || M < 16 || K <= 0)
            return false;

        int total_n_tiles = 0;
        std::array<BlockedFP16BF16ProjectionDescAVX2, 16> metas{};
        if (num_projs > static_cast<int>(metas.size()))
            return false;
        for (int p = 0; p < num_projs; ++p)
        {
            if (!descs[p].weight || !descs[p].output || descs[p].n <= 0)
                return false;
            const int nt = (descs[p].n + kBlockedNr - 1) / kBlockedNr;
            metas[static_cast<std::size_t>(p)] = {
                descs[p].weight, descs[p].output, descs[p].n, nt, total_n_tiles};
            total_n_tiles += nt;
        }
        if (total_n_tiles <= 0)
            return false;

        constexpr int kMaxMChunk = 576; // 96 * 6 rows -> fits Qwen4 576-token prefill in 1 pass
        const int num_k_strips = (K + kBlockedKc - 1) / kBlockedKc;
        const int workers = std::max(1, omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads());
        const bool use_shared_a = !omp_in_parallel();
        thread_local std::vector<float> shared_a_buf;
        thread_local std::vector<float> shared_b_buf;
        const BlockedFP16BF16ProjectionDescAVX2 *const metas_ptr = metas.data();

        for (int m0 = 0; m0 < M; m0 += kMaxMChunk)
        {
            const int chunk_m = std::min(kMaxMChunk, M - m0);
            const int m_tiles = (chunk_m + kBlockedMr - 1) / kBlockedMr;
            // Contiguous [k_strip][mt][kc][6] layout: each k_strip is <= 288 KiB contiguous in L2!
            const std::size_t a_tile_strip_floats = static_cast<std::size_t>(kBlockedKc) * kBlockedMr;
            const std::size_t a_strip_stride = static_cast<std::size_t>(m_tiles) * a_tile_strip_floats;
            float *a_pack_base = nullptr;
            if (use_shared_a)
            {
                const std::size_t need = static_cast<std::size_t>(num_k_strips) * a_strip_stride + 16u;
                if (shared_a_buf.size() < need)
                    shared_a_buf.resize(need);
                a_pack_base = reinterpret_cast<float *>(
                    (reinterpret_cast<std::uintptr_t>(shared_a_buf.data()) + 63u) & ~std::uintptr_t(63u));
            }

            const int target_tasks = workers * 2;
            const int m_bands = (!use_shared_a || total_n_tiles >= target_tasks)
                ? 1
                : std::clamp((target_tasks + total_n_tiles - 1) / total_n_tiles, 1, std::max(1, m_tiles / 4));
            const bool use_shared_b = use_shared_a && (m_bands > 1);
            const std::size_t b_panel_floats = static_cast<std::size_t>(kBlockedKc) * kBlockedNr;
            float *shared_b_base = nullptr;
            if (use_shared_b)
            {
                const std::size_t need_b = static_cast<std::size_t>(total_n_tiles) * b_panel_floats + 16u;
                if (shared_b_buf.size() < need_b)
                    shared_b_buf.resize(need_b);
                shared_b_base = reinterpret_cast<float *>(
                    (reinterpret_cast<std::uintptr_t>(shared_b_buf.data()) + 63u) & ~std::uintptr_t(63u));
            }

            const int total_tasks = total_n_tiles * m_bands;
            const int base_mt = m_tiles / m_bands;
            const int rem_mt = m_tiles % m_bands;

            auto team_work = [=]()
            {
                if (use_shared_a)
                {
                    const int pack_tasks = num_k_strips * m_tiles;
#pragma omp for schedule(static)
                    for (int pt = 0; pt < pack_tasks; ++pt)
                    {
                        const int ks = pt / m_tiles;
                        const int mt = pt % m_tiles;
                        const int k0 = ks * kBlockedKc;
                        const int kc = std::min(kBlockedKc, K - k0);
                        const int r0 = m0 + mt * kBlockedMr;
                        const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                        packATile6AVX2(A, r0, lr, k0, kc, K,
                            a_pack_base + static_cast<std::size_t>(ks) * a_strip_stride +
                            static_cast<std::size_t>(mt) * a_tile_strip_floats);
                    }
                }

                thread_local std::vector<float> c_buf_storage;
                constexpr std::size_t kCTileFloats = static_cast<std::size_t>(kBlockedMr) * kBlockedNr;

                if (!use_shared_b)
                {
                    // Process kNBlockTiles (= 4 -> 64 cols) per outer block with k0 outer so
                    // contiguous a_strip (<= 288 KiB) + 4x c_buf (144 KiB) stay L2-resident!
                    constexpr int kNBlockTiles = 4;
                    const std::size_t c_nt_stride = static_cast<std::size_t>(m_tiles) * kCTileFloats;
                    const std::size_t need_c = static_cast<std::size_t>(kNBlockTiles) * c_nt_stride + 16u;
                    if (c_buf_storage.size() < need_c)
                        c_buf_storage.resize(need_c);
                    float *const c_buf = reinterpret_cast<float *>(
                        (reinterpret_cast<std::uintptr_t>(c_buf_storage.data()) + 63u) & ~std::uintptr_t(63u));

                    alignas(64) float b_pack[kBlockedKc][kBlockedNr];
                    alignas(64) float a_local[kBlockedKc * kBlockedMr];
                    const int total_n_blocks = (total_n_tiles + kNBlockTiles - 1) / kNBlockTiles;

#pragma omp for schedule(static)
                    for (int nb = 0; nb < total_n_blocks; ++nb)
                    {
                        const int nt_begin = nb * kNBlockTiles;
                        const int nt_count = std::min(kNBlockTiles, total_n_tiles - nt_begin);

                        for (int ks = 0; ks < num_k_strips; ++ks)
                        {
                            const int k0 = ks * kBlockedKc;
                            const int kc = std::min(kBlockedKc, K - k0);
                            const bool first_k = (ks == 0);
                            const float *const a_strip_base = use_shared_a
                                ? (a_pack_base + static_cast<std::size_t>(ks) * a_strip_stride) : nullptr;

                            for (int bi = 0; bi < nt_count; ++bi)
                            {
                                const int nt_global = nt_begin + bi;
                                int p = 0;
                                while (p + 1 < num_projs && nt_global >= metas_ptr[p + 1].prefix_n_tiles)
                                    ++p;
                                const auto &meta = metas_ptr[p];
                                const int col0 = (nt_global - meta.prefix_n_tiles) * kBlockedNr;
                                const int n_live = std::min(kBlockedNr, meta.n - col0);
                                packBPanel16AVX2<WeightType>(meta.weight, col0, n_live, k0, kc, K, b_pack);

                                float *const c_nt_base = c_buf + static_cast<std::size_t>(bi) * c_nt_stride;
                                for (int mt = 0; mt < m_tiles; ++mt)
                                {
                                    const int r0 = m0 + mt * kBlockedMr;
                                    const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                                    const float *a_ptr = nullptr;
                                    if (use_shared_a)
                                    {
                                        a_ptr = a_strip_base + static_cast<std::size_t>(mt) * a_tile_strip_floats;
                                    }
                                    else
                                    {
                                        packATile6AVX2(A, r0, lr, k0, kc, K, a_local);
                                        a_ptr = a_local;
                                    }
                                    float *c_tile = c_nt_base + static_cast<std::size_t>(mt) * kCTileFloats;
                                    dispatchMicrokernelRx16AVX2(lr, a_ptr, b_pack, kc, c_tile, first_k);
                                }
                            }
                        }

                        for (int bi = 0; bi < nt_count; ++bi)
                        {
                            const int nt_global = nt_begin + bi;
                            int p = 0;
                            while (p + 1 < num_projs && nt_global >= metas_ptr[p + 1].prefix_n_tiles)
                                ++p;
                            const auto &meta = metas_ptr[p];
                            const int col0 = (nt_global - meta.prefix_n_tiles) * kBlockedNr;
                            const int n_live = std::min(kBlockedNr, meta.n - col0);
                            const std::size_t ldc = static_cast<std::size_t>(meta.n);
                            const float *const c_nt_base = c_buf + static_cast<std::size_t>(bi) * c_nt_stride;
                            for (int mt = 0; mt < m_tiles; ++mt)
                            {
                                const int r0 = m0 + mt * kBlockedMr;
                                const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                                const float *c_tile = c_nt_base + static_cast<std::size_t>(mt) * kCTileFloats;
                                float *c_dst = meta.output + static_cast<std::size_t>(r0) * ldc + col0;
                                scatterCTileRx16AVX2(c_tile, lr, c_dst, ldc, n_live);
                            }
                        }
                    }
                }
                else
                {
                    const int tid = omp_get_thread_num();
                    const int nt_team = std::max(1, omp_get_num_threads());
                    const int t_base = total_tasks / nt_team;
                    const int t_rem = total_tasks % nt_team;
                    const int task_begin = tid * t_base + std::min(tid, t_rem);
                    const int task_count = t_base + (tid < t_rem ? 1 : 0);
                    const int max_mt_per_task = base_mt + (rem_mt > 0 ? 1 : 0);
                    const std::size_t c_task_stride = static_cast<std::size_t>(max_mt_per_task) * kCTileFloats;
                    const std::size_t need_c = static_cast<std::size_t>(std::max(1, task_count)) * c_task_stride + 16u;
                    if (c_buf_storage.size() < need_c)
                        c_buf_storage.resize(need_c);
                    float *const c_buf = reinterpret_cast<float *>(
                        (reinterpret_cast<std::uintptr_t>(c_buf_storage.data()) + 63u) & ~std::uintptr_t(63u));

                    for (int ks = 0; ks < num_k_strips; ++ks)
                    {
                        const int k0 = ks * kBlockedKc;
                        const int kc = std::min(kBlockedKc, K - k0);
                        const bool first_k = (ks == 0);
                        const bool last_k = (ks + 1 == num_k_strips);
                        const float *const a_strip_base = a_pack_base + static_cast<std::size_t>(ks) * a_strip_stride;

#pragma omp for schedule(static)
                        for (int nt_global = 0; nt_global < total_n_tiles; ++nt_global)
                        {
                            int p = 0;
                            while (p + 1 < num_projs && nt_global >= metas_ptr[p + 1].prefix_n_tiles)
                                ++p;
                            const auto &meta = metas_ptr[p];
                            const int col0 = (nt_global - meta.prefix_n_tiles) * kBlockedNr;
                            const int n_live = std::min(kBlockedNr, meta.n - col0);
                            auto *bp = reinterpret_cast<float (*)[kBlockedNr]>(
                                shared_b_base + static_cast<std::size_t>(nt_global) * b_panel_floats);
                            packBPanel16AVX2<WeightType>(meta.weight, col0, n_live, k0, kc, K, bp);
                        }

                        for (int ti = 0; ti < task_count; ++ti)
                        {
                            const int task = task_begin + ti;
                            const int nt_global = task / m_bands;
                            const int mb = task % m_bands;
                            const int mt_begin = mb * base_mt + std::min(mb, rem_mt);
                            const int mt_count = base_mt + (mb < rem_mt ? 1 : 0);

                            int p = 0;
                            while (p + 1 < num_projs && nt_global >= metas_ptr[p + 1].prefix_n_tiles)
                                ++p;
                            const auto &meta = metas_ptr[p];
                            const int col0 = (nt_global - meta.prefix_n_tiles) * kBlockedNr;
                            const int n_live = std::min(kBlockedNr, meta.n - col0);
                            const std::size_t ldc = static_cast<std::size_t>(meta.n);
                            const auto *bp = reinterpret_cast<const float (*)[kBlockedNr]>(
                                shared_b_base + static_cast<std::size_t>(nt_global) * b_panel_floats);
                            float *task_c = c_buf + static_cast<std::size_t>(ti) * c_task_stride;

                            for (int mti = 0; mti < mt_count; ++mti)
                            {
                                const int mt = mt_begin + mti;
                                const int r0 = m0 + mt * kBlockedMr;
                                const int lr = std::min(kBlockedMr, m0 + chunk_m - r0);
                                const float *a_ptr = a_strip_base + static_cast<std::size_t>(mt) * a_tile_strip_floats;
                                float *c_tile = task_c + static_cast<std::size_t>(mti) * kCTileFloats;
                                dispatchMicrokernelRx16AVX2(lr, a_ptr, bp, kc, c_tile, first_k);
                                if (last_k)
                                {
                                    float *c_dst = meta.output + static_cast<std::size_t>(r0) * ldc + col0;
                                    scatterCTileRx16AVX2(c_tile, lr, c_dst, ldc, n_live);
                                }
                            }
                        }
                        if (!last_k)
                        {
#pragma omp barrier
                        }
                    }
                }
            };
            OMP_WORKSHARE_REGION(team_work);
        }
        return true;
    }
} // namespace llaminar2::gemm::bf16_avx2

#endif // defined(__AVX2__) && defined(__FMA__)

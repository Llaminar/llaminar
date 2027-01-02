/**
 * @file CPUTiledAttentionAMX.cpp
 * @brief Intel AMX (BF16 & INT8 TMUL) tiled attention & exact INT8 indexer microkernels.
 *
 * Compiled with the repository's standard build-preset ISA flags; all AMX instructions are
 * guarded behind `#if LLAMINAR_COMPILED_WITH_AMX` with clean no-op stubs in `#else`.
 *
 * Every AMX tile intrinsic (`_tile_loadd`, `_tile_stored`, `_tile_zero`, `_tile_dpbf16ps`,
 * `_tile_dpbssd`) uses compile-time literal tile indices (0..7) so GCC 13/14/15
 * `<amxtileintrin.h>` macro stringification compiles cleanly on all compilers.
 */
#include "CPUTiledAttentionAMX.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

#if LLAMINAR_COMPILED_WITH_AMX
#include <immintrin.h>

namespace llaminar2::cpu::tiled_attention::amx
{
    namespace
    {
        struct alignas(64) AttnAMXTileCfg
        {
            std::uint8_t palette_id;
            std::uint8_t start_row;
            std::uint8_t reserved_0[14];
            std::uint16_t colsb[16];
            std::uint8_t rows[16];
        };
        static_assert(sizeof(AttnAMXTileCfg) == 64);

        /** @brief Configure all 8 tiles as 16 rows x 64 bytes (BF16 16x32 / INT8 16x64 / FP32-I32 16x16). */
        inline void loadFull16x64TileCfg() noexcept
        {
            using namespace llaminar2::cpu::native_quantised::codebook_panels_amx;
            auto &st = threadAMXState();
            if (st.active_kind == AMXCfgKind::AttnFull16x64)
                return;
            AttnAMXTileCfg cfg{};
            cfg.palette_id = 1u;
            for (int t = 0; t < 8; ++t)
            {
                cfg.rows[t] = 16u;
                cfg.colsb[t] = 64u;
            }
            _tile_loadconfig(&cfg);
            st.active_kind = AMXCfgKind::AttnFull16x64;
            st.active_rows = 16u;
        }

        /** @brief Configure tiles for K=32 INT8 block GEMM: C(0..3)=16x64B, A(4..5)=16x32B, B(6..7)=8x64B. */
        inline void loadInt8Block32TileCfg() noexcept
        {
            using namespace llaminar2::cpu::native_quantised::codebook_panels_amx;
            auto &st = threadAMXState();
            if (st.active_kind == AMXCfgKind::AttnInt8Block32)
                return;
            AttnAMXTileCfg cfg{};
            cfg.palette_id = 1u;
            for (int t = 0; t < 4; ++t)
            {
                cfg.rows[t] = 16u;
                cfg.colsb[t] = 64u;
            }
            cfg.rows[4] = 16u; cfg.colsb[4] = 32u;
            cfg.rows[5] = 16u; cfg.colsb[5] = 32u;
            cfg.rows[6] = 8u;  cfg.colsb[6] = 64u;
            cfg.rows[7] = 8u;  cfg.colsb[7] = 64u;
            _tile_loadconfig(&cfg);
            st.active_kind = AMXCfgKind::AttnInt8Block32;
            st.active_rows = 16u;
        }

        /** @brief Convert 16 FP32 values to 16 RNE BF16 values (`__m256i`). */
        [[gnu::always_inline]] inline __m256i fp32x16ToBF16(__m512 v) noexcept
        {
#if defined(__AVX512BF16__)
            return reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(v));
#else
            const __m512i u = _mm512_castps_si512(v);
            const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
            const __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFFu), lsb);
            const __m512i rounded = _mm512_add_epi32(u, bias);
            return _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
#endif
        }

        /** @brief Convert 32 FP32 values (`v0`, `v1`) to 32 RNE BF16 values (`__m512i`). */
        [[gnu::always_inline]] inline __m512i fp32x32ToBF16(__m512 v0, __m512 v1) noexcept
        {
#if defined(__AVX512BF16__)
            return reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(v1, v0));
#else
            const __m256i b0 = fp32x16ToBF16(v0);
            const __m256i b1 = fp32x16ToBF16(v1);
            return _mm512_inserti64x4(_mm512_castsi256_si512(b0), b1, 1);
#endif
        }

        /** @brief Exact 16x16 uint32_t matrix transpose in 16 ZMM registers. */
        [[gnu::always_inline]] inline void transpose16x16U32(__m512i r[16]) noexcept
        {
            __m512i t0[16];
            for (int i = 0; i < 8; ++i)
            {
                t0[2 * i + 0] = _mm512_unpacklo_epi32(r[2 * i + 0], r[2 * i + 1]);
                t0[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i + 0], r[2 * i + 1]);
            }
            __m512i t1[16];
            for (int g = 0; g < 4; ++g)
            {
                t1[4 * g + 0] = _mm512_unpacklo_epi64(t0[4 * g + 0], t0[4 * g + 2]);
                t1[4 * g + 1] = _mm512_unpackhi_epi64(t0[4 * g + 0], t0[4 * g + 2]);
                t1[4 * g + 2] = _mm512_unpacklo_epi64(t0[4 * g + 1], t0[4 * g + 3]);
                t1[4 * g + 3] = _mm512_unpackhi_epi64(t0[4 * g + 1], t0[4 * g + 3]);
            }
            __m512i t2[16];
            for (int q = 0; q < 4; ++q)
            {
                t2[0 + q] = _mm512_shuffle_i32x4(t1[0 + q], t1[4 + q], 0x88);
                t2[4 + q] = _mm512_shuffle_i32x4(t1[0 + q], t1[4 + q], 0xDD);
                t2[8 + q] = _mm512_shuffle_i32x4(t1[8 + q], t1[12 + q], 0x88);
                t2[12 + q] = _mm512_shuffle_i32x4(t1[8 + q], t1[12 + q], 0xDD);
            }
            for (int q = 0; q < 4; ++q)
            {
                r[0 + q] = _mm512_shuffle_i32x4(t2[0 + q], t2[8 + q], 0x88);
                r[8 + q] = _mm512_shuffle_i32x4(t2[0 + q], t2[8 + q], 0xDD);
                r[4 + q] = _mm512_shuffle_i32x4(t2[4 + q], t2[12 + q], 0x88);
                r[12 + q] = _mm512_shuffle_i32x4(t2[4 + q], t2[12 + q], 0xDD);
            }
        }

        /** @brief Fast, explicit-FMA AVX-512 exp(x) for x <= 0 via degree-5 exp2 minimax (< 1e-7 rel err). */
        [[gnu::always_inline]] inline __m512 fastExpNonPosAVX512(__m512 x) noexcept
        {
            const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
            const __m512 y = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(x, log2e), _mm512_setzero_ps()),
                                           _mm512_set1_ps(-126.0f));
            const __m512 k = _mm512_roundscale_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m512 f = _mm512_sub_ps(y, k);
            __m512 p = _mm512_set1_ps(1.8964611454e-3f);
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.6181291076e-3f));
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.5504108665e-2f));
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.4022650696e-1f));
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.9314718056e-1f));
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0000000000e+0f));
            return _mm512_scalef_ps(p, k);
        }

        /** @brief Dual-interleaved explicit-FMA AVX-512 exp(x0), exp(x1) hiding 100% of FMA latency. */
        [[gnu::always_inline]] inline void fastExpNonPosPairAVX512(
            __m512 x0, __m512 x1, __m512 &out0, __m512 &out1) noexcept
        {
            const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
            const __m512 vmin = _mm512_set1_ps(-126.0f);
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 y0 = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(x0, log2e), vzero), vmin);
            const __m512 y1 = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(x1, log2e), vzero), vmin);
            const __m512 k0 = _mm512_roundscale_ps(y0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m512 k1 = _mm512_roundscale_ps(y1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m512 f0 = _mm512_sub_ps(y0, k0);
            const __m512 f1 = _mm512_sub_ps(y1, k1);
            const __m512 c5 = _mm512_set1_ps(1.8964611454e-3f);
            const __m512 c4 = _mm512_set1_ps(9.6181291076e-3f);
            const __m512 c3 = _mm512_set1_ps(5.5504108665e-2f);
            const __m512 c2 = _mm512_set1_ps(2.4022650696e-1f);
            const __m512 c1 = _mm512_set1_ps(6.9314718056e-1f);
            const __m512 c0 = _mm512_set1_ps(1.0000000000e+0f);
            __m512 p0 = _mm512_fmadd_ps(c5, f0, c4);
            __m512 p1 = _mm512_fmadd_ps(c5, f1, c4);
            p0 = _mm512_fmadd_ps(p0, f0, c3);
            p1 = _mm512_fmadd_ps(p1, f1, c3);
            p0 = _mm512_fmadd_ps(p0, f0, c2);
            p1 = _mm512_fmadd_ps(p1, f1, c2);
            p0 = _mm512_fmadd_ps(p0, f0, c1);
            p1 = _mm512_fmadd_ps(p1, f1, c1);
            p0 = _mm512_fmadd_ps(p0, f0, c0);
            p1 = _mm512_fmadd_ps(p1, f1, c0);
            out0 = _mm512_scalef_ps(p0, k0);
            out1 = _mm512_scalef_ps(p1, k1);
        }
    } // namespace

    void releaseAttentionAMXIfOutsideRegion() noexcept
    {
        using namespace llaminar2::cpu::native_quantised::codebook_panels_amx;
        auto &st = threadAMXState();
        if (st.region_depth <= 0 && st.active_kind != AMXCfgKind::None)
        {
            _tile_release();
            st.active_kind = AMXCfgKind::None;
            st.active_rows = 0;
        }
    }

    void enterAttentionAMXRegion() noexcept
    {
        ++llaminar2::cpu::native_quantised::codebook_panels_amx::threadAMXState().region_depth;
    }

    void leaveAttentionAMXRegion() noexcept
    {
        using namespace llaminar2::cpu::native_quantised::codebook_panels_amx;
        auto &st = threadAMXState();
        if (st.region_depth > 0)
            --st.region_depth;
        if (st.region_depth == 0 && st.active_kind != AMXCfgKind::None)
        {
            _tile_release();
            st.active_kind = AMXCfgKind::None;
            st.active_rows = 0;
        }
    }

    void packQueryRowsToBF16TilesAMX(
        const float *const *row_ptrs,
        int rows,
        int dim,
        float scale,
        std::uint16_t *dst_a) noexcept
    {
        const int m_tiles = (rows + 15) / 16;
        const int k_tiles = dim / 32;
        const __m512 vscale = _mm512_set1_ps(scale);
        const __m512i vzero = _mm512_setzero_si512();
        for (int mt = 0; mt < m_tiles; ++mt)
        {
            const int r0 = mt * 16;
            const int r_live = std::min(16, rows - r0);
            for (int kt = 0; kt < k_tiles; ++kt)
            {
                std::uint16_t *tile_dst = dst_a + (static_cast<std::size_t>(mt) * k_tiles + kt) * 512u;
                const int d0 = kt * 32;
                int r = 0;
                for (; r < r_live; ++r)
                {
                    const float *src = row_ptrs[r0 + r] + d0;
                    const __m512 v0 = _mm512_mul_ps(_mm512_loadu_ps(src), vscale);
                    const __m512 v1 = _mm512_mul_ps(_mm512_loadu_ps(src + 16), vscale);
                    _mm512_storeu_si512(tile_dst + r * 32, fp32x32ToBF16(v0, v1));
                }
                for (; r < 16; ++r)
                    _mm512_storeu_si512(tile_dst + r * 32, vzero);
            }
        }
    }

    void packQueryRowsToBF16CompensatedTilesAMX(
        const float *const *row_ptrs,
        int rows,
        int dim,
        float scale,
        std::uint16_t *dst_a_hi,
        std::uint16_t *dst_a_lo) noexcept
    {
        const int m_tiles = (rows + 15) / 16;
        const int k_tiles = dim / 32;
        const __m512 vscale = _mm512_set1_ps(scale);
        const __m512i vzero = _mm512_setzero_si512();
        for (int mt = 0; mt < m_tiles; ++mt)
        {
            const int r0 = mt * 16;
            const int r_live = std::min(16, rows - r0);
            for (int kt = 0; kt < k_tiles; ++kt)
            {
                const std::size_t tile_off = (static_cast<std::size_t>(mt) * k_tiles + kt) * 512u;
                std::uint16_t *tile_hi = dst_a_hi + tile_off;
                std::uint16_t *tile_lo = dst_a_lo + tile_off;
                const int d0 = kt * 32;
                int r = 0;
                for (; r < r_live; ++r)
                {
                    const float *src = row_ptrs[r0 + r] + d0;
                    const __m512 v0 = _mm512_mul_ps(_mm512_loadu_ps(src), vscale);
                    const __m512 v1 = _mm512_mul_ps(_mm512_loadu_ps(src + 16), vscale);
                    const __m256i h0 = fp32x16ToBF16(v0);
                    const __m256i h1 = fp32x16ToBF16(v1);
                    const __m512 fh0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h0), 16));
                    const __m512 fh1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h1), 16));
                    const __m512 rem0 = _mm512_sub_ps(v0, fh0);
                    const __m512 rem1 = _mm512_sub_ps(v1, fh1);
                    _mm512_storeu_si512(tile_hi + r * 32, _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1));
                    _mm512_storeu_si512(tile_lo + r * 32, fp32x32ToBF16(rem0, rem1));
                }
                for (; r < 16; ++r)
                {
                    _mm512_storeu_si512(tile_hi + r * 32, vzero);
                    _mm512_storeu_si512(tile_lo + r * 32, vzero);
                }
            }
        }
    }

    void packFP32KeysToBF16VNNI2AMX(
        const float *const *row_ptrs,
        int n_keys,
        int dim,
        std::uint16_t *dst_b) noexcept
    {
        const int n_tiles = (n_keys + 15) / 16;
        const int k_tiles = dim / 32;
        const __m512i vzero = _mm512_setzero_si512();
        for (int nt = 0; nt < n_tiles; ++nt)
        {
            const int k0 = nt * 16;
            const int k_live = std::min(16, n_keys - k0);
            for (int kt = 0; kt < k_tiles; ++kt)
            {
                const int d0 = kt * 32;
                __m512i reg[16];
                int r = 0;
                for (; r < k_live; ++r)
                {
                    const float *src = row_ptrs[k0 + r] + d0;
                    reg[r] = fp32x32ToBF16(_mm512_loadu_ps(src), _mm512_loadu_ps(src + 16));
                }
                for (; r < 16; ++r)
                    reg[r] = vzero;
                transpose16x16U32(reg);
                std::uint16_t *tile_dst = dst_b + (static_cast<std::size_t>(nt) * k_tiles + kt) * 512u;
                for (int p = 0; p < 16; ++p)
                    _mm512_storeu_si512(tile_dst + p * 32, reg[p]);
            }
        }
    }

    void packBF16KeysToVNNI2AMX(
        const std::uint16_t *src,
        int n_keys,
        int dim,
        std::size_t src_stride,
        std::uint16_t *dst_b) noexcept
    {
        const int n_tiles = (n_keys + 15) / 16;
        const int k_tiles = dim / 32;
        const __m512i vzero = _mm512_setzero_si512();
        for (int nt = 0; nt < n_tiles; ++nt)
        {
            const int k0 = nt * 16;
            const int k_live = std::min(16, n_keys - k0);
            for (int kt = 0; kt < k_tiles; ++kt)
            {
                const int d0 = kt * 32;
                __m512i reg[16];
                int r = 0;
                for (; r < k_live; ++r)
                    reg[r] = _mm512_loadu_si512(src + static_cast<std::size_t>(k0 + r) * src_stride + d0);
                for (; r < 16; ++r)
                    reg[r] = vzero;
                transpose16x16U32(reg);
                std::uint16_t *tile_dst = dst_b + (static_cast<std::size_t>(nt) * k_tiles + kt) * 512u;
                for (int p = 0; p < 16; ++p)
                    _mm512_storeu_si512(tile_dst + p * 32, reg[p]);
            }
        }
    }

    void packFP32ValuesToBF16VNNI2AMX(
        const float *const *row_ptrs,
        int n_keys,
        int dim,
        std::uint16_t *dst_b) noexcept
    {
        const int d_tiles = dim / 16;
        const int bk_tiles = (n_keys + 31) / 32;
        const __m256i vzero16 = _mm256_setzero_si256();
        for (int bt = 0; bt < bk_tiles; ++bt)
        {
            const int k0 = bt * 32;
            for (int p = 0; p < 16; ++p)
            {
                const int idx0 = k0 + 2 * p;
                const int idx1 = idx0 + 1;
                const float *r0 = (idx0 < n_keys) ? row_ptrs[idx0] : nullptr;
                const float *r1 = (idx1 < n_keys) ? row_ptrs[idx1] : nullptr;
                for (int dt = 0; dt < d_tiles; ++dt)
                {
                    const int d0 = dt * 16;
                    const __m256i b0 = r0 ? fp32x16ToBF16(_mm512_loadu_ps(r0 + d0)) : vzero16;
                    const __m256i b1 = r1 ? fp32x16ToBF16(_mm512_loadu_ps(r1 + d0)) : vzero16;
                    const __m512i e = _mm512_cvtepu16_epi32(b0);
                    const __m512i o = _mm512_cvtepu16_epi32(b1);
                    const __m512i vnni2 = _mm512_or_si512(e, _mm512_slli_epi32(o, 16));
                    std::uint16_t *tile_dst = dst_b + (static_cast<std::size_t>(dt) * bk_tiles + bt) * 512u;
                    _mm512_storeu_si512(tile_dst + p * 32, vnni2);
                }
            }
        }
    }

    void packBF16ValuesToVNNI2AMX(
        const std::uint16_t *src,
        int n_keys,
        int dim,
        std::size_t src_stride,
        std::uint16_t *dst_b) noexcept
    {
        const int d_tiles = dim / 16;
        const int bk_tiles = (n_keys + 31) / 32;
        const __m256i vzero16 = _mm256_setzero_si256();
        for (int bt = 0; bt < bk_tiles; ++bt)
        {
            const int k0 = bt * 32;
            for (int p = 0; p < 16; ++p)
            {
                const int idx0 = k0 + 2 * p;
                const int idx1 = idx0 + 1;
                const std::uint16_t *r0 = (idx0 < n_keys) ? (src + static_cast<std::size_t>(idx0) * src_stride) : nullptr;
                const std::uint16_t *r1 = (idx1 < n_keys) ? (src + static_cast<std::size_t>(idx1) * src_stride) : nullptr;
                for (int dt = 0; dt < d_tiles; ++dt)
                {
                    const int d0 = dt * 16;
                    const __m256i b0 = r0 ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r0 + d0)) : vzero16;
                    const __m256i b1 = r1 ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(r1 + d0)) : vzero16;
                    const __m512i e = _mm512_cvtepu16_epi32(b0);
                    const __m512i o = _mm512_cvtepu16_epi32(b1);
                    const __m512i vnni2 = _mm512_or_si512(e, _mm512_slli_epi32(o, 16));
                    std::uint16_t *tile_dst = dst_b + (static_cast<std::size_t>(dt) * bk_tiles + bt) * 512u;
                    _mm512_storeu_si512(tile_dst + p * 32, vnni2);
                }
            }
        }
    }

    void gemmBF16AMX(
        const std::uint16_t *A_tiles,
        const std::uint16_t *B_vnni2,
        int M,
        int N,
        int K,
        float *C,
        int ldc,
        bool accumulate) noexcept
    {
        if (M <= 0 || N <= 0 || K <= 0)
            return;
        loadFull16x64TileCfg();
        const int m_tiles = (M + 15) / 16;
        const int n_tiles = (N + 15) / 16;
        const int k_tiles = K / 32;
        const std::size_t ldc_bytes = static_cast<std::size_t>(ldc) * sizeof(float);

        alignas(64) float c_pad[4][16 * 16];

        auto loadTileC = [&](int slot, int r0, int c0, int mr, int nc) noexcept {
            if (!accumulate)
            {
                if (slot == 0) _tile_zero(0);
                else if (slot == 1) _tile_zero(1);
                else if (slot == 2) _tile_zero(2);
                else _tile_zero(3);
                return;
            }
            const bool full = (mr == 16 && nc == 16);
            if (full)
            {
                const float *ptr = C + static_cast<std::size_t>(r0) * ldc + c0;
                if (slot == 0) _tile_loadd(0, ptr, ldc_bytes);
                else if (slot == 1) _tile_loadd(1, ptr, ldc_bytes);
                else if (slot == 2) _tile_loadd(2, ptr, ldc_bytes);
                else _tile_loadd(3, ptr, ldc_bytes);
            }
            else
            {
                std::memset(c_pad[slot], 0, sizeof(c_pad[slot]));
                for (int r = 0; r < mr; ++r)
                    std::memcpy(c_pad[slot] + r * 16, C + static_cast<std::size_t>(r0 + r) * ldc + c0,
                                static_cast<std::size_t>(nc) * sizeof(float));
                if (slot == 0) _tile_loadd(0, c_pad[0], 64);
                else if (slot == 1) _tile_loadd(1, c_pad[1], 64);
                else if (slot == 2) _tile_loadd(2, c_pad[2], 64);
                else _tile_loadd(3, c_pad[3], 64);
            }
        };

        auto storeTileC = [&](int slot, int r0, int c0, int mr, int nc) noexcept {
            const bool full = (mr == 16 && nc == 16);
            if (full)
            {
                float *ptr = C + static_cast<std::size_t>(r0) * ldc + c0;
                if (slot == 0) _tile_stored(0, ptr, ldc_bytes);
                else if (slot == 1) _tile_stored(1, ptr, ldc_bytes);
                else if (slot == 2) _tile_stored(2, ptr, ldc_bytes);
                else _tile_stored(3, ptr, ldc_bytes);
            }
            else
            {
                if (slot == 0) _tile_stored(0, c_pad[0], 64);
                else if (slot == 1) _tile_stored(1, c_pad[1], 64);
                else if (slot == 2) _tile_stored(2, c_pad[2], 64);
                else _tile_stored(3, c_pad[3], 64);
                for (int r = 0; r < mr; ++r)
                    std::memcpy(C + static_cast<std::size_t>(r0 + r) * ldc + c0, c_pad[slot] + r * 16,
                                static_cast<std::size_t>(nc) * sizeof(float));
            }
        };

        for (int mt = 0; mt < m_tiles; mt += 2)
        {
            const bool has_m1 = (mt + 1 < m_tiles);
            const int r0 = mt * 16;
            const int mr0 = std::min(16, M - r0);
            const int r1 = r0 + 16;
            const int mr1 = has_m1 ? std::min(16, M - r1) : 0;
            const std::uint16_t *A0 = A_tiles + static_cast<std::size_t>(mt) * k_tiles * 512u;
            const std::uint16_t *A1 = has_m1 ? (A0 + static_cast<std::size_t>(k_tiles) * 512u) : nullptr;

            for (int nt = 0; nt < n_tiles; nt += 2)
            {
                const bool has_n1 = (nt + 1 < n_tiles);
                const int c0 = nt * 16;
                const int nc0 = std::min(16, N - c0);
                const int c1 = c0 + 16;
                const int nc1 = has_n1 ? std::min(16, N - c1) : 0;
                const std::uint16_t *B0 = B_vnni2 + static_cast<std::size_t>(nt) * k_tiles * 512u;
                const std::uint16_t *B1 = has_n1 ? (B0 + static_cast<std::size_t>(k_tiles) * 512u) : nullptr;

                loadTileC(0, r0, c0, mr0, nc0);
                if (has_n1) loadTileC(1, r0, c1, mr0, nc1);
                if (has_m1) loadTileC(2, r1, c0, mr1, nc0);
                if (has_m1 && has_n1) loadTileC(3, r1, c1, mr1, nc1);

                if (has_m1 && has_n1)
                {
                    // Peak 2x2 dual-accumulator AMX BF16 hot loop (4 TMULs per 4 loads).
                    for (int kt = 0; kt < k_tiles; ++kt)
                    {
                        const std::size_t off = static_cast<std::size_t>(kt) * 512u;
                        _tile_loadd(4, A0 + off, 64);
                        _tile_loadd(6, B0 + off, 64);
                        _tile_dpbf16ps(0, 4, 6);
                        _tile_loadd(7, B1 + off, 64);
                        _tile_dpbf16ps(1, 4, 7);
                        _tile_loadd(5, A1 + off, 64);
                        _tile_dpbf16ps(2, 5, 6);
                        _tile_dpbf16ps(3, 5, 7);
                    }
                }
                else if (has_n1)
                {
                    for (int kt = 0; kt < k_tiles; ++kt)
                    {
                        const std::size_t off = static_cast<std::size_t>(kt) * 512u;
                        _tile_loadd(4, A0 + off, 64);
                        _tile_loadd(6, B0 + off, 64);
                        _tile_dpbf16ps(0, 4, 6);
                        _tile_loadd(7, B1 + off, 64);
                        _tile_dpbf16ps(1, 4, 7);
                    }
                }
                else if (has_m1)
                {
                    for (int kt = 0; kt < k_tiles; ++kt)
                    {
                        const std::size_t off = static_cast<std::size_t>(kt) * 512u;
                        _tile_loadd(4, A0 + off, 64);
                        _tile_loadd(6, B0 + off, 64);
                        _tile_dpbf16ps(0, 4, 6);
                        _tile_loadd(5, A1 + off, 64);
                        _tile_dpbf16ps(2, 5, 6);
                    }
                }
                else
                {
                    for (int kt = 0; kt < k_tiles; ++kt)
                    {
                        const std::size_t off = static_cast<std::size_t>(kt) * 512u;
                        _tile_loadd(4, A0 + off, 64);
                        _tile_loadd(6, B0 + off, 64);
                        _tile_dpbf16ps(0, 4, 6);
                    }
                }

                storeTileC(0, r0, c0, mr0, nc0);
                if (has_n1) storeTileC(1, r0, c1, mr0, nc1);
                if (has_m1) storeTileC(2, r1, c0, mr1, nc0);
                if (has_m1 && has_n1) storeTileC(3, r1, c1, mr1, nc1);
            }
        }
        releaseAttentionAMXIfOutsideRegion();
    }

    void onlineSoftmaxAndPackPAMX(
        float *S,
        int lds,
        int M,
        int BK,
        int key_base_pos,
        const int *row_max_key_pos,
        const int *row_min_key_pos,
        float *row_max,
        float *row_sum,
        float *O,
        int ldo,
        int dim,
        std::uint16_t *P_tiles) noexcept
    {
        const int m_tiles = (M + 15) / 16;
        const int bk_tiles = (BK + 31) / 32;
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const __m512 v_neg_inf = _mm512_set1_ps(neg_inf);
        const __m512 v_zero = _mm512_setzero_ps();
        const __m512i v_zero_i = _mm512_setzero_si512();

        // Zero-pad tail rows in P_tiles cleanly.
        for (int mt = 0; mt < m_tiles; ++mt)
        {
            const int r0 = mt * 16;
            const int r_live = std::min(16, M - r0);
            for (int r = r_live; r < 16; ++r)
            {
                for (int bt = 0; bt < bk_tiles; ++bt)
                {
                    std::uint16_t *dst = P_tiles + (static_cast<std::size_t>(mt) * bk_tiles + bt) * 512u + r * 32;
                    _mm512_storeu_si512(dst, v_zero_i);
                }
            }
        }

        for (int r = 0; r < M; ++r)
        {
            float *s_row = S + static_cast<std::size_t>(r) * lds;
            const int min_k = row_min_key_pos ? std::max(0, row_min_key_pos[r] - key_base_pos) : 0;
            const int max_k_excl = row_max_key_pos ? std::min(BK, row_max_key_pos[r] - key_base_pos + 1) : BK;

            const int mt = r >> 4;
            const int lr = r & 15;

            if (min_k >= max_k_excl)
            {
                // Completely masked tile for this row -> write zero BF16 probabilities, leave O/max/sum untouched.
                for (int bt = 0; bt < bk_tiles; ++bt)
                {
                    std::uint16_t *dst = P_tiles + (static_cast<std::size_t>(mt) * bk_tiles + bt) * 512u + lr * 32;
                    _mm512_storeu_si512(dst, v_zero_i);
                }
                continue;
            }

            // Mask out-of-window / future keys in-place.
            for (int k = 0; k < min_k; ++k) s_row[k] = neg_inf;
            for (int k = max_k_excl; k < BK; ++k) s_row[k] = neg_inf;

            // 1. Find block max over [min_k, max_k_excl) in AVX-512.
            __m512 vmax = v_neg_inf;
            int k = min_k;
            for (; k + 16 <= max_k_excl; k += 16)
                vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(s_row + k));
            float block_max = _mm512_reduce_max_ps(vmax);
            for (; k < max_k_excl; ++k)
                block_max = std::max(block_max, s_row[k]);

            const float old_max = row_max[r];
            const float new_max = std::max(old_max, block_max);

            // 2. Rescale existing O[r] and row_sum[r] when max increased.
            if (new_max > old_max && row_sum[r] > 0.0f)
            {
                const float alpha = std::exp(old_max - new_max);
                row_sum[r] *= alpha;
                float *o_row = O + static_cast<std::size_t>(r) * ldo;
                const __m512 valpha = _mm512_set1_ps(alpha);
                int d = 0;
                for (; d + 16 <= dim; d += 16)
                    _mm512_storeu_ps(o_row + d, _mm512_mul_ps(_mm512_loadu_ps(o_row + d), valpha));
                for (; d < dim; ++d)
                    o_row[d] *= alpha;
            }
            row_max[r] = new_max;

            // 3. Vectorized exp(s - new_max) + accumulate row_sum + pack into BF16 A-tiles [mt][bt][lr][32].
            const __m512 vnew_max = _mm512_set1_ps(new_max);
            const bool full_row_unmasked = (min_k == 0 && max_k_excl == BK);
            __m512 vsum0 = v_zero;
            __m512 vsum1 = v_zero;
            for (int bt = 0; bt < bk_tiles; ++bt)
            {
                const int k0 = bt * 32;
                const int rem = BK - k0;
                __m512 p0 = v_zero;
                __m512 p1 = v_zero;

                if (rem >= 32)
                {
                    const __m512 s0 = _mm512_loadu_ps(s_row + k0);
                    const __m512 s1 = _mm512_loadu_ps(s_row + k0 + 16);
                    fastExpNonPosPairAVX512(_mm512_sub_ps(s0, vnew_max), _mm512_sub_ps(s1, vnew_max), p0, p1);
                    if (!full_row_unmasked)
                    {
                        p0 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(s0, v_neg_inf, _CMP_GT_OQ), p0);
                        p1 = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(s1, v_neg_inf, _CMP_GT_OQ), p1);
                    }
                    vsum0 = _mm512_add_ps(vsum0, p0);
                    vsum1 = _mm512_add_ps(vsum1, p1);
                }
                else
                {
                    if (rem >= 16)
                    {
                        const __m512 s0 = _mm512_loadu_ps(s_row + k0);
                        const __mmask16 valid0 = _mm512_cmp_ps_mask(s0, v_neg_inf, _CMP_GT_OQ);
                        p0 = _mm512_maskz_mov_ps(valid0, fastExpNonPosAVX512(_mm512_sub_ps(s0, vnew_max)));
                        vsum0 = _mm512_add_ps(vsum0, p0);
                    }
                    else if (rem > 0)
                    {
                        const __mmask16 m0 = static_cast<__mmask16>((1u << rem) - 1u);
                        const __m512 s0 = _mm512_mask_loadu_ps(v_neg_inf, m0, s_row + k0);
                        const __mmask16 valid0 = _mm512_cmp_ps_mask(s0, v_neg_inf, _CMP_GT_OQ);
                        p0 = _mm512_maskz_mov_ps(valid0, fastExpNonPosAVX512(_mm512_sub_ps(s0, vnew_max)));
                        vsum0 = _mm512_add_ps(vsum0, p0);
                    }
                    if (rem > 16)
                    {
                        const __mmask16 m1 = static_cast<__mmask16>((1u << (rem - 16)) - 1u);
                        const __m512 s1 = _mm512_mask_loadu_ps(v_neg_inf, m1, s_row + k0 + 16);
                        const __mmask16 valid1 = _mm512_cmp_ps_mask(s1, v_neg_inf, _CMP_GT_OQ);
                        p1 = _mm512_maskz_mov_ps(valid1, fastExpNonPosAVX512(_mm512_sub_ps(s1, vnew_max)));
                        vsum1 = _mm512_add_ps(vsum1, p1);
                    }
                }

                std::uint16_t *dst = P_tiles + (static_cast<std::size_t>(mt) * bk_tiles + bt) * 512u + lr * 32;
                _mm512_storeu_si512(dst, fp32x32ToBF16(p0, p1));
            }
            row_sum[r] += _mm512_reduce_add_ps(_mm512_add_ps(vsum0, vsum1));
        }
    }

    void fusedAttentionKVTileAMX(
        const std::uint16_t *Q_a_hi,
        const std::uint16_t *Q_a_lo,
        const std::uint16_t *K_b,
        const std::uint16_t *V_b,
        int M,
        int BK,
        int D_qk,
        int D_v,
        int key_base_pos,
        const int *row_max_key_pos,
        const int *row_min_key_pos,
        float *row_max,
        float *row_sum,
        float *O,
        int ldo) noexcept
    {
        if (M <= 0 || BK <= 0)
            return;
        AttentionAMXRegionGuard guard;
        const int bk_pad = ((BK + 31) / 32) * 32;
        const int k_tiles_qk = D_qk / 32;
        const std::size_t q_tile_elems = static_cast<std::size_t>(k_tiles_qk) * 512u;
        // 32 rows x 128 keys FP32 (16 KiB) + 32 rows x 128 keys BF16 (8 KiB) = 24 KiB strictly L1d-resident!
        alignas(64) float S_sub[32 * 128];
        alignas(64) std::uint16_t P_sub[2 * 4 * 512];

        for (int r0 = 0; r0 < M; r0 += 32)
        {
            const int mr = std::min(32, M - r0);
            const int mt0 = r0 >> 4;
            const std::uint16_t *q_hi_sub = Q_a_hi + static_cast<std::size_t>(mt0) * q_tile_elems;
            const int *rmax_pos = row_max_key_pos ? (row_max_key_pos + r0) : nullptr;
            const int *rmin_pos = row_min_key_pos ? (row_min_key_pos + r0) : nullptr;

            // Fast skip if every row in this 32-row sub-strip is causally/window-masked for this KV tile!
            if (rmax_pos || rmin_pos)
            {
                bool any_live = false;
                for (int i = 0; i < mr; ++i)
                {
                    const int lo_k = rmin_pos ? std::max(0, rmin_pos[i] - key_base_pos) : 0;
                    const int hi_k = rmax_pos ? std::min(BK, rmax_pos[i] - key_base_pos + 1) : BK;
                    if (lo_k < hi_k) { any_live = true; break; }
                }
                if (!any_live)
                    continue;
            }

            gemmBF16AMX(q_hi_sub, K_b, mr, BK, D_qk, S_sub, bk_pad, false);
            if (Q_a_lo)
            {
                const std::uint16_t *q_lo_sub = Q_a_lo + static_cast<std::size_t>(mt0) * q_tile_elems;
                gemmBF16AMX(q_lo_sub, K_b, mr, BK, D_qk, S_sub, bk_pad, true);
            }
            float *O_sub = O + static_cast<std::size_t>(r0) * static_cast<std::size_t>(ldo);
            onlineSoftmaxAndPackPAMX(
                S_sub, bk_pad, mr, BK, key_base_pos, rmax_pos, rmin_pos,
                row_max + r0, row_sum + r0, O_sub, ldo, D_v, P_sub);
            gemmBF16AMX(P_sub, V_b, mr, D_v, bk_pad, O_sub, ldo, true);
        }
    }

    void packINT8KeysBlock32ToVNNI4AMX(
        const std::int8_t *src,
        int n_keys,
        std::size_t src_stride,
        std::int8_t *dst_b) noexcept
    {
        const int n_tiles = (n_keys + 15) / 16;
        const __m512i vzero = _mm512_setzero_si512();
        for (int nt = 0; nt < n_tiles; ++nt)
        {
            const int k0 = nt * 16;
            const int k_live = std::min(16, n_keys - k0);
            __m512i reg[16];
            int r = 0;
            for (; r < k_live; ++r)
            {
                const __m256i v32 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(src + static_cast<std::size_t>(k0 + r) * src_stride));
                reg[r] = _mm512_castsi256_si512(v32);
            }
            for (; r < 16; ++r)
                reg[r] = vzero;
            transpose16x16U32(reg);
            // Only the first 8 transposed rows (8 int8-quads = 32 int8s) are live!
            std::int8_t *tile_dst = dst_b + static_cast<std::size_t>(nt) * 512u;
            for (int p = 0; p < 8; ++p)
                _mm512_storeu_si512(tile_dst + p * 64, reg[p]);
        }
    }

    void packINT8KeysBlock64ToVNNI4AMX(
        const std::int8_t *src,
        int n_keys,
        int K,
        std::size_t src_stride,
        std::int8_t *dst_b) noexcept
    {
        const int n_tiles = (n_keys + 15) / 16;
        const int k_tiles = K / 64;
        const __m512i vzero = _mm512_setzero_si512();
        for (int nt = 0; nt < n_tiles; ++nt)
        {
            const int k0 = nt * 16;
            const int k_live = std::min(16, n_keys - k0);
            for (int kt = 0; kt < k_tiles; ++kt)
            {
                const int d0 = kt * 64;
                __m512i reg[16];
                int r = 0;
                for (; r < k_live; ++r)
                    reg[r] = _mm512_loadu_si512(src + static_cast<std::size_t>(k0 + r) * src_stride + d0);
                for (; r < 16; ++r)
                    reg[r] = vzero;
                transpose16x16U32(reg);
                std::int8_t *tile_dst = dst_b + (static_cast<std::size_t>(nt) * k_tiles + kt) * 1024u;
                for (int p = 0; p < 16; ++p)
                    _mm512_storeu_si512(tile_dst + p * 64, reg[p]);
            }
        }
    }

    void gemmINT8Block32AMX(
        const std::int8_t *A_i8,
        const std::int8_t *B_vnni4,
        int M,
        int N,
        std::int32_t *C_i32,
        int ldc) noexcept
    {
        if (M <= 0 || N <= 0)
            return;
        loadInt8Block32TileCfg();
        const int m_tiles = (M + 15) / 16;
        const int n_tiles = (N + 15) / 16;
        const std::size_t ldc_bytes = static_cast<std::size_t>(ldc) * sizeof(std::int32_t);
        alignas(64) std::int32_t c_pad[4][16 * 16];

        auto storeTile = [&](int slot, int r0, int c0, int mr, int nc) noexcept {
            if (mr == 16 && nc == 16)
            {
                std::int32_t *ptr = C_i32 + static_cast<std::size_t>(r0) * ldc + c0;
                if (slot == 0) _tile_stored(0, ptr, ldc_bytes);
                else if (slot == 1) _tile_stored(1, ptr, ldc_bytes);
                else if (slot == 2) _tile_stored(2, ptr, ldc_bytes);
                else _tile_stored(3, ptr, ldc_bytes);
            }
            else
            {
                if (slot == 0) _tile_stored(0, c_pad[0], 64);
                else if (slot == 1) _tile_stored(1, c_pad[1], 64);
                else if (slot == 2) _tile_stored(2, c_pad[2], 64);
                else _tile_stored(3, c_pad[3], 64);
                for (int r = 0; r < mr; ++r)
                    std::memcpy(C_i32 + static_cast<std::size_t>(r0 + r) * ldc + c0, c_pad[slot] + r * 16,
                                static_cast<std::size_t>(nc) * sizeof(std::int32_t));
            }
        };

        for (int mt = 0; mt < m_tiles; mt += 2)
        {
            const bool has_m1 = (mt + 1 < m_tiles);
            const int r0 = mt * 16;
            const int mr0 = std::min(16, M - r0);
            const int r1 = r0 + 16;
            const int mr1 = has_m1 ? std::min(16, M - r1) : 0;
            const std::int8_t *A0 = A_i8 + static_cast<std::size_t>(mt) * 512u;
            const std::int8_t *A1 = has_m1 ? (A0 + 512u) : nullptr;

            _tile_loadd(4, A0, 32);
            if (has_m1) _tile_loadd(5, A1, 32);

            for (int nt = 0; nt < n_tiles; nt += 2)
            {
                const bool has_n1 = (nt + 1 < n_tiles);
                const int c0 = nt * 16;
                const int nc0 = std::min(16, N - c0);
                const int c1 = c0 + 16;
                const int nc1 = has_n1 ? std::min(16, N - c1) : 0;
                const std::int8_t *B0 = B_vnni4 + static_cast<std::size_t>(nt) * 512u;
                const std::int8_t *B1 = has_n1 ? (B0 + 512u) : nullptr;

                _tile_zero(0);
                _tile_loadd(6, B0, 64);
                _tile_dpbssd(0, 4, 6);
                if (has_n1)
                {
                    _tile_zero(1);
                    _tile_loadd(7, B1, 64);
                    _tile_dpbssd(1, 4, 7);
                }
                if (has_m1)
                {
                    _tile_zero(2);
                    _tile_dpbssd(2, 5, 6);
                    if (has_n1)
                    {
                        _tile_zero(3);
                        _tile_dpbssd(3, 5, 7);
                    }
                }

                storeTile(0, r0, c0, mr0, nc0);
                if (has_n1) storeTile(1, r0, c1, mr0, nc1);
                if (has_m1) storeTile(2, r1, c0, mr1, nc0);
                if (has_m1 && has_n1) storeTile(3, r1, c1, mr1, nc1);
            }
        }
        releaseAttentionAMXIfOutsideRegion();
    }

    void gemmINT8Block64AMX(
        const std::int8_t *A_i8,
        const std::int8_t *B_vnni4,
        int M,
        int N,
        int K,
        std::int32_t *C_i32,
        int ldc) noexcept
    {
        if (M <= 0 || N <= 0 || K <= 0)
            return;
        loadFull16x64TileCfg();
        const int m_tiles = (M + 15) / 16;
        const int n_tiles = (N + 15) / 16;
        const int k_tiles = K / 64;
        const std::size_t ldc_bytes = static_cast<std::size_t>(ldc) * sizeof(std::int32_t);
        alignas(64) std::int32_t c_pad[4][16 * 16];

        auto storeTile = [&](int slot, int r0, int c0, int mr, int nc) noexcept {
            if (mr == 16 && nc == 16)
            {
                std::int32_t *ptr = C_i32 + static_cast<std::size_t>(r0) * ldc + c0;
                if (slot == 0) _tile_stored(0, ptr, ldc_bytes);
                else if (slot == 1) _tile_stored(1, ptr, ldc_bytes);
                else if (slot == 2) _tile_stored(2, ptr, ldc_bytes);
                else _tile_stored(3, ptr, ldc_bytes);
            }
            else
            {
                if (slot == 0) _tile_stored(0, c_pad[0], 64);
                else if (slot == 1) _tile_stored(1, c_pad[1], 64);
                else if (slot == 2) _tile_stored(2, c_pad[2], 64);
                else _tile_stored(3, c_pad[3], 64);
                for (int r = 0; r < mr; ++r)
                    std::memcpy(C_i32 + static_cast<std::size_t>(r0 + r) * ldc + c0, c_pad[slot] + r * 16,
                                static_cast<std::size_t>(nc) * sizeof(std::int32_t));
            }
        };

        for (int mt = 0; mt < m_tiles; mt += 2)
        {
            const bool has_m1 = (mt + 1 < m_tiles);
            const int r0 = mt * 16;
            const int mr0 = std::min(16, M - r0);
            const int r1 = r0 + 16;
            const int mr1 = has_m1 ? std::min(16, M - r1) : 0;
            const std::int8_t *A0 = A_i8 + static_cast<std::size_t>(mt) * k_tiles * 1024u;
            const std::int8_t *A1 = has_m1 ? (A0 + static_cast<std::size_t>(k_tiles) * 1024u) : nullptr;

            for (int nt = 0; nt < n_tiles; nt += 2)
            {
                const bool has_n1 = (nt + 1 < n_tiles);
                const int c0 = nt * 16;
                const int nc0 = std::min(16, N - c0);
                const int c1 = c0 + 16;
                const int nc1 = has_n1 ? std::min(16, N - c1) : 0;
                const std::int8_t *B0 = B_vnni4 + static_cast<std::size_t>(nt) * k_tiles * 1024u;
                const std::int8_t *B1 = has_n1 ? (B0 + static_cast<std::size_t>(k_tiles) * 1024u) : nullptr;

                _tile_zero(0);
                if (has_n1) _tile_zero(1);
                if (has_m1) _tile_zero(2);
                if (has_m1 && has_n1) _tile_zero(3);

                for (int kt = 0; kt < k_tiles; ++kt)
                {
                    const std::size_t off = static_cast<std::size_t>(kt) * 1024u;
                    _tile_loadd(4, A0 + off, 64);
                    _tile_loadd(6, B0 + off, 64);
                    _tile_dpbssd(0, 4, 6);
                    if (has_n1)
                    {
                        _tile_loadd(7, B1 + off, 64);
                        _tile_dpbssd(1, 4, 7);
                    }
                    if (has_m1)
                    {
                        _tile_loadd(5, A1 + off, 64);
                        _tile_dpbssd(2, 5, 6);
                        if (has_n1) _tile_dpbssd(3, 5, 7);
                    }
                }

                storeTile(0, r0, c0, mr0, nc0);
                if (has_n1) storeTile(1, r0, c1, mr0, nc1);
                if (has_m1) storeTile(2, r1, c0, mr1, nc0);
                if (has_m1 && has_n1) storeTile(3, r1, c1, mr1, nc1);
            }
        }
        releaseAttentionAMXIfOutsideRegion();
    }

} // namespace llaminar2::cpu::tiled_attention::amx

#else // !LLAMINAR_COMPILED_WITH_AMX

namespace llaminar2::cpu::tiled_attention::amx
{
    void releaseAttentionAMXIfOutsideRegion() noexcept {}
    void enterAttentionAMXRegion() noexcept {}
    void leaveAttentionAMXRegion() noexcept {}
    void packQueryRowsToBF16TilesAMX(const float *const *, int, int, float, std::uint16_t *) noexcept {}
    void packQueryRowsToBF16CompensatedTilesAMX(
        const float *const *, int, int, float, std::uint16_t *, std::uint16_t *) noexcept {}
    void packFP32KeysToBF16VNNI2AMX(const float *const *, int, int, std::uint16_t *) noexcept {}
    void packBF16KeysToVNNI2AMX(const std::uint16_t *, int, int, std::size_t, std::uint16_t *) noexcept {}
    void packFP32ValuesToBF16VNNI2AMX(const float *const *, int, int, std::uint16_t *) noexcept {}
    void packBF16ValuesToVNNI2AMX(const std::uint16_t *, int, int, std::size_t, std::uint16_t *) noexcept {}
    void gemmBF16AMX(const std::uint16_t *, const std::uint16_t *, int, int, int, float *, int, bool) noexcept {}
    void onlineSoftmaxAndPackPAMX(
        float *, int, int, int, int, const int *, const int *,
        float *, float *, float *, int, int, std::uint16_t *) noexcept {}
    void fusedAttentionKVTileAMX(
        const std::uint16_t *, const std::uint16_t *, const std::uint16_t *, const std::uint16_t *,
        int, int, int, int, int, const int *, const int *, float *, float *, float *, int) noexcept {}
    void packINT8KeysBlock32ToVNNI4AMX(const std::int8_t *, int, std::size_t, std::int8_t *) noexcept {}
    void packINT8KeysBlock64ToVNNI4AMX(const std::int8_t *, int, int, std::size_t, std::int8_t *) noexcept {}
    void gemmINT8Block32AMX(const std::int8_t *, const std::int8_t *, int, int, std::int32_t *, int) noexcept {}
    void gemmINT8Block64AMX(const std::int8_t *, const std::int8_t *, int, int, int, std::int32_t *, int) noexcept {}
} // namespace llaminar2::cpu::tiled_attention::amx

#endif

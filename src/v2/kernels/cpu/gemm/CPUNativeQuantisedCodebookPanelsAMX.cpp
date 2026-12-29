/**
 * @file CPUNativeQuantisedCodebookPanelsAMX.cpp
 * @brief Runtime cache-adaptive 0-ULP Intel AMX-INT8 (`_tile_dpbssd`) codebook panel kernels
 *        for all 23 NativeQuantised codebooks across Prefill and Dynamic MTP.
 *
 * AMX v2 architecture:
 * - Strictly compiled with AMX instructions ONLY under `#if LLAMINAR_COMPILED_WITH_AMX`
 *   (no `__attribute__((target(...)))`, zero AMX leakage into non-AMX builds).
 * - Runtime L1d / L2 / L3 cache-adaptive tiling via `computeAMXCacheTilingPlan(detectedCacheSizesAMX(), ...)`.
 * - Persistent worker-scoped `ldtilecfg` caching & deferred `_tile_release()` via
 *   `AMXWorkerRegionGuard` (eliminating per-chunk AMX INIT/ACTIVE transitions across MoE/GEMM chunks).
 * - Zero-spill ZMM-pinned consumer: `FixedM = 16` unrolls `fp[0..15]` strictly into `zmm16..zmm31`
 *   with `k_burst = 2` (`2 KiB c_buf`), and `FixedM = 0` uses `r`-outer `u`-inner accumulation.
 * - 1-`z` stack-resident `SingleZPanelAMX` / `DualZPanelAMX` (`4.5–6.5 KiB` active L1d working set,
 *   zero TLS overhead, zero 8 KiB L1d set aliasing) amortized over L2-bounded `outer_band_rows` (up to 256).
 * - Zero-copy `Q8_Direct` streams full K-partitions straight through ZMM16..31 with zero intermediate
 *   `out_buf` reloads and optional pre-packed `PrepackedAMXInputView` (zero per-chunk `a_slice` copies).
 * - 0-ULP bit-exact parity under both `BackendNative` and `GPUAlignedExpert`.
 */

#include "CPUNativeQuantisedCodebookPanelsAMX.h"

#if LLAMINAR_COMPILED_WITH_AMX

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <vector>

#include "CPUNativeAVX2Gemv.h"
#include "CPUNativeQuantisedCodedMetadata.h"
#include "CPUNativeQuantisedContributionContract.h"
#include "CPUNativeQuantisedFP16.h"
#include "CPUNativeQuantisedGemv.h"
#include "CPUNativeQuantisedMultiScaleKernels.h"
#include "CPUNativeQuantisedQ5X86Kernels.h"
#include "CPUNativeQuantisedQ6Kernels.h"

namespace llaminar2::cpu::native_quantised::codebook_panels_amx
{
    namespace
    {
#if defined(__GNUC__) && !defined(__clang__)
#define LLAMINAR_AMX_EXACT_NOINLINE \
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#define LLAMINAR_AMX_EXACT_INLINE \
    inline __attribute__((always_inline, optimize("fp-contract=off", "no-associative-math")))
#else
#define LLAMINAR_AMX_EXACT_NOINLINE __attribute__((noinline))
#define LLAMINAR_AMX_EXACT_INLINE inline __attribute__((always_inline))
#endif

        enum class PanelAccumModeAMX : uint8_t
        {
            Write,
            Accumulate,
            FoldOrdered,
        };

        struct alignas(64) AlignedPanelChunkRowAMX
        {
            float v[kPanelChunkColsAMX];
        };

        /** @brief Architectural 64-byte Intel AMX tile configuration image (`ldtilecfg`). */
        struct alignas(64) AMXTileCfg
        {
            uint8_t palette_id;
            uint8_t start_row;
            uint8_t reserved_0[14];
            uint16_t colsb[16];
            uint8_t rows[16];
        };
        static_assert(sizeof(AMXTileCfg) == 64);

        enum class AMXCfgKind : uint8_t
        {
            None = 0,
            SingleScale = 1,
            DualScale = 2,
        };

        struct ThreadAMXTileState
        {
            int region_depth = 0;
            AMXCfgKind active_kind = AMXCfgKind::None;
            uint8_t active_rows = 0;
        };

        inline ThreadAMXTileState &threadAMXState() noexcept
        {
            thread_local ThreadAMXTileState st{};
            return st;
        }

        /** @brief Configure TMUL tiles only when `(kind, mr)` differs from the thread's live config. */
        inline void ensureAMXTileConfig(AMXCfgKind kind, int m_tile) noexcept
        {
            auto &st = threadAMXState();
            const uint8_t mr = static_cast<uint8_t>(std::clamp(m_tile, 1, 16));
            if (st.active_kind == kind && st.active_rows == mr)
                return;

            AMXTileCfg cfg{};
            cfg.palette_id = 1u;
            for (int t = 0; t < 4; ++t)
            {
                cfg.rows[t] = mr;
                cfg.colsb[t] = 64u;
            }
            if (kind == AMXCfgKind::SingleScale)
            {
                cfg.rows[4] = mr;
                cfg.colsb[4] = 32u;
                cfg.rows[6] = mr;
                cfg.colsb[6] = 32u;
                cfg.rows[5] = 8u;
                cfg.colsb[5] = 64u;
                cfg.rows[7] = 8u;
                cfg.colsb[7] = 64u;
            }
            else
            {
                cfg.rows[4] = mr;
                cfg.colsb[4] = 16u;
                cfg.rows[5] = mr;
                cfg.colsb[5] = 16u;
                cfg.rows[6] = 4u;
                cfg.colsb[6] = 64u;
                cfg.rows[7] = 4u;
                cfg.colsb[7] = 64u;
            }
            _tile_loadconfig(&cfg);
            st.active_kind = kind;
            st.active_rows = mr;
        }

        /** @brief RAII guard releasing AMX state on standalone calls while caching inside worker regions. */
        struct AMXTileScope
        {
            bool standalone = false;

            explicit AMXTileScope(AMXCfgKind kind, int m_tile) noexcept
            {
                standalone = (threadAMXState().region_depth == 0);
                if (m_tile > 0)
                    ensureAMXTileConfig(kind, m_tile);
            }

            ~AMXTileScope() noexcept
            {
                if (standalone)
                {
                    auto &st = threadAMXState();
                    if (st.active_kind != AMXCfgKind::None)
                    {
                        _tile_release();
                        st.active_kind = AMXCfgKind::None;
                        st.active_rows = 0;
                    }
                }
            }

            int configuredRows() const noexcept
            {
                return static_cast<int>(threadAMXState().active_rows);
            }
        };

        [[nodiscard]] inline int activeZSubchunks(int cols) noexcept
        {
            return std::clamp((cols + 15) >> 4, 1, 4);
        }

        // =====================================================================
        // Compact Stack-Resident Panel Views (0 Dead Padding Across Any Depth)
        // =====================================================================

        struct SingleZPanelViewAMX
        {
            int8_t (*q)[8][64] = nullptr; ///< [len][8][64 signed int8]
            float (*scale)[16] = nullptr; ///< [len][16 FP32 scales]
            float (*min)[16] = nullptr;   ///< [len][16 FP32 mins when HasMin, else nullptr]
        };

        [[nodiscard]] inline SingleZPanelViewAMX makeCompactSingleZPanelView(
            uint8_t *raw_64b_aligned,
            int len,
            bool has_min) noexcept
        {
            const size_t n = static_cast<size_t>(std::max(1, len));
            return SingleZPanelViewAMX{
                reinterpret_cast<int8_t (*)[8][64]>(raw_64b_aligned),
                reinterpret_cast<float (*)[16]>(raw_64b_aligned + n * 512u),
                has_min ? reinterpret_cast<float (*)[16]>(raw_64b_aligned + n * 576u) : nullptr,
            };
        }

        struct alignas(64) DualZPanelAMX
        {
            alignas(64) int8_t q[kMaxPanelDepthAMX][8][64];       ///< [bi][0..3=lo, 4..7=hi][64 signed int8]
            alignas(64) float scale_low[kMaxPanelDepthAMX][16];   ///< [bi][16 FP32 low-half scales]
            alignas(64) float scale_high[kMaxPanelDepthAMX][16];  ///< [bi][16 FP32 high-half scales]
            alignas(64) float extra0[kMaxPanelDepthAMX][16];      ///< Q2_K emin_low OR IQ1_M raw sign words
            alignas(64) float extra1[kMaxPanelDepthAMX][16];      ///< Q2_K emin_high
        };

        /** @brief Scratch storage for one band's K-slice activations (reused across all 4 z). */
        struct BandASliceScratch
        {
            std::vector<int8_t> a_q8;     ///< [num_tiles * len * 512], 64B-aligned via offset 0 (reserve/resize)
            std::vector<float> sa;        ///< [num_tiles * len * 16]
            std::vector<float> sum_f;     ///< [num_tiles * len * 16]
            std::vector<float> sum_sa;    ///< [num_tiles * len * 16]
            std::vector<int32_t> sum0;    ///< [num_tiles * len * 16] (Q2_K only)
            std::vector<int32_t> sum1;    ///< [num_tiles * len * 16] (Q2_K only)
            std::vector<std::array<int, 4>> qsums; ///< [num_tiles * len * 16] (IQ1_M only)

            void ensure(int num_tiles, int len, bool need_q2k, bool need_iq1m)
            {
                const size_t nblk = static_cast<size_t>(num_tiles) * static_cast<size_t>(len);
                if (a_q8.size() < nblk * 512u) a_q8.resize(nblk * 512u);
                if (sa.size() < nblk * 16u) sa.resize(nblk * 16u);
                if (sum_f.size() < nblk * 16u) sum_f.resize(nblk * 16u);
                if (sum_sa.size() < nblk * 16u) sum_sa.resize(nblk * 16u);
                if (need_q2k)
                {
                    if (sum0.size() < nblk * 16u) sum0.resize(nblk * 16u);
                    if (sum1.size() < nblk * 16u) sum1.resize(nblk * 16u);
                }
                if (need_iq1m)
                {
                    if (qsums.size() < nblk * 16u) qsums.resize(nblk * 16u);
                }
            }
        };

        /** @brief Pack `[0, band_rows)` for K-slice `[kb_begin, kb_begin + len)` once across all z. */
        template <bool NeedSum, bool NeedQ2K, bool NeedIQ1M>
        inline void packBandASliceAMX(
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs,
            int band_rows,
            int tile_rows_pad,
            int kb_begin,
            int len,
            BandASliceScratch &sc) noexcept
        {
            const int num_tiles = (band_rows + 15) >> 4;
            sc.ensure(num_tiles, len, NeedQ2K, NeedIQ1M);
            const __m256i zero = _mm256_setzero_si256();

            for (int t = 0; t < num_tiles; ++t)
            {
                const int r0 = t * 16;
                const int m_tile = std::min(16, band_rows - r0);
                const size_t tile_blk_off = static_cast<size_t>(t) * static_cast<size_t>(len);
                int8_t *const dst_a = sc.a_q8.data() + tile_blk_off * 512u;
                float *const dst_sa = sc.sa.data() + tile_blk_off * 16u;
                float *const dst_sf = sc.sum_f.data() + tile_blk_off * 16u;
                float *const dst_ssa = sc.sum_sa.data() + tile_blk_off * 16u;
                int32_t *const dst_s0 = NeedQ2K ? (sc.sum0.data() + tile_blk_off * 16u) : nullptr;
                int32_t *const dst_s1 = NeedQ2K ? (sc.sum1.data() + tile_blk_off * 16u) : nullptr;
                std::array<int, 4> *const dst_qs = NeedIQ1M ? (sc.qsums.data() + tile_blk_off * 16u) : nullptr;

                for (int bi = 0; bi < len; ++bi)
                {
                    const size_t base_idx = static_cast<size_t>(bi) * 16u;
                    for (int r = 0; r < m_tile; ++r)
                    {
                        const Q8_1Block &ab = row_ptrs[r0 + r][kb_begin + bi];
                        const size_t idx = base_idx + static_cast<size_t>(r);
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i *>(dst_a + idx * 32u),
                            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ab.qs)));
                        const float sa_val = scale_ptrs ? scale_ptrs[r0 + r][kb_begin + bi]
                                                        : nativeQuantisedFP16ScaleToFP32(ab.d);
                        dst_sa[idx] = sa_val;
                        if constexpr (NeedSum)
                        {
                            const float sf = static_cast<float>(ab.sum_qs);
                            dst_sf[idx] = sf;
                            dst_ssa[idx] = sf * sa_val;
                        }
                        if constexpr (NeedQ2K)
                        {
                            const int s0 = low_sum_ptrs ? static_cast<int>(low_sum_ptrs[r0 + r][kb_begin + bi])
                                                        : q6k_detail::activationLowHalfSum(ab);
                            dst_s0[idx] = s0;
                            dst_s1[idx] = static_cast<int>(ab.sum_qs) - s0;
                        }
                        if constexpr (NeedIQ1M)
                        {
                            dst_qs[idx] = activationQuarterSums(ab.qs);
                        }
                    }
                    for (int r = m_tile; r < 16; ++r)
                    {
                        const size_t idx = base_idx + static_cast<size_t>(r);
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_a + idx * 32u), zero);
                        dst_sa[idx] = 0.0f;
                        if constexpr (NeedSum)
                        {
                            dst_sf[idx] = 0.0f;
                            dst_ssa[idx] = 0.0f;
                        }
                        if constexpr (NeedQ2K)
                        {
                            dst_s0[idx] = 0;
                            dst_s1[idx] = 0;
                        }
                        if constexpr (NeedIQ1M)
                        {
                            dst_qs[idx] = {0, 0, 0, 0};
                        }
                    }
                }
                (void)tile_rows_pad;
            }
        }

        // =====================================================================
        // Single-Scale Weight Packers: 1-Pass All-z (M<=24) & Quarter-Major (M>24)
        // =====================================================================

        template <PanelCodebookKindAMX Kind, bool SingleZ>
        LLAMINAR_AMX_EXACT_NOINLINE void packSingleScalePanelRangeAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int z_begin,
            int z_end,
            int kb_begin,
            int kb_end,
            int prefetch_blocks,
            SingleZPanelViewAMX *panels) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            using Ops = multi_scale::SIMD<16>;
            using I = typename Ops::I;
            using L = coded_metadata::Lanes<Ops>;

            const int z_hi = SingleZ ? (z_begin + 1) : z_end;
            auto dst_panel = [&](int z) noexcept -> SingleZPanelViewAMX & {
                return SingleZ ? panels[0] : panels[z];
            };

            if constexpr (Kind == PanelCodebookKindAMX::Q4_0 ||
                          Kind == PanelCodebookKindAMX::Q4_1 ||
                          Kind == PanelCodebookKindAMX::IQ4_NL ||
                          Kind == PanelCodebookKindAMX::Q5_0 ||
                          Kind == PanelCodebookKindAMX::Q5_1 ||
                          Kind == PanelCodebookKindAMX::Q2_0 ||
                          Kind == PanelCodebookKindAMX::MXFP4)
            {
                const __m512i mask_0F = _mm512_set1_epi8(0x0F);
                const __m512i sub_8 = _mm512_set1_epi8(8);
                const __m512i sub_16 = _mm512_set1_epi8(16);
                const __m512i sub_1 = _mm512_set1_epi8(1);
                const __m512i iq4_lut = _mm512_broadcast_i32x4(_mm_load_si128(
                    reinterpret_cast<const __m128i *>(avx2_luts::IQ4_NL_DECODE_LUT)));
                const __m512i mxfp4_lut = _mm512_broadcast_i32x4(_mm_load_si128(
                    reinterpret_cast<const __m128i *>(MXFP4_DECODE_LUT)));

                const uint8_t *const base = packed.interleavedBase();
                const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
                const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
                const size_t data_off = static_cast<size_t>(packed.data_stride);
                const int len = kb_end - kb_begin;

                for (int bi = 0; bi < len; ++bi)
                {
                    const int kb = kb_begin + bi;
                    const uint8_t *const u = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                    if (prefetch_blocks > 0 && bi + prefetch_blocks < len)
                    {
                        const char *pf = reinterpret_cast<const char *>(u + static_cast<size_t>(prefetch_blocks) * block_stride);
                        if constexpr (SingleZ)
                        {
                            const size_t zoff = static_cast<size_t>(z_begin) * 64u;
                            _mm_prefetch(pf + zoff + 0u, _MM_HINT_T0);
                            _mm_prefetch(pf + zoff + 256u, _MM_HINT_T0);
                            _mm_prefetch(pf + zoff + 512u, _MM_HINT_T0);
                            _mm_prefetch(pf + zoff + 768u, _MM_HINT_T0);
                        }
                        else
                        {
                            for (size_t off = 0; off < block_stride; off += 128u)
                                _mm_prefetch(pf + off, _MM_HINT_T1);
                        }
                    }
                    if constexpr (Kind == PanelCodebookKindAMX::Q2_0)
                    {
                        for (int z = z_begin; z < z_hi; ++z)
                        {
                            auto &dp = dst_panel(z);
                            const int col = z * 16;
                            const __m512i raw0 = _mm512_loadu_si512(u + 0u * 256u + static_cast<size_t>(col) * 4u);
                            const __m512i raw1 = _mm512_loadu_si512(u + 1u * 256u + static_cast<size_t>(col) * 4u);
                            for (int sub = 0; sub < 4; ++sub)
                            {
                                _mm512_store_si512(dp.q[bi][sub], _mm512_sub_epi8(unpackQ2_0SubgroupAVX512(raw0, sub), sub_1));
                                _mm512_store_si512(dp.q[bi][sub + 4], _mm512_sub_epi8(unpackQ2_0SubgroupAVX512(raw1, sub), sub_1));
                            }
                        }
                    }
                    else if constexpr (Kind == PanelCodebookKindAMX::Q5_0 || Kind == PanelCodebookKindAMX::Q5_1)
                    {
                        for (int g = 0; g < 4; ++g)
                        {
                            for (int z = z_begin; z < z_hi; ++z)
                            {
                                auto &dp = dst_panel(z);
                                const int col = z * 16;
                                auto [l, h] = q5::decode16(u, col, g);
                                __m512i lo = std::bit_cast<__m512i>(l);
                                __m512i hi = std::bit_cast<__m512i>(h);
                                if constexpr (Kind == PanelCodebookKindAMX::Q5_0)
                                {
                                    lo = _mm512_sub_epi8(lo, sub_16);
                                    hi = _mm512_sub_epi8(hi, sub_16);
                                }
                                _mm512_store_si512(dp.q[bi][g], lo);
                                _mm512_store_si512(dp.q[bi][g + 4], hi);
                            }
                        }
                    }
                    else
                    {
                        for (int g = 0; g < 4; ++g)
                        {
                            const uint8_t *const ug = u + static_cast<size_t>(g) * 256u;
                            for (int z = z_begin; z < z_hi; ++z)
                            {
                                auto &dp = dst_panel(z);
                                const __m512i raw = _mm512_loadu_si512(ug + static_cast<size_t>(z) * 64u);
                                __m512i lo = _mm512_and_si512(raw, mask_0F);
                                __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0F);
                                if constexpr (Kind == PanelCodebookKindAMX::Q4_0)
                                {
                                    lo = _mm512_sub_epi8(lo, sub_8);
                                    hi = _mm512_sub_epi8(hi, sub_8);
                                }
                                else if constexpr (Kind == PanelCodebookKindAMX::IQ4_NL)
                                {
                                    lo = _mm512_shuffle_epi8(iq4_lut, lo);
                                    hi = _mm512_shuffle_epi8(iq4_lut, hi);
                                }
                                else if constexpr (Kind == PanelCodebookKindAMX::MXFP4)
                                {
                                    lo = _mm512_shuffle_epi8(mxfp4_lut, lo);
                                    hi = _mm512_shuffle_epi8(mxfp4_lut, hi);
                                }
                                _mm512_store_si512(dp.q[bi][g], lo);
                                _mm512_store_si512(dp.q[bi][g + 4], hi);
                            }
                        }
                    }
                    if constexpr (Kind == PanelCodebookKindAMX::MXFP4)
                    {
                        for (int z = z_begin; z < z_hi; ++z)
                        {
                            auto &dp = dst_panel(z);
                            const int col = z * 16;
                            const __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i *>(u + data_off + col));
                            const __m128i biased = _mm_subs_epu8(e, _mm_set1_epi8(1));
                            const __m512 sc = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(biased), 23));
                            _mm512_store_ps(dp.scale[bi], sc);
                        }
                    }
                    else
                    {
                        const uint16_t *const sp = reinterpret_cast<const uint16_t *>(u + data_off);
                        const uint16_t *const mp = (Kind == PanelCodebookKindAMX::Q4_1 || Kind == PanelCodebookKindAMX::Q5_1)
                            ? packed.chunkMins(chunk, kb)
                            : nullptr;
                        for (int z = z_begin; z < z_hi; ++z)
                        {
                            auto &dp = dst_panel(z);
                            const int col = z * 16;
                            const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(sp + col)));
                            _mm512_store_ps(dp.scale[bi], sc);
                            if constexpr (Kind == PanelCodebookKindAMX::Q4_1 || Kind == PanelCodebookKindAMX::Q5_1)
                            {
                                const __m512 mn = _mm512_cvtph_ps(_mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(mp + col)));
                                _mm512_store_ps(dp.min[bi], mn);
                            }
                        }
                    }
                }
                return;
            }
            else
            {
                constexpr int CB =
                    (Kind == PanelCodebookKindAMX::Q4_K)    ? 5  :
                    (Kind == PanelCodebookKindAMX::Q5_K)    ? 7  :
                    (Kind == PanelCodebookKindAMX::IQ4_XS)  ? 4  :
                    (Kind == PanelCodebookKindAMX::IQ3_S)   ? 11 :
                    (Kind == PanelCodebookKindAMX::IQ3_XXS) ? 12 :
                    (Kind == PanelCodebookKindAMX::IQ2_XXS) ? 15 : 16;
                constexpr auto enc =
                    (Kind == PanelCodebookKindAMX::Q4_K)   ? CPUNativeQuantisedEncoding::Q4KSuperblockCoded :
                    (Kind == PanelCodebookKindAMX::IQ4_XS) ? CPUNativeQuantisedEncoding::NibbleLUTSourceScale :
                                                             CPUNativeQuantisedEncoding::CompactMultiScale;
                constexpr bool is_affine = (Kind == PanelCodebookKindAMX::Q4_K || Kind == PanelCodebookKindAMX::Q5_K);
                constexpr auto geom = preparedBlockGeometry(enc, is_affine, CB, 0);
                constexpr auto data_off = preparedDataStride(enc, CB);
                constexpr uint8_t meta_cb = (Kind == PanelCodebookKindAMX::IQ4_XS)
                    ? kNativeQuantisedIQ4XSSourceScaleCodebook
                    : static_cast<uint8_t>(CB);

                const auto geo = packed.geometry();
                const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;
                const __m512i iq4_lut = _mm512_broadcast_i32x4(_mm_load_si128(
                    reinterpret_cast<const __m128i *>(avx2_luts::IQ4_NL_DECODE_LUT)));

                int out_base = 0;
                for (int k_sb = kb_begin; k_sb < kb_end;)
                {
                    const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                    const int sb_len = next - k_sb;
                    const auto *u = root + geo.blockOffset(0, k_sb);
                    const auto *hdr = root + geo.headerOffset(0, k_sb);

                    I header_z[4]{};
                    typename Ops::F d_vec_z[4]{};
                    typename Ops::F min_vec_z[4]{};
                    for (int z = z_begin; z < z_hi; ++z)
                    {
                        const int col = z * 16;
                        const int slot = SingleZ ? 0 : z;
                        header_z[slot] = L::template superblockWords<meta_cb>(hdr, col);
                        d_vec_z[slot] = L::half(header_z[slot]);
                        if constexpr (is_affine)
                            min_vec_z[slot] = L::half(header_z[slot] >> 16);
                    }

                    for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                    {
                        const int dst_bi = out_base + bi;
                        if (prefetch_blocks > 0 && bi + prefetch_blocks < sb_len)
                        {
                            const char *pf = reinterpret_cast<const char *>(u + static_cast<size_t>(prefetch_blocks) * geom.block_stride);
                            if constexpr (SingleZ)
                            {
                                const size_t zoff = static_cast<size_t>(z_begin) * 64u;
                                _mm_prefetch(pf + zoff + 0u, _MM_HINT_T0);
                                _mm_prefetch(pf + zoff + 256u, _MM_HINT_T0);
                                _mm_prefetch(pf + zoff + 512u, _MM_HINT_T0);
                                _mm_prefetch(pf + zoff + 768u, _MM_HINT_T0);
                            }
                            else
                            {
                                for (size_t off = 0; off < geom.block_stride; off += 128u)
                                    _mm_prefetch(pf + off, _MM_HINT_T1);
                            }
                        }
                        if constexpr (Kind == PanelCodebookKindAMX::Q4_K ||
                                      Kind == PanelCodebookKindAMX::Q5_K ||
                                      Kind == PanelCodebookKindAMX::IQ4_XS)
                        {
                            for (int g = 0; g < 4; ++g)
                            {
                                const uint8_t *const ug = u + static_cast<size_t>(g) * 256u;
                                for (int z = z_begin; z < z_hi; ++z)
                                {
                                    auto &dp = dst_panel(z);
                                    const I raw = multi_scale::load<I>(ug + static_cast<size_t>(z) * 64u);
                                    I low = raw & 0x0f0f0f0f;
                                    I high = (raw >> 4) & 0x0f0f0f0f;
                                    if constexpr (Kind == PanelCodebookKindAMX::IQ4_XS)
                                    {
                                        low = std::bit_cast<I>(_mm512_shuffle_epi8(iq4_lut, std::bit_cast<__m512i>(low)));
                                        high = std::bit_cast<I>(_mm512_shuffle_epi8(iq4_lut, std::bit_cast<__m512i>(high)));
                                    }
                                    else if constexpr (Kind == PanelCodebookKindAMX::Q5_K)
                                    {
                                        const int col = z * 16;
                                        const auto b_lo = multi_scale::load<std::uint64_t>(u + 1024 + g * 32 + col / 2);
                                        const auto b_hi = multi_scale::load<std::uint64_t>(u + 1024 + (g + 4) * 32 + col / 2);
                                        low |= std::bit_cast<I>(_mm512_maskz_set1_epi8(b_lo, 16));
                                        high |= std::bit_cast<I>(_mm512_maskz_set1_epi8(b_hi, 16));
                                    }
                                    std::memcpy(dp.q[dst_bi][g], &low, 64);
                                    std::memcpy(dp.q[dst_bi][g + 4], &high, 64);
                                }
                            }
                        }
                        else if constexpr (Kind == PanelCodebookKindAMX::IQ3_S)
                        {
                            for (int z = z_begin; z < z_hi; ++z)
                            {
                                auto &dp = dst_panel(z);
                                const int col = z * 16;
#pragma GCC unroll 1
                                for (int g = 0; g < 8; ++g)
                                {
                                    const I wv = multi_scale::decodeIQ3SGroup<16, Ops>(u, col, g) ^ static_cast<int>(0x80808080u);
                                    std::memcpy(dp.q[dst_bi][g], &wv, 64);
                                }
                            }
                        }
                        else if constexpr (Kind == PanelCodebookKindAMX::IQ3_XXS)
                        {
                            for (int z = z_begin; z < z_hi; ++z)
                            {
                                auto &dp = dst_panel(z);
                                const int col = z * 16;
                                const I w0 = multi_scale::payloadWord<12, Ops>(u, 0, col);
                                const I w1 = multi_scale::payloadWord<12, Ops>(u, 1, col);
                                const I w2 = multi_scale::payloadWord<12, Ops>(u, 2, col);
                                auto decode_q = [&]<int Q>() {
                                    const I wq = (Q < 2) ? w0 : w1;
                                    const I idx_e = (wq >> (8 * ((2 * Q) % 4))) & 255;
                                    const I idx_o = (wq >> (8 * ((2 * Q + 1) % 4))) & 255;
                                    const I signs = Ops::template repeatByte<Q>(w2);
                                    I lo, hi, unused;
                                    Ops::gridPair(llaminar2::iq3xxs_grid64, idx_e, lo, unused);
                                    Ops::gridPair(llaminar2::iq3xxs_grid64, idx_o, hi, unused);
                                    lo = Ops::template signGrid<0>(lo, signs);
                                    hi = Ops::template signGrid<1>(hi, signs);
                                    std::memcpy(dp.q[dst_bi][2 * Q], &lo, 64);
                                    std::memcpy(dp.q[dst_bi][2 * Q + 1], &hi, 64);
                                };
                                decode_q.template operator()<0>();
                                decode_q.template operator()<1>();
                                decode_q.template operator()<2>();
                                decode_q.template operator()<3>();
                            }
                        }
                        else // IQ2_XXS (15) or IQ1_S (16)
                        {
                            const uint64_t *const table = (CB == 16) ? llaminar2::iq1s_grid : llaminar2::iq2xxs_grid;
                            for (int z = z_begin; z < z_hi; ++z)
                            {
                                auto &dp = dst_panel(z);
                                const int col = z * 16;
                                const I w0 = multi_scale::payloadWord<CB, Ops>(u, 0, col);
                                const I w1 = multi_scale::payloadWord<CB, Ops>(u, 1, col);
                                auto decode_q = [&]<int Q>() {
                                    I index = (w0 >> (Q * 8)) & 255;
                                    if constexpr (CB == 16)
                                        index |= ((w1 & 0xFFFF) >> (3 * Q) & 7) << 8;
                                    I lo, hi;
                                    Ops::gridPair(table, index, lo, hi);
                                    if constexpr (CB == 15)
                                    {
                                        const I signs = Ops::template repeatByte<Q>(w1);
                                        lo = Ops::template signGrid<0>(lo, signs);
                                        hi = Ops::template signGrid<1>(hi, signs);
                                    }
                                    std::memcpy(dp.q[dst_bi][2 * Q], &lo, 64);
                                    std::memcpy(dp.q[dst_bi][2 * Q + 1], &hi, 64);
                                };
                                decode_q.template operator()<0>();
                                decode_q.template operator()<1>();
                                decode_q.template operator()<2>();
                                decode_q.template operator()<3>();
                            }
                        }

                        for (int z = z_begin; z < z_hi; ++z)
                        {
                            auto &dp = dst_panel(z);
                            const int col = z * 16;
                            const int slot = SingleZ ? 0 : z;
                            if constexpr (Kind == PanelCodebookKindAMX::Q4_K || Kind == PanelCodebookKindAMX::Q5_K)
                            {
                                const auto factors = coded_metadata::reconstruct<5, Ops>(
                                    L::template code<CB>(u + data_off, col), {d_vec_z[slot], min_vec_z[slot]});
                                std::memcpy(dp.scale[dst_bi], &factors.primary, 64);
                                std::memcpy(dp.min[dst_bi], &factors.secondary, 64);
                            }
                            else if constexpr (Kind == PanelCodebookKindAMX::IQ4_XS)
                            {
                                const auto sc = coded_metadata::sourceScaleFactors<meta_cb, Ops>(
                                    L::template code<meta_cb>(u + data_off, col), d_vec_z[slot]).primary;
                                std::memcpy(dp.scale[dst_bi], &sc, 64);
                            }
                            else if constexpr (Kind == PanelCodebookKindAMX::IQ3_S)
                            {
                                const auto code = multi_scale::compactCode<11, Ops>(u, static_cast<int>(data_off), col);
                                const auto sc = multi_scale::iq3sSourceScale<Ops>(code, header_z[slot]);
                                std::memcpy(dp.scale[dst_bi], &sc, 64);
                            }
                            else
                            {
                                const auto code = multi_scale::compactCode<CB, Ops>(u, static_cast<int>(data_off), col);
                                const auto factors = coded_metadata::reconstruct<static_cast<uint8_t>(CB), Ops>(code, header_z[slot]);
                                std::memcpy(dp.scale[dst_bi], &factors.primary, 64);
                                if constexpr (Kind == PanelCodebookKindAMX::IQ1_S)
                                    std::memcpy(dp.min[dst_bi], &factors.secondary, 64);
                            }
                        }
                    }
                    out_base += sb_len;
                    k_sb = next;
                }
            }
        }

        // =====================================================================
        // Zero-Spill Single-Scale Epilogue & Ping-Pong / VNNI-Tail Consumers
        // =====================================================================

        template <CPUProjectionNumericalPolicy Policy, bool HasMin, bool ExactMultiScaleFP>
        LLAMINAR_AMX_EXACT_INLINE __m512 accumSingleScaleDotAMX(
            __m512 acc,
            __m512i dot_i,
            __m512 sc,
            __m512 mn,
            float sa,
            float sum_f,
            float sum_sa) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const __m512 dot_f = _mm512_cvtepi32_ps(dot_i);
            const __m512 va = _mm512_set1_ps(sa);
            if constexpr (ExactMultiScaleFP)
            {
                __m512 cv = _mm512_mul_ps(_mm512_mul_ps(va, sc), dot_f);
                if constexpr (HasMin)
                {
                    const __m512 kv = _mm512_mul_ps(_mm512_mul_ps(va, mn), _mm512_set1_ps(sum_f));
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        cv = addOrderedAVX512(cv, kv);
                    else
                        cv = _mm512_add_ps(cv, kv);
                }
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    return addOrderedAVX512(acc, cv);
                else
                    return _mm512_add_ps(acc, cv);
            }
            else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            {
                // Compiled under fp-contract=off / no-associative-math with ordered vaddps:
                // preserves 0-ULP GPUAlignedExpert rounding without empty-asm scheduling fences.
                const __m512 scaled_w = _mm512_mul_ps(va, sc);
                const __m512 dot_c = _mm512_mul_ps(scaled_w, dot_f);
                if constexpr (HasMin)
                {
                    const __m512 scaled_m = _mm512_mul_ps(va, mn);
                    const __m512 corr = _mm512_mul_ps(scaled_m, _mm512_set1_ps(sum_f));
                    const __m512 blk = addOrderedAVX512(dot_c, corr);
                    return addOrderedAVX512(acc, blk);
                }
                return addOrderedAVX512(acc, dot_c);
            }
            else
            {
                // BackendNative exact FMA matching accumulateSingleScaleBlockAVX512Static<false>
                // and accumulateCorrectedSingleScaleBlockAVX512(BackendNative) to 0 ULP.
                acc = _mm512_fmadd_ps(dot_f, _mm512_mul_ps(va, sc), acc);
                if constexpr (HasMin)
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(sum_sa), mn, acc);
                return acc;
            }
        }

        template <CPUProjectionNumericalPolicy Policy, bool HasMin, bool ExactMultiScaleFP>
        LLAMINAR_AMX_EXACT_INLINE __m512 accumSingleScaleRowAMX(
            __m512 acc,
            const int32_t *c_row,
            __m512 sc,
            __m512 mn,
            float sa,
            float sum_f,
            float sum_sa) noexcept
        {
            return accumSingleScaleDotAMX<Policy, HasMin, ExactMultiScaleFP>(
                acc, _mm512_load_si512(c_row), sc, mn, sa, sum_f, sum_sa);
        }

        /** @brief Fast exact sum of 32 signed int8 activation elements for signed VNNI tails. */
        inline int32_t sum32SignedInt8AVX2(const int8_t *qs) noexcept
        {
            const __m256i sign8 = _mm256_set1_epi8(static_cast<char>(-128));
            const __m256i zero = _mm256_setzero_si256();
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qs));
            const __m256i sad = _mm256_sad_epu8(_mm256_xor_si256(v, sign8), zero);
            const __m128i lo = _mm256_castsi256_si128(sad);
            const __m128i hi = _mm256_extracti128_si256(sad, 1);
            const __m128i s128 = _mm_add_epi64(lo, hi);
            const int64_t total = _mm_cvtsi128_si64(s128) + _mm_extract_epi64(s128, 1);
            return static_cast<int32_t>(total) - 4096;
        }

        /**
         * @brief L1d-hot AVX-512 VNNI remainder tail (`FixedM` in {1..5}) consuming the already-unpacked
         *        `SingleZPanelViewAMX` with zero `ldtilecfg` reconfiguration and 0-ULP parity.
         */
        template <CPUProjectionNumericalPolicy Policy, bool HasMin, bool ExactMultiScaleFP, bool WeightsNonNegative, int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeSingleScaleZTileVNNITailAMX(
            const SingleZPanelViewAMX &panel,
            const int8_t *a_q8_tile,  ///< [panel_len][16][32]
            const float *sa_tile,     ///< [panel_len][16]
            const float *sum_f_tile,  ///< [panel_len][16]
            const float *sum_sa_tile, ///< [panel_len][16]
            int panel_len,
            int col_offset,
            float (*dst_buf)[kPanelChunkColsAMX],
            PanelAccumModeAMX mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const bool load_init = (mode == PanelAccumModeAMX::Accumulate);
            const __m512i sign8 = _mm512_set1_epi8(static_cast<char>(-128));

            __m512 fp[FixedM];
#pragma GCC unroll 5
            for (int r = 0; r < FixedM; ++r)
                fp[r] = load_init ? _mm512_loadu_ps(dst_buf[r] + col_offset) : _mm512_setzero_ps();

            for (int bi = 0; bi < panel_len; ++bi)
            {
                __m512i dot[FixedM];
#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                    dot[r] = _mm512_setzero_si512();

                const int8_t *const a_blk_i8 = a_q8_tile + static_cast<size_t>(bi) * 512u;
                const int32_t *const a_blk = reinterpret_cast<const int32_t *>(a_blk_i8);
#pragma GCC unroll 8
                for (int g = 0; g < 8; ++g)
                {
                    __m512i w = _mm512_load_si512(panel.q[bi][g]);
                    if constexpr (!WeightsNonNegative)
                        w = _mm512_xor_si512(w, sign8);
#pragma GCC unroll 5
                    for (int r = 0; r < FixedM; ++r)
                        dot[r] = _mm512_dpbusd_epi32(dot[r], w, _mm512_set1_epi32(a_blk[r * 8 + g]));
                }

                const __m512 sc = _mm512_load_ps(panel.scale[bi]);
                const __m512 mn = HasMin ? _mm512_load_ps(panel.min[bi]) : _mm512_setzero_ps();
                const float *const sa = sa_tile + static_cast<size_t>(bi) * 16u;
                const float *const sf = HasMin ? (sum_f_tile + static_cast<size_t>(bi) * 16u) : nullptr;
                const float *const ssa = HasMin ? (sum_sa_tile + static_cast<size_t>(bi) * 16u) : nullptr;
#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                {
                    if constexpr (!WeightsNonNegative)
                    {
                        const int32_t sum_a = HasMin ? static_cast<int32_t>(sf[r]) : sum32SignedInt8AVX2(a_blk_i8 + static_cast<size_t>(r) * 32u);
                        dot[r] = _mm512_sub_epi32(dot[r], _mm512_set1_epi32(sum_a * 128));
                    }
                    fp[r] = accumSingleScaleDotAMX<Policy, HasMin, ExactMultiScaleFP>(
                        fp[r], dot[r], sc, mn, sa[r], HasMin ? sf[r] : 0.0f, HasMin ? ssa[r] : 0.0f);
                }
            }

            if (mode == PanelAccumModeAMX::FoldOrdered)
            {
#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                {
                    const __m512 prev = _mm512_loadu_ps(dst_buf[r] + col_offset);
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        _mm512_storeu_ps(dst_buf[r] + col_offset, addOrderedAVX512(prev, fp[r]));
                    else
                        _mm512_storeu_ps(dst_buf[r] + col_offset, _mm512_add_ps(prev, fp[r]));
                }
            }
            else
            {
#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                    _mm512_storeu_ps(dst_buf[r] + col_offset, fp[r]);
            }
        }

        /**
         * @brief Zero-spill ping-pong 1-`z` Single-Scale AMX tile consumer (`FixedM` in {4, 8, 12, 16}).
         *
         * Configures exact fractional `cfg.rows = m_tile_runtime`, keeps ALL `FixedM` accumulators
         * strictly register-resident in ZMM registers, and overlaps TMUL `tdpbssd(next)` with
         * AVX-512 FP32 drain of `c_buf[cur]`.
         */
        template <CPUProjectionNumericalPolicy Policy, bool HasMin, bool ExactMultiScaleFP, int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeSingleScaleZTileAMX(
            const SingleZPanelViewAMX &panel,
            const int8_t *a_q8_tile,  ///< [panel_len][16][32]
            const float *sa_tile,     ///< [panel_len][16]
            const float *sum_f_tile,  ///< [panel_len][16]
            const float *sum_sa_tile, ///< [panel_len][16]
            int panel_len,
            int m_tile_runtime,
            int col_offset,
            float (*dst_buf)[kPanelChunkColsAMX],
            PanelAccumModeAMX mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            alignas(64) int32_t c_buf[2][16][16]; // 2 KiB L1d-hot
            if (m_tile_runtime < FixedM)
            {
                const __m512i z = _mm512_setzero_si512();
                for (int r = m_tile_runtime; r < FixedM; ++r)
                {
                    _mm512_store_si512(c_buf[0][r], z);
                    _mm512_store_si512(c_buf[1][r], z);
                }
            }
            const bool load_init = (mode == PanelAccumModeAMX::Accumulate);

            __m512 fp[FixedM];
#pragma GCC unroll 16
            for (int r = 0; r < FixedM; ++r)
                fp[r] = (load_init && r < m_tile_runtime) ? _mm512_loadu_ps(dst_buf[r] + col_offset) : _mm512_setzero_ps();

            auto launch0 = [&](int k) __attribute__((always_inline)) {
                _tile_zero(0);
                _tile_loadd(4, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(5, panel.q[k][0], 64);
                _tile_dpbssd(0, 4, 5);
            };
            auto launch1 = [&](int k) __attribute__((always_inline)) {
                _tile_zero(1);
                _tile_loadd(6, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(7, panel.q[k][0], 64);
                _tile_dpbssd(1, 6, 7);
            };
            auto drain = [&](int slot, int k) __attribute__((always_inline)) {
                const __m512 sc = _mm512_load_ps(panel.scale[k]);
                const __m512 mn = HasMin ? _mm512_load_ps(panel.min[k]) : _mm512_setzero_ps();
                const float *const sa = sa_tile + static_cast<size_t>(k) * 16u;
                const float *const sf = HasMin ? (sum_f_tile + static_cast<size_t>(k) * 16u) : nullptr;
                const float *const ssa = HasMin ? (sum_sa_tile + static_cast<size_t>(k) * 16u) : nullptr;
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    fp[r] = accumSingleScaleRowAMX<Policy, HasMin, ExactMultiScaleFP>(
                        fp[r], c_buf[slot][r], sc, mn, sa[r], HasMin ? sf[r] : 0.0f, HasMin ? ssa[r] : 0.0f);
                }
            };

            if (panel_len == 1)
            {
                launch0(0);
                _tile_stored(0, c_buf[0][0], 64);
                drain(0, 0);
            }
            else if (panel_len >= 2)
            {
                launch0(0);
                launch1(1);
                _tile_stored(0, c_buf[0][0], 64);
                int bi = 2;
                for (; bi + 1 < panel_len; bi += 2)
                {
                    launch0(bi + 0);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi - 2);

                    launch1(bi + 1);
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(1, bi - 1);
                }
                if (bi < panel_len)
                {
                    launch0(bi);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi - 2);

                    _tile_stored(0, c_buf[0][0], 64);
                    drain(1, bi - 1);
                    drain(0, bi);
                }
                else
                {
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi - 2);
                    drain(1, bi - 1);
                }
            }

            if (mode == PanelAccumModeAMX::FoldOrdered)
            {
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    if (r < m_tile_runtime)
                    {
                        const __m512 prev = _mm512_loadu_ps(dst_buf[r] + col_offset);
                        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            _mm512_storeu_ps(dst_buf[r] + col_offset, addOrderedAVX512(prev, fp[r]));
                        else
                            _mm512_storeu_ps(dst_buf[r] + col_offset, _mm512_add_ps(prev, fp[r]));
                    }
                }
            }
            else
            {
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    if (r < m_tile_runtime)
                        _mm512_storeu_ps(dst_buf[r] + col_offset, fp[r]);
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy, bool HasMin, bool ExactMultiScaleFP, bool WeightsNonNegative>
        inline void dispatchSingleScaleZTileAMX(
            const SingleZPanelViewAMX &z_panel,
            const int8_t *a_ptr,
            const float *sa_ptr,
            const float *sf_ptr,
            const float *ssa_ptr,
            int len,
            int m_tile,
            int col_off,
            float (*dst)[kPanelChunkColsAMX],
            PanelAccumModeAMX mode) noexcept
        {
            switch (m_tile)
            {
            case 1:
                consumeSingleScaleZTileVNNITailAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 1>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, mode);
                return;
            case 2:
                consumeSingleScaleZTileVNNITailAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 2>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, mode);
                return;
            case 3:
                consumeSingleScaleZTileVNNITailAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 3>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, mode);
                return;
            case 4:
                consumeSingleScaleZTileVNNITailAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 4>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, mode);
                return;
            case 5:
                consumeSingleScaleZTileVNNITailAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 5>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, mode);
                return;
            case 6:
                consumeSingleScaleZTileAMX<Policy, HasMin, ExactMultiScaleFP, 6>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, 6, col_off, dst, mode);
                return;
            default:
                break;
            }
            if (m_tile <= 8)
                consumeSingleScaleZTileAMX<Policy, HasMin, ExactMultiScaleFP, 8>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst, mode);
            else if (m_tile <= 12)
                consumeSingleScaleZTileAMX<Policy, HasMin, ExactMultiScaleFP, 12>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst, mode);
            else
                consumeSingleScaleZTileAMX<Policy, HasMin, ExactMultiScaleFP, 16>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst, mode);
        }

        /**
         * @brief Fused multi-K-tile VNNI remainder tail (`FixedM` in {1..5}) for `bpt < slice_depth`.
         *
         * Preserves exact 0-ULP K-tile boundary folding (`addOrderedAVX512` every `bpt` blocks)
         * in ZMM registers across an entire packed slice without restarting packing or reloading `dst_buf`.
         */
        template <CPUProjectionNumericalPolicy Policy, bool HasMin, bool ExactMultiScaleFP, bool WeightsNonNegative, int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeSingleScaleZTileVNNITailFusedBptAMX(
            const SingleZPanelViewAMX &panel,
            const int8_t *a_q8_tile,
            const float *sa_tile,
            const float *sum_f_tile,
            const float *sum_sa_tile,
            int panel_len,
            int col_offset,
            float (*dst_buf)[kPanelChunkColsAMX],
            bool is_first_group,
            int k_tile_bpt,
            bool append_zero_tail) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const __m512i sign8 = _mm512_set1_epi8(static_cast<char>(-128));
            __m512 tot[FixedM];
            __m512 fp[FixedM];
#pragma GCC unroll 5
            for (int r = 0; r < FixedM; ++r)
            {
                tot[r] = is_first_group ? _mm512_setzero_ps() : _mm512_loadu_ps(dst_buf[r] + col_offset);
                fp[r] = _mm512_setzero_ps();
            }
            bool tot_initialized = !is_first_group;
            int in_tile = 0;

            for (int bi = 0; bi < panel_len; ++bi)
            {
                __m512i dot[FixedM];
#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                    dot[r] = _mm512_setzero_si512();

                const int8_t *const a_blk_i8 = a_q8_tile + static_cast<size_t>(bi) * 512u;
                const int32_t *const a_blk = reinterpret_cast<const int32_t *>(a_blk_i8);
#pragma GCC unroll 8
                for (int g = 0; g < 8; ++g)
                {
                    __m512i w = _mm512_load_si512(panel.q[bi][g]);
                    if constexpr (!WeightsNonNegative)
                        w = _mm512_xor_si512(w, sign8);
#pragma GCC unroll 5
                    for (int r = 0; r < FixedM; ++r)
                        dot[r] = _mm512_dpbusd_epi32(dot[r], w, _mm512_set1_epi32(a_blk[r * 8 + g]));
                }

                const __m512 sc = _mm512_load_ps(panel.scale[bi]);
                const __m512 mn = HasMin ? _mm512_load_ps(panel.min[bi]) : _mm512_setzero_ps();
                const float *const sa = sa_tile + static_cast<size_t>(bi) * 16u;
                const float *const sf = HasMin ? (sum_f_tile + static_cast<size_t>(bi) * 16u) : nullptr;
                const float *const ssa = HasMin ? (sum_sa_tile + static_cast<size_t>(bi) * 16u) : nullptr;
#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                {
                    if constexpr (!WeightsNonNegative)
                    {
                        const int32_t sum_a = HasMin ? static_cast<int32_t>(sf[r]) : sum32SignedInt8AVX2(a_blk_i8 + static_cast<size_t>(r) * 32u);
                        dot[r] = _mm512_sub_epi32(dot[r], _mm512_set1_epi32(sum_a * 128));
                    }
                    fp[r] = accumSingleScaleDotAMX<Policy, HasMin, ExactMultiScaleFP>(
                        fp[r], dot[r], sc, mn, sa[r], HasMin ? sf[r] : 0.0f, HasMin ? ssa[r] : 0.0f);
                }

                ++in_tile;
                if (in_tile == k_tile_bpt || bi + 1 == panel_len)
                {
                    if (!tot_initialized)
                    {
#pragma GCC unroll 5
                        for (int r = 0; r < FixedM; ++r)
                        {
                            tot[r] = fp[r];
                            fp[r] = _mm512_setzero_ps();
                        }
                        tot_initialized = true;
                    }
                    else
                    {
#pragma GCC unroll 5
                        for (int r = 0; r < FixedM; ++r)
                        {
                            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                tot[r] = addOrderedAVX512(tot[r], fp[r]);
                            else
                                tot[r] = _mm512_add_ps(tot[r], fp[r]);
                            fp[r] = _mm512_setzero_ps();
                        }
                    }
                    in_tile = 0;
                }
            }

            const __m512 z0 = _mm512_setzero_ps();
#pragma GCC unroll 5
            for (int r = 0; r < FixedM; ++r)
            {
                __m512 out_v = tot[r];
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    if (append_zero_tail)
                        out_v = addOrderedAVX512(out_v, z0);
                }
                _mm512_storeu_ps(dst_buf[r] + col_offset, out_v);
            }
        }

        /**
         * @brief Fused multi-K-tile ping-pong 1-`z` AMX consumer (`FixedM` in {6, 8, 12, 16})
         *        for `k_tiles > 1 && bpt < slice_depth`.
         *
         * Keeps the TMUL ping-pong pipeline continuously fed across multiple small K-tiles
         * (`bpt = 2` -> 4 tiles per 8-block slice) while folding each K-tile boundary in exact
         * `addOrderedAVX512` order (`FixedM <= 8` purely in ZMM registers; `FixedM > 8` via a
         * 1 KiB L1d-hot accumulator table). Matches per-`kt` execution to 0 ULP.
         */
        template <CPUProjectionNumericalPolicy Policy, bool HasMin, bool ExactMultiScaleFP, int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeSingleScaleZTileFusedBptAMX(
            const SingleZPanelViewAMX &panel,
            const int8_t *a_q8_tile,
            const float *sa_tile,
            const float *sum_f_tile,
            const float *sum_sa_tile,
            int panel_len,
            int m_tile_runtime,
            int col_offset,
            float (*dst_buf)[kPanelChunkColsAMX],
            bool is_first_group,
            int k_tile_bpt,
            bool append_zero_tail) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            alignas(64) int32_t c_buf[2][16][16];
            if (m_tile_runtime < FixedM)
            {
                const __m512i z = _mm512_setzero_si512();
                for (int r = m_tile_runtime; r < FixedM; ++r)
                {
                    _mm512_store_si512(c_buf[0][r], z);
                    _mm512_store_si512(c_buf[1][r], z);
                }
            }

            constexpr bool kKeepTotInRegs = (FixedM <= 8);
            __m512 fp[FixedM];
            __m512 tot_regs[kKeepTotInRegs ? FixedM : 1];
            alignas(64) float tot_mem[kKeepTotInRegs ? 1 : FixedM][16];
#pragma GCC unroll 16
            for (int r = 0; r < FixedM; ++r)
            {
                fp[r] = _mm512_setzero_ps();
                if constexpr (kKeepTotInRegs)
                {
                    tot_regs[r] = (!is_first_group && r < m_tile_runtime)
                        ? _mm512_loadu_ps(dst_buf[r] + col_offset)
                        : _mm512_setzero_ps();
                }
                else
                {
                    const __m512 v = (!is_first_group && r < m_tile_runtime)
                        ? _mm512_loadu_ps(dst_buf[r] + col_offset)
                        : _mm512_setzero_ps();
                    _mm512_store_ps(tot_mem[r], v);
                }
            }

            bool tot_initialized = !is_first_group;
            int in_tile = 0;

            auto launch0 = [&](int k) __attribute__((always_inline)) {
                _tile_zero(0);
                _tile_loadd(4, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(5, panel.q[k][0], 64);
                _tile_dpbssd(0, 4, 5);
            };
            auto launch1 = [&](int k) __attribute__((always_inline)) {
                _tile_zero(1);
                _tile_loadd(6, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(7, panel.q[k][0], 64);
                _tile_dpbssd(1, 6, 7);
            };
            auto drain = [&](int slot, int k) __attribute__((always_inline)) {
                const __m512 sc = _mm512_load_ps(panel.scale[k]);
                const __m512 mn = HasMin ? _mm512_load_ps(panel.min[k]) : _mm512_setzero_ps();
                const float *const sa = sa_tile + static_cast<size_t>(k) * 16u;
                const float *const sf = HasMin ? (sum_f_tile + static_cast<size_t>(k) * 16u) : nullptr;
                const float *const ssa = HasMin ? (sum_sa_tile + static_cast<size_t>(k) * 16u) : nullptr;
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    fp[r] = accumSingleScaleRowAMX<Policy, HasMin, ExactMultiScaleFP>(
                        fp[r], c_buf[slot][r], sc, mn, sa[r], HasMin ? sf[r] : 0.0f, HasMin ? ssa[r] : 0.0f);
                }
                ++in_tile;
                if (in_tile == k_tile_bpt || k + 1 == panel_len)
                {
                    if (!tot_initialized)
                    {
#pragma GCC unroll 16
                        for (int r = 0; r < FixedM; ++r)
                        {
                            if constexpr (kKeepTotInRegs)
                                tot_regs[r] = fp[r];
                            else
                                _mm512_store_ps(tot_mem[r], fp[r]);
                            fp[r] = _mm512_setzero_ps();
                        }
                        tot_initialized = true;
                    }
                    else
                    {
#pragma GCC unroll 16
                        for (int r = 0; r < FixedM; ++r)
                        {
                            if constexpr (kKeepTotInRegs)
                            {
                                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                    tot_regs[r] = addOrderedAVX512(tot_regs[r], fp[r]);
                                else
                                    tot_regs[r] = _mm512_add_ps(tot_regs[r], fp[r]);
                            }
                            else
                            {
                                const __m512 prev = _mm512_load_ps(tot_mem[r]);
                                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                    _mm512_store_ps(tot_mem[r], addOrderedAVX512(prev, fp[r]));
                                else
                                    _mm512_store_ps(tot_mem[r], _mm512_add_ps(prev, fp[r]));
                            }
                            fp[r] = _mm512_setzero_ps();
                        }
                    }
                    in_tile = 0;
                }
            };

            if (panel_len == 1)
            {
                launch0(0);
                _tile_stored(0, c_buf[0][0], 64);
                drain(0, 0);
            }
            else if (panel_len >= 2)
            {
                launch0(0);
                launch1(1);
                _tile_stored(0, c_buf[0][0], 64);
                int bi = 2;
                for (; bi + 1 < panel_len; bi += 2)
                {
                    launch0(bi + 0);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi - 2);

                    launch1(bi + 1);
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(1, bi - 1);
                }
                if (bi < panel_len)
                {
                    launch0(bi);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi - 2);

                    _tile_stored(0, c_buf[0][0], 64);
                    drain(1, bi - 1);
                    drain(0, bi);
                }
                else
                {
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi - 2);
                    drain(1, bi - 1);
                }
            }

            const __m512 z0 = _mm512_setzero_ps();
#pragma GCC unroll 16
            for (int r = 0; r < FixedM; ++r)
            {
                if (r < m_tile_runtime)
                {
                    __m512 out_v = [&]() noexcept {
                        if constexpr (kKeepTotInRegs)
                            return tot_regs[r];
                        else
                            return _mm512_load_ps(tot_mem[r]);
                    }();
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        if (append_zero_tail)
                            out_v = addOrderedAVX512(out_v, z0);
                    }
                    _mm512_storeu_ps(dst_buf[r] + col_offset, out_v);
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy, bool HasMin, bool ExactMultiScaleFP, bool WeightsNonNegative>
        inline void dispatchSingleScaleZTileFusedBptAMX(
            const SingleZPanelViewAMX &z_panel,
            const int8_t *a_ptr,
            const float *sa_ptr,
            const float *sf_ptr,
            const float *ssa_ptr,
            int len,
            int m_tile,
            int col_off,
            float (*dst)[kPanelChunkColsAMX],
            bool is_first_group,
            int k_tile_bpt,
            bool append_zero_tail) noexcept
        {
            switch (m_tile)
            {
            case 1:
                consumeSingleScaleZTileVNNITailFusedBptAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 1>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, is_first_group, k_tile_bpt, append_zero_tail);
                return;
            case 2:
                consumeSingleScaleZTileVNNITailFusedBptAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 2>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, is_first_group, k_tile_bpt, append_zero_tail);
                return;
            case 3:
                consumeSingleScaleZTileVNNITailFusedBptAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 3>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, is_first_group, k_tile_bpt, append_zero_tail);
                return;
            case 4:
                consumeSingleScaleZTileVNNITailFusedBptAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 4>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, is_first_group, k_tile_bpt, append_zero_tail);
                return;
            case 5:
                consumeSingleScaleZTileVNNITailFusedBptAMX<Policy, HasMin, ExactMultiScaleFP, WeightsNonNegative, 5>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, col_off, dst, is_first_group, k_tile_bpt, append_zero_tail);
                return;
            case 6:
                consumeSingleScaleZTileFusedBptAMX<Policy, HasMin, ExactMultiScaleFP, 6>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, 6, col_off, dst, is_first_group, k_tile_bpt, append_zero_tail);
                return;
            default:
                break;
            }
            if (m_tile <= 8)
                consumeSingleScaleZTileFusedBptAMX<Policy, HasMin, ExactMultiScaleFP, 8>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst, is_first_group, k_tile_bpt, append_zero_tail);
            else if (m_tile <= 12)
                consumeSingleScaleZTileFusedBptAMX<Policy, HasMin, ExactMultiScaleFP, 12>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst, is_first_group, k_tile_bpt, append_zero_tail);
            else
                consumeSingleScaleZTileFusedBptAMX<Policy, HasMin, ExactMultiScaleFP, 16>(
                    z_panel, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst, is_first_group, k_tile_bpt, append_zero_tail);
        }

        /**
         * @brief Pack 1-`z` of interleaved Q8_0 weights into a compact contiguous `stride = 64`
         *        `SingleZPanelViewAMX` with pre-converted FP32 scales.
         *
         * Eliminates `stride = 256` L1d set-aliasing and per-tile `_mm512_cvtph_ps` conversions
         * across multi-tile bands for both short-K (`K = 256`) and large-K (`K >= 512`) Q8_Direct.
         */
        LLAMINAR_AMX_EXACT_NOINLINE void packQ8DirectZPanelAMX(
            const uint8_t *base_kb_start,
            size_t block_stride,
            size_t data_off,
            int z,
            int len,
            int prefetch_blocks,
            SingleZPanelViewAMX &panel) noexcept
        {
            const int col = z * 16;
            const size_t z_byte_off = static_cast<size_t>(z) * 64u;
            for (int bi = 0; bi < len; ++bi)
            {
                const uint8_t *const u = base_kb_start + static_cast<size_t>(bi) * block_stride;
                if (prefetch_blocks > 0 && bi + prefetch_blocks < len)
                {
                    const char *pf = reinterpret_cast<const char *>(
                        u + static_cast<size_t>(prefetch_blocks) * block_stride + z_byte_off);
                    _mm_prefetch(pf + 0, _MM_HINT_T0);
                    _mm_prefetch(pf + 256, _MM_HINT_T0);
                    _mm_prefetch(pf + 512, _MM_HINT_T0);
                    _mm_prefetch(pf + 768, _MM_HINT_T0);
                    _mm_prefetch(pf + 1024, _MM_HINT_T0);
                    _mm_prefetch(pf + 1280, _MM_HINT_T0);
                    _mm_prefetch(pf + 1536, _MM_HINT_T0);
                    _mm_prefetch(pf + 1792, _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(u + static_cast<size_t>(prefetch_blocks) * block_stride + data_off) + static_cast<size_t>(col) * 2u, _MM_HINT_T0);
                }
                const uint8_t *const qsrc = u + z_byte_off;
#pragma GCC unroll 8
                for (int g = 0; g < 8; ++g)
                {
                    _mm512_store_si512(
                        panel.q[bi][g],
                        _mm512_loadu_si512(qsrc + static_cast<size_t>(g) * 256u));
                }
                const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(reinterpret_cast<const uint16_t *>(u + data_off) + col)));
                _mm512_store_ps(panel.scale[bi], sc);
            }
        }

        // =====================================================================
        // Ping-Pong Direct & Compact Quarter-Major Q8_Direct Consumers
        // =====================================================================

        template <CPUProjectionNumericalPolicy Policy, int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeQ8DirectZTileAMX(
            const uint8_t *base_kb_start,
            size_t block_stride,
            size_t data_off,
            const int8_t *a_q8_tile, ///< [slice_len][16][32]
            const float *sa_tile,    ///< [slice_len][16]
            int slice_len,
            int m_tile_runtime,
            int z,
            int prefetch_blocks,
            float (*dst_buf)[kPanelChunkColsAMX],
            PanelAccumModeAMX mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            alignas(64) int32_t c_buf[2][16][16]; // 2 KiB L1d-hot
            if (m_tile_runtime < FixedM)
            {
                const __m512i z0 = _mm512_setzero_si512();
                for (int r = m_tile_runtime; r < FixedM; ++r)
                {
                    _mm512_store_si512(c_buf[0][r], z0);
                    _mm512_store_si512(c_buf[1][r], z0);
                }
            }
            const bool load_init = (mode == PanelAccumModeAMX::Accumulate);
            const int col = z * 16;
            const size_t z_byte_off = static_cast<size_t>(z) * 64u;

            __m512 fp[FixedM];
#pragma GCC unroll 16
            for (int r = 0; r < FixedM; ++r)
                fp[r] = (load_init && r < m_tile_runtime) ? _mm512_loadu_ps(dst_buf[r] + col) : _mm512_setzero_ps();

            auto prefetch_k = [&](int k) __attribute__((always_inline)) {
                if (prefetch_blocks > 0 && k + prefetch_blocks < slice_len)
                {
                    const char *pf = reinterpret_cast<const char *>(
                        base_kb_start + static_cast<size_t>(k + prefetch_blocks) * block_stride + z_byte_off);
                    _mm_prefetch(pf + 0, _MM_HINT_T0);
                    _mm_prefetch(pf + 256, _MM_HINT_T0);
                    _mm_prefetch(pf + 512, _MM_HINT_T0);
                    _mm_prefetch(pf + 768, _MM_HINT_T0);
                    _mm_prefetch(pf + 1024, _MM_HINT_T0);
                    _mm_prefetch(pf + 1280, _MM_HINT_T0);
                    _mm_prefetch(pf + 1536, _MM_HINT_T0);
                    _mm_prefetch(pf + 1792, _MM_HINT_T0);
                }
            };
            auto launch0 = [&](int k) __attribute__((always_inline)) {
                const uint8_t *const u = base_kb_start + static_cast<size_t>(k) * block_stride;
                _tile_zero(0);
                _tile_loadd(4, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(5, u + z_byte_off, 256);
                _tile_dpbssd(0, 4, 5);
            };
            auto launch1 = [&](int k) __attribute__((always_inline)) {
                const uint8_t *const u = base_kb_start + static_cast<size_t>(k) * block_stride;
                _tile_zero(1);
                _tile_loadd(6, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(7, u + z_byte_off, 256);
                _tile_dpbssd(1, 6, 7);
            };
            auto drain = [&](int slot, int k) __attribute__((always_inline)) {
                const uint8_t *const u = base_kb_start + static_cast<size_t>(k) * block_stride;
                const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(reinterpret_cast<const uint16_t *>(u + data_off) + col)));
                const float *const sa = sa_tile + static_cast<size_t>(k) * 16u;
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    fp[r] = accumSingleScaleRowAMX<Policy, false, false>(
                        fp[r], c_buf[slot][r], sc, _mm512_setzero_ps(), sa[r], 0.0f, 0.0f);
                }
            };

            if (slice_len == 1)
            {
                launch0(0);
                _tile_stored(0, c_buf[0][0], 64);
                drain(0, 0);
            }
            else if (slice_len >= 2)
            {
                prefetch_k(0);
                launch0(0);
                prefetch_k(1);
                launch1(1);
                _tile_stored(0, c_buf[0][0], 64);
                int bi = 2;
                for (; bi + 1 < slice_len; bi += 2)
                {
                    prefetch_k(bi + 0);
                    launch0(bi + 0);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi - 2);

                    prefetch_k(bi + 1);
                    launch1(bi + 1);
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(1, bi - 1);
                }
                if (bi < slice_len)
                {
                    prefetch_k(bi);
                    launch0(bi);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi - 2);

                    _tile_stored(0, c_buf[0][0], 64);
                    drain(1, bi - 1);
                    drain(0, bi);
                }
                else
                {
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi - 2);
                    drain(1, bi - 1);
                }
            }

            if (mode == PanelAccumModeAMX::FoldOrdered)
            {
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    if (r < m_tile_runtime)
                    {
                        const __m512 prev = _mm512_loadu_ps(dst_buf[r] + col);
                        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            _mm512_storeu_ps(dst_buf[r] + col, addOrderedAVX512(prev, fp[r]));
                        else
                            _mm512_storeu_ps(dst_buf[r] + col, _mm512_add_ps(prev, fp[r]));
                    }
                }
            }
            else
            {
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    if (r < m_tile_runtime)
                        _mm512_storeu_ps(dst_buf[r] + col, fp[r]);
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        inline void dispatchQ8DirectZTileAMX(
            const uint8_t *base_kb_start,
            size_t block_stride,
            size_t data_off,
            const int8_t *a_q8_tile,
            const float *sa_tile,
            int slice_len,
            int m_tile,
            int z,
            int prefetch_blocks,
            float (*dst_buf)[kPanelChunkColsAMX],
            PanelAccumModeAMX mode) noexcept
        {
            if (m_tile <= 4)
                consumeQ8DirectZTileAMX<Policy, 4>(
                    base_kb_start, block_stride, data_off, a_q8_tile, sa_tile, slice_len, m_tile, z, prefetch_blocks, dst_buf, mode);
            else if (m_tile == 5)
                consumeQ8DirectZTileAMX<Policy, 5>(
                    base_kb_start, block_stride, data_off, a_q8_tile, sa_tile, slice_len, 5, z, prefetch_blocks, dst_buf, mode);
            else if (m_tile == 6)
                consumeQ8DirectZTileAMX<Policy, 6>(
                    base_kb_start, block_stride, data_off, a_q8_tile, sa_tile, slice_len, 6, z, prefetch_blocks, dst_buf, mode);
            else if (m_tile <= 8)
                consumeQ8DirectZTileAMX<Policy, 8>(
                    base_kb_start, block_stride, data_off, a_q8_tile, sa_tile, slice_len, m_tile, z, prefetch_blocks, dst_buf, mode);
            else if (m_tile <= 12)
                consumeQ8DirectZTileAMX<Policy, 12>(
                    base_kb_start, block_stride, data_off, a_q8_tile, sa_tile, slice_len, m_tile, z, prefetch_blocks, dst_buf, mode);
            else
                consumeQ8DirectZTileAMX<Policy, 16>(
                    base_kb_start, block_stride, data_off, a_q8_tile, sa_tile, slice_len, m_tile, z, prefetch_blocks, dst_buf, mode);
        }

        template <CPUProjectionNumericalPolicy Policy, int FixedM, bool PreconvertedScales>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeQ8DirectTwoTermZTileAMX(
            const uint8_t *base_kb_start,
            size_t block_stride,
            size_t data_off,
            const float (*sc_z)[16],
            const int8_t *a_q8_tile, ///< [bpr][16][32]
            const float *sa_tile,    ///< [bpr][16]
            int bpr,
            int pair_rows_runtime,
            int z,
            int cols_in_chunk,
            int prefetch_blocks,
            float *output_tile,
            size_t output_ldc,
            size_t col_off,
            bool use_nt_store) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const int m_rows = pair_rows_runtime * 2;
            alignas(64) int32_t c_buf[2][16][16]; // 2 KiB L1d-hot
            if (m_rows < FixedM)
            {
                const __m512i z0 = _mm512_setzero_si512();
                for (int r = m_rows; r < FixedM; ++r)
                {
                    _mm512_store_si512(c_buf[0][r], z0);
                    _mm512_store_si512(c_buf[1][r], z0);
                }
            }
            const int col = z * 16;
            const size_t z_byte_off = static_cast<size_t>(z) * 64u;

            __m512 fp[FixedM];
#pragma GCC unroll 16
            for (int r = 0; r < FixedM; ++r)
                fp[r] = _mm512_setzero_ps();

            auto prefetch_k = [&](int k) __attribute__((always_inline)) {
                if constexpr (!PreconvertedScales)
                {
                    if (prefetch_blocks > 0 && k + prefetch_blocks < bpr)
                    {
                        const char *pf = reinterpret_cast<const char *>(
                            base_kb_start + static_cast<size_t>(k + prefetch_blocks) * block_stride + z_byte_off);
                        _mm_prefetch(pf + 0, _MM_HINT_T0);
                        _mm_prefetch(pf + 512, _MM_HINT_T0);
                        _mm_prefetch(pf + 1024, _MM_HINT_T0);
                        _mm_prefetch(pf + 1536, _MM_HINT_T0);
                    }
                }
            };
            auto launch0 = [&](int k) __attribute__((always_inline)) {
                const uint8_t *const u = base_kb_start + static_cast<size_t>(k) * block_stride;
                _tile_zero(0);
                _tile_loadd(4, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(5, u + z_byte_off, 256);
                _tile_dpbssd(0, 4, 5);
            };
            auto launch1 = [&](int k) __attribute__((always_inline)) {
                const uint8_t *const u = base_kb_start + static_cast<size_t>(k) * block_stride;
                _tile_zero(1);
                _tile_loadd(6, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(7, u + z_byte_off, 256);
                _tile_dpbssd(1, 6, 7);
            };
            auto drain = [&](int slot, int k) __attribute__((always_inline)) {
                const __m512 sc = [&]() noexcept -> __m512 {
                    if constexpr (PreconvertedScales)
                        return _mm512_load_ps(sc_z[k]);
                    else
                    {
                        const uint8_t *const u = base_kb_start + static_cast<size_t>(k) * block_stride;
                        return _mm512_cvtph_ps(_mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(reinterpret_cast<const uint16_t *>(u + data_off) + col)));
                    }
                }();
                const float *const sa = sa_tile + static_cast<size_t>(k) * 16u;
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    fp[r] = accumSingleScaleRowAMX<Policy, false, false>(
                        fp[r], c_buf[slot][r], sc, _mm512_setzero_ps(), sa[r], 0.0f, 0.0f);
                }
            };

            if (bpr > 0)
            {
                prefetch_k(0);
                launch0(0);
                int bi = 0;
                for (; bi + 2 < bpr; bi += 2)
                {
                    prefetch_k(bi + 1);
                    launch1(bi + 1);
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(0, bi + 0);

                    prefetch_k(bi + 2);
                    launch0(bi + 2);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(1, bi + 1);
                }
                if (bi + 1 < bpr)
                {
                    prefetch_k(bi + 1);
                    launch1(bi + 1);
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(0, bi + 0);

                    _tile_stored(1, c_buf[1][0], 64);
                    drain(1, bi + 1);
                }
                else
                {
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(0, bi + 0);
                }
            }

            const int valid_z = std::min(16, cols_in_chunk - col);
            const bool full_z = (valid_z == 16);
            const __mmask16 tail_mask = full_z
                ? static_cast<__mmask16>(0xFFFFu)
                : static_cast<__mmask16>((1u << static_cast<unsigned>(valid_z)) - 1u);
            const bool allow_nt = use_nt_store && (cols_in_chunk == kPanelChunkColsAMX);
            constexpr int kFixedPairs = FixedM / 2;
#pragma GCC unroll 8
            for (int p = 0; p < kFixedPairs; ++p)
            {
                if (p < pair_rows_runtime)
                {
                    const __m512 sum = _mm512_add_ps(fp[2 * p + 0], fp[2 * p + 1]);
                    float *const dst = output_tile + static_cast<size_t>(p) * output_ldc + col_off + static_cast<size_t>(col);
                    if (full_z)
                    {
                        if (allow_nt && ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u))
                            _mm512_stream_ps(dst, sum);
                        else
                            _mm512_storeu_ps(dst, sum);
                    }
                    else
                    {
                        _mm512_mask_storeu_ps(dst, tail_mask, sum);
                    }
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy, bool PreconvertedScales>
        inline void dispatchQ8DirectTwoTermZTileAMX(
            const uint8_t *base_kb_start,
            size_t block_stride,
            size_t data_off,
            const float (*sc_z)[16],
            const int8_t *a_q8_tile,
            const float *sa_tile,
            int bpr,
            int pair_rows,
            int z,
            int cols_in_chunk,
            int prefetch_blocks,
            float *output_tile,
            size_t output_ldc,
            size_t col_off,
            bool use_nt_store) noexcept
        {
            if (pair_rows <= 2)
                consumeQ8DirectTwoTermZTileAMX<Policy, 4, PreconvertedScales>(
                    base_kb_start, block_stride, data_off, sc_z, a_q8_tile, sa_tile, bpr, pair_rows, z, cols_in_chunk,
                    prefetch_blocks, output_tile, output_ldc, col_off, use_nt_store);
            else if (pair_rows <= 4)
                consumeQ8DirectTwoTermZTileAMX<Policy, 8, PreconvertedScales>(
                    base_kb_start, block_stride, data_off, sc_z, a_q8_tile, sa_tile, bpr, pair_rows, z, cols_in_chunk,
                    prefetch_blocks, output_tile, output_ldc, col_off, use_nt_store);
            else if (pair_rows <= 6)
                consumeQ8DirectTwoTermZTileAMX<Policy, 12, PreconvertedScales>(
                    base_kb_start, block_stride, data_off, sc_z, a_q8_tile, sa_tile, bpr, pair_rows, z, cols_in_chunk,
                    prefetch_blocks, output_tile, output_ldc, col_off, use_nt_store);
            else
                consumeQ8DirectTwoTermZTileAMX<Policy, 16, PreconvertedScales>(
                    base_kb_start, block_stride, data_off, sc_z, a_q8_tile, sa_tile, bpr, pair_rows, z, cols_in_chunk,
                    prefetch_blocks, output_tile, output_ldc, col_off, use_nt_store);
        }

        /**
         * @brief Ping-pong TwoTermQ8 consumer over a compact `stride = 64` `SingleZPanelViewAMX`.
         *
         * Supports both single-slice direct fused output (`init_from_buf=false, store_fused=true`)
         * and multi-slice large-K accumulation into a compact 16-col L1d-hot `partial_z_buf` before
         * fusing `primary + residual` directly to `output` on the final K-slice.
         */
        template <CPUProjectionNumericalPolicy Policy, int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeSingleScaleTwoTermZTileAMX(
            const SingleZPanelViewAMX &panel,
            const int8_t *a_q8_tile,
            const float *sa_tile,
            int panel_len,
            int pair_rows_runtime,
            int z,
            int cols_in_chunk,
            float (*partial_z_buf)[16],
            bool init_from_buf,
            bool store_fused,
            float *output_tile,
            size_t output_ldc,
            size_t col_off,
            bool use_nt_store) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const int m_rows = pair_rows_runtime * 2;
            alignas(64) int32_t c_buf[2][16][16];
            if (m_rows < FixedM)
            {
                const __m512i z0 = _mm512_setzero_si512();
                for (int r = m_rows; r < FixedM; ++r)
                {
                    _mm512_store_si512(c_buf[0][r], z0);
                    _mm512_store_si512(c_buf[1][r], z0);
                }
            }

            __m512 fp[FixedM];
#pragma GCC unroll 16
            for (int r = 0; r < FixedM; ++r)
                fp[r] = (init_from_buf && r < m_rows) ? _mm512_load_ps(partial_z_buf[r]) : _mm512_setzero_ps();

            auto launch0 = [&](int k) __attribute__((always_inline)) {
                _tile_zero(0);
                _tile_loadd(4, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(5, panel.q[k][0], 64);
                _tile_dpbssd(0, 4, 5);
            };
            auto launch1 = [&](int k) __attribute__((always_inline)) {
                _tile_zero(1);
                _tile_loadd(6, a_q8_tile + static_cast<size_t>(k) * 512u, 32);
                _tile_loadd(7, panel.q[k][0], 64);
                _tile_dpbssd(1, 6, 7);
            };
            auto drain = [&](int slot, int k) __attribute__((always_inline)) {
                const __m512 sc = _mm512_load_ps(panel.scale[k]);
                const float *const sa = sa_tile + static_cast<size_t>(k) * 16u;
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    fp[r] = accumSingleScaleRowAMX<Policy, false, false>(
                        fp[r], c_buf[slot][r], sc, _mm512_setzero_ps(), sa[r], 0.0f, 0.0f);
                }
            };

            if (panel_len > 0)
            {
                launch0(0);
                int bi = 0;
                for (; bi + 2 < panel_len; bi += 2)
                {
                    launch1(bi + 1);
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(0, bi + 0);

                    launch0(bi + 2);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(1, bi + 1);
                }
                if (bi + 1 < panel_len)
                {
                    launch1(bi + 1);
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(0, bi + 0);

                    _tile_stored(1, c_buf[1][0], 64);
                    drain(1, bi + 1);
                }
                else
                {
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(0, bi + 0);
                }
            }

            if (store_fused)
            {
                const int col = z * 16;
                const int valid_z = std::min(16, cols_in_chunk - col);
                const bool full_z = (valid_z == 16);
                const __mmask16 tail_mask = full_z
                    ? static_cast<__mmask16>(0xFFFFu)
                    : static_cast<__mmask16>((1u << static_cast<unsigned>(valid_z)) - 1u);
                const bool allow_nt = use_nt_store && (cols_in_chunk == kPanelChunkColsAMX);
                constexpr int kFixedPairs = FixedM / 2;
#pragma GCC unroll 8
                for (int p = 0; p < kFixedPairs; ++p)
                {
                    if (p < pair_rows_runtime)
                    {
                        const __m512 sum = _mm512_add_ps(fp[2 * p + 0], fp[2 * p + 1]);
                        float *const dst = output_tile + static_cast<size_t>(p) * output_ldc + col_off + static_cast<size_t>(col);
                        if (full_z)
                        {
                            if (allow_nt && ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u))
                                _mm512_stream_ps(dst, sum);
                            else
                                _mm512_storeu_ps(dst, sum);
                        }
                        else
                        {
                            _mm512_mask_storeu_ps(dst, tail_mask, sum);
                        }
                    }
                }
            }
            else
            {
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    if (r < m_rows)
                        _mm512_store_ps(partial_z_buf[r], fp[r]);
                }
            }
        }

        /** @brief L1d-hot VNNI tail for 1..2 TwoTermQ8 pairs (2..4 rows) on compact `SingleZPanelViewAMX`. */
        template <CPUProjectionNumericalPolicy Policy, int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeSingleScaleTwoTermZTileVNNITailAMX(
            const SingleZPanelViewAMX &panel,
            const int8_t *a_q8_tile,
            const float *sa_tile,
            int panel_len,
            int z,
            int cols_in_chunk,
            float (*partial_z_buf)[16],
            bool init_from_buf,
            bool store_fused,
            float *output_tile,
            size_t output_ldc,
            size_t col_off,
            bool use_nt_store) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const __m512i sign8 = _mm512_set1_epi8(static_cast<char>(-128));
            __m512 fp[FixedM];
#pragma GCC unroll 4
            for (int r = 0; r < FixedM; ++r)
                fp[r] = init_from_buf ? _mm512_load_ps(partial_z_buf[r]) : _mm512_setzero_ps();

            for (int bi = 0; bi < panel_len; ++bi)
            {
                __m512i dot[FixedM];
#pragma GCC unroll 4
                for (int r = 0; r < FixedM; ++r)
                    dot[r] = _mm512_setzero_si512();

                const int8_t *const a_blk_i8 = a_q8_tile + static_cast<size_t>(bi) * 512u;
                const int32_t *const a_blk = reinterpret_cast<const int32_t *>(a_blk_i8);
#pragma GCC unroll 8
                for (int g = 0; g < 8; ++g)
                {
                    const __m512i w = _mm512_xor_si512(_mm512_load_si512(panel.q[bi][g]), sign8);
#pragma GCC unroll 4
                    for (int r = 0; r < FixedM; ++r)
                        dot[r] = _mm512_dpbusd_epi32(dot[r], w, _mm512_set1_epi32(a_blk[r * 8 + g]));
                }
                const __m512 sc = _mm512_load_ps(panel.scale[bi]);
                const float *const sa = sa_tile + static_cast<size_t>(bi) * 16u;
#pragma GCC unroll 4
                for (int r = 0; r < FixedM; ++r)
                {
                    const int32_t sum_a = sum32SignedInt8AVX2(a_blk_i8 + static_cast<size_t>(r) * 32u);
                    dot[r] = _mm512_sub_epi32(dot[r], _mm512_set1_epi32(sum_a * 128));
                    fp[r] = accumSingleScaleDotAMX<Policy, false, false>(
                        fp[r], dot[r], sc, _mm512_setzero_ps(), sa[r], 0.0f, 0.0f);
                }
            }

            if (store_fused)
            {
                const int col = z * 16;
                const int valid_z = std::min(16, cols_in_chunk - col);
                const bool full_z = (valid_z == 16);
                const __mmask16 tail_mask = full_z
                    ? static_cast<__mmask16>(0xFFFFu)
                    : static_cast<__mmask16>((1u << static_cast<unsigned>(valid_z)) - 1u);
                const bool allow_nt = use_nt_store && (cols_in_chunk == kPanelChunkColsAMX);
                constexpr int kFixedPairs = FixedM / 2;
#pragma GCC unroll 2
                for (int p = 0; p < kFixedPairs; ++p)
                {
                    const __m512 sum = _mm512_add_ps(fp[2 * p + 0], fp[2 * p + 1]);
                    float *const dst = output_tile + static_cast<size_t>(p) * output_ldc + col_off + static_cast<size_t>(col);
                    if (full_z)
                    {
                        if (allow_nt && ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u))
                            _mm512_stream_ps(dst, sum);
                        else
                            _mm512_storeu_ps(dst, sum);
                    }
                    else
                    {
                        _mm512_mask_storeu_ps(dst, tail_mask, sum);
                    }
                }
            }
            else
            {
#pragma GCC unroll 4
                for (int r = 0; r < FixedM; ++r)
                    _mm512_store_ps(partial_z_buf[r], fp[r]);
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        inline void dispatchSingleScaleTwoTermZTileAMX(
            const SingleZPanelViewAMX &panel,
            const int8_t *a_q8_tile,
            const float *sa_tile,
            int panel_len,
            int pair_rows,
            int z,
            int cols_in_chunk,
            float (*partial_z_buf)[16],
            bool init_from_buf,
            bool store_fused,
            float *output_tile,
            size_t output_ldc,
            size_t col_off,
            bool use_nt_store) noexcept
        {
            if (pair_rows == 1)
                consumeSingleScaleTwoTermZTileVNNITailAMX<Policy, 2>(
                    panel, a_q8_tile, sa_tile, panel_len, z, cols_in_chunk,
                    partial_z_buf, init_from_buf, store_fused, output_tile, output_ldc, col_off, use_nt_store);
            else if (pair_rows == 2)
                consumeSingleScaleTwoTermZTileVNNITailAMX<Policy, 4>(
                    panel, a_q8_tile, sa_tile, panel_len, z, cols_in_chunk,
                    partial_z_buf, init_from_buf, store_fused, output_tile, output_ldc, col_off, use_nt_store);
            else if (pair_rows <= 4)
                consumeSingleScaleTwoTermZTileAMX<Policy, 8>(
                    panel, a_q8_tile, sa_tile, panel_len, pair_rows, z, cols_in_chunk,
                    partial_z_buf, init_from_buf, store_fused, output_tile, output_ldc, col_off, use_nt_store);
            else if (pair_rows <= 6)
                consumeSingleScaleTwoTermZTileAMX<Policy, 12>(
                    panel, a_q8_tile, sa_tile, panel_len, pair_rows, z, cols_in_chunk,
                    partial_z_buf, init_from_buf, store_fused, output_tile, output_ldc, col_off, use_nt_store);
            else
                consumeSingleScaleTwoTermZTileAMX<Policy, 16>(
                    panel, a_q8_tile, sa_tile, panel_len, pair_rows, z, cols_in_chunk,
                    partial_z_buf, init_from_buf, store_fused, output_tile, output_ldc, col_off, use_nt_store);
        }

        LLAMINAR_AMX_EXACT_NOINLINE void runQ8DirectTwoTermChunkAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *primary_base,
            const Q8_1Block *residual_base,
            const float *scale_pair_base,
            float *output,
            size_t output_ldc,
            int live_rows,
            int chunk,
            int cols_in_chunk,
            bool use_nt_store,
            const PrepackedAMXInputView *prepacked_a,
            bool output_is_chunk_local) noexcept
        {
            const int bpr = packed.blocks_per_row;
            const size_t col_off = output_is_chunk_local
                ? size_t{0}
                : static_cast<size_t>(chunk) * static_cast<size_t>(kPanelChunkColsAMX);
            if (bpr <= 0)
            {
                for (int r = 0; r < live_rows; ++r)
                    std::memset(output + static_cast<size_t>(r) * output_ldc + col_off, 0,
                                static_cast<size_t>(cols_in_chunk) * sizeof(float));
                return;
            }
            const int total_rows = live_rows * 2;
            const int num_ptiles = (live_rows + 7) >> 3;
            const int active_z = activeZSubchunks(cols_in_chunk);
            const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);

            const uint8_t *const w_start =
                packed.interleavedBase() +
                static_cast<size_t>(chunk) * static_cast<size_t>(bpr) * static_cast<size_t>(packed.interleaved_block_stride);
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t data_off = static_cast<size_t>(packed.data_stride);

            const bool use_prepacked =
                (prepacked_a != nullptr && prepacked_a->a_q8 != nullptr && prepacked_a->sa != nullptr &&
                 prepacked_a->total_rows >= total_rows && prepacked_a->k_blocks >= bpr);

            thread_local BandASliceScratch a_scratch;
            if (!use_prepacked)
            {
                a_scratch.ensure(num_ptiles, bpr, false, false);
                for (int pt = 0; pt < num_ptiles; ++pt)
                {
                    const int r0_pair = pt * 8;
                    const int pr = std::min(8, live_rows - r0_pair);
                    const size_t dst_blk = static_cast<size_t>(pt) * static_cast<size_t>(bpr);
                    packAMXTwoTermTile(
                        primary_base + static_cast<size_t>(r0_pair) * static_cast<size_t>(bpr),
                        residual_base + static_cast<size_t>(r0_pair) * static_cast<size_t>(bpr),
                        nullptr,
                        scale_pair_base ? (scale_pair_base + static_cast<size_t>(2 * r0_pair) * static_cast<size_t>(bpr)) : nullptr,
                        pr,
                        bpr,
                        a_scratch.a_q8.data() + dst_blk * 512u,
                        a_scratch.sa.data() + dst_blk * 16u,
                        nullptr, nullptr, nullptr, nullptr);
                }
            }

            const auto plan = computeAMXCacheTilingPlan(
                detectedCacheSizesAMX(), bpr, /*is_dual_scale=*/false, /*is_q8_direct=*/true);
            AMXTileScope tile_scope(AMXCfgKind::SingleScale, std::min(16, total_rows));

            if (num_ptiles >= 4)
            {
                // Multi-tile TwoTermQ8 (4+ pair-tiles, live_rows >= 25):
                // Pack 1-quarter contiguous stride-64 Q8 panels with pre-converted FP32 scales
                // of depth `plan.k_quarter_depth` (32 on 48 KiB L1d, 16 on 32 KiB / SMT-2) once per
                // K-slice, eliminating stride-256 L1d thrash and per-tile FP16 scale conversions.
                const int q_depth = plan.k_quarter_depth;
                const int band_pairs = std::max(8, (plan.outer_band_rows / 2) & ~7);
                alignas(64) uint8_t qpanel_raw[kMaxQuarterPanelDepthAMX * 576u];
                alignas(64) float partial_z_buf[kMaxOuterBandAMX_L2][16];

                for (int pb0 = 0; pb0 < live_rows; pb0 += band_pairs)
                {
                    const int b_pairs = std::min(band_pairs, live_rows - pb0);
                    const int pt_begin = pb0 >> 3;
                    const int b_ptiles = (b_pairs + 7) >> 3;

                    for (int z = 0; z < active_z; ++z)
                    {
                        for (int kb = 0; kb < bpr; kb += q_depth)
                        {
                            const int len = std::min(q_depth, bpr - kb);
                            SingleZPanelViewAMX zp = makeCompactSingleZPanelView(qpanel_raw, len, false);
                            packQ8DirectZPanelAMX(
                                w_start + static_cast<size_t>(kb) * block_stride,
                                block_stride, data_off, z, len, plan.prefetch_blocks, zp);

                            const bool init_from_buf = (kb > 0);
                            const bool store_fused = (kb + len >= bpr);
                            for (int lpt = 0; lpt < b_ptiles; ++lpt)
                            {
                                const int pt = pt_begin + lpt;
                                const int r0_pair = pt * 8;
                                const int pr = std::min(8, live_rows - r0_pair);
                                const int8_t *a_ptr = nullptr;
                                const float *sa_ptr = nullptr;
                                if (use_prepacked)
                                {
                                    const int gt = pt + prepacked_a->row_tile_offset;
                                    const size_t blk_off =
                                        static_cast<size_t>(gt) * static_cast<size_t>(prepacked_a->k_blocks) +
                                        static_cast<size_t>(kb);
                                    a_ptr = prepacked_a->a_q8 + blk_off * 512u;
                                    sa_ptr = prepacked_a->sa + blk_off * 16u;
                                }
                                else
                                {
                                    const size_t blk_off =
                                        static_cast<size_t>(pt) * static_cast<size_t>(bpr) + static_cast<size_t>(kb);
                                    a_ptr = a_scratch.a_q8.data() + blk_off * 512u;
                                    sa_ptr = a_scratch.sa.data() + blk_off * 16u;
                                }
                                float *const out_tile = output + static_cast<size_t>(r0_pair) * output_ldc;
                                float (*const pz)[16] = partial_z_buf + static_cast<size_t>(lpt * 16);
                                if (gpu_aligned)
                                    dispatchSingleScaleTwoTermZTileAMX<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                                        zp, a_ptr, sa_ptr, len, pr, z, cols_in_chunk, pz, init_from_buf, store_fused,
                                        out_tile, output_ldc, col_off, use_nt_store);
                                else
                                    dispatchSingleScaleTwoTermZTileAMX<CPUProjectionNumericalPolicy::BackendNative>(
                                        zp, a_ptr, sa_ptr, len, pr, z, cols_in_chunk, pz, init_from_buf, store_fused,
                                        out_tile, output_ldc, col_off, use_nt_store);
                            }
                        }
                    }
                }
                return;
            }

            // Small-tile TwoTermQ8 (1..3 pair-tiles, live_rows <= 24): zero weight copies with ping-pong
            // TMUL/AVX-512 overlap and a single hoisted LDTILECFG (exact mr for live_rows <= 8, 16 for 9..24).
            for (int z = 0; z < active_z; ++z)
            {
                for (int pt = 0; pt < num_ptiles; ++pt)
                {
                    const int r0_pair = pt * 8;
                    const int pr = std::min(8, live_rows - r0_pair);
                    const int8_t *a_ptr = nullptr;
                    const float *sa_ptr = nullptr;
                    if (use_prepacked)
                    {
                        const int gt = pt + prepacked_a->row_tile_offset;
                        const size_t blk_off = static_cast<size_t>(gt) * static_cast<size_t>(prepacked_a->k_blocks);
                        a_ptr = prepacked_a->a_q8 + blk_off * 512u;
                        sa_ptr = prepacked_a->sa + blk_off * 16u;
                    }
                    else
                    {
                        const size_t blk_off = static_cast<size_t>(pt) * static_cast<size_t>(bpr);
                        a_ptr = a_scratch.a_q8.data() + blk_off * 512u;
                        sa_ptr = a_scratch.sa.data() + blk_off * 16u;
                    }
                    float *const out_tile = output + static_cast<size_t>(r0_pair) * output_ldc;
                    if (gpu_aligned)
                        dispatchQ8DirectTwoTermZTileAMX<CPUProjectionNumericalPolicy::GPUAlignedExpert, false>(
                            w_start, block_stride, data_off, nullptr, a_ptr, sa_ptr, bpr, pr, z,
                            cols_in_chunk, plan.prefetch_blocks, out_tile, output_ldc, col_off, use_nt_store);
                    else
                        dispatchQ8DirectTwoTermZTileAMX<CPUProjectionNumericalPolicy::BackendNative, false>(
                            w_start, block_stride, data_off, nullptr, a_ptr, sa_ptr, bpr, pr, z,
                            cols_in_chunk, plan.prefetch_blocks, out_tile, output_ldc, col_off, use_nt_store);
                }
            }
        }

        // =====================================================================
        // Drivers: Quarter-Major Contiguous Q8_Direct & Compact SingleScale
        // =====================================================================

        LLAMINAR_AMX_EXACT_NOINLINE void runQ8DirectRangeAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkColsAMX],
            int chunk,
            int kb_range_begin,
            int kb_range_end,
            int k_tiles,
            int bpt,
            const float *const *scale_ptrs,
            int cols,
            const PrepackedAMXInputView *prepacked_a) noexcept
        {
            const int range_blocks = kb_range_end - kb_range_begin;
            const auto &cache = detectedCacheSizesAMX();
            const auto plan = computeAMXCacheTilingPlan(
                cache, range_blocks, /*is_dual_scale=*/false, /*is_q8_direct=*/true);
            const int q_depth = plan.k_quarter_depth;
            const size_t per_row_slice_bytes =
                static_cast<size_t>(q_depth) * 36u + kPanelChunkColsAMX * sizeof(float);
            const int outer_band = std::clamp(
                (static_cast<int>((cache.l2_bytes / 2u) / per_row_slice_bytes) / 16) * 16,
                plan.outer_band_rows, 512);
            const int active_z = activeZSubchunks(cols);
            const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);

            const uint8_t *const base_root = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t data_off = static_cast<size_t>(packed.data_stride);

            const bool use_prepacked =
                (prepacked_a != nullptr && prepacked_a->a_q8 != nullptr && prepacked_a->sa != nullptr &&
                 prepacked_a->total_rows >= strip_rows && prepacked_a->k_blocks >= kb_range_end);

            thread_local BandASliceScratch a_scratch;
            thread_local std::vector<AlignedPanelChunkRowAMX> q8_part_buf;
            AMXTileScope tile_scope(AMXCfgKind::SingleScale, std::min(16, strip_rows));
            const int parts = std::max(1, k_tiles);
            const int total_tiles = (strip_rows + 15) >> 4;

            // Multi-tile Q8_Direct (4+ tiles, M >= 49):
            // Pack compact 1-quarter contiguous stride-64 panels with pre-converted FP32 scales
            // of depth `q_depth` (32 on 48 KiB L1d, 48 on 64 KiB, 16 on 32 KiB / SMT-2) once per
            // K-slice — amortizes the 512 B/block copy over >=4 tiles and eliminates stride-256 thrash.
            if (total_tiles >= 4)
            {
                alignas(64) uint8_t qpanel_raw[kMaxQuarterPanelDepthAMX * 576u];
                for (int b0 = 0; b0 < strip_rows; b0 += outer_band)
                {
                    const int band_rows = std::min(outer_band, strip_rows - b0);
                    const int num_tiles = (band_rows + 15) >> 4;
                    const Q8_1Block *const *band_rows_ptr = row_ptrs ? (row_ptrs + b0) : nullptr;
                    const float *const *band_scales_ptr = scale_ptrs ? (scale_ptrs + b0) : nullptr;
                    float (*band_out)[kPanelChunkColsAMX] = out_buf + b0;

                    auto run_q8_slice = [&](int kb, int len, float (*dst)[kPanelChunkColsAMX], PanelAccumModeAMX mode) {
                        if (!use_prepacked)
                        {
                            packBandASliceAMX<false, false, false>(
                                band_rows_ptr, nullptr, band_scales_ptr,
                                band_rows, 16, kb, len, a_scratch);
                        }
                        const uint8_t *const w_start =
                            base_root + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                        SingleZPanelViewAMX zp = makeCompactSingleZPanelView(qpanel_raw, len, false);
                        for (int z = 0; z < active_z; ++z)
                        {
                            packQ8DirectZPanelAMX(w_start, block_stride, data_off, z, len, plan.prefetch_blocks, zp);
                            const int col_off = z * 16;
                            for (int t = 0; t < num_tiles; ++t)
                            {
                                const int r0 = t * 16;
                                const int m_tile = std::min(16, band_rows - r0);
                                const int8_t *a_ptr = nullptr;
                                const float *sa_ptr = nullptr;
                                if (use_prepacked)
                                {
                                    const int gt = ((b0 + r0) >> 4) + prepacked_a->row_tile_offset;
                                    const size_t blk_off =
                                        static_cast<size_t>(gt) * static_cast<size_t>(prepacked_a->k_blocks) +
                                        static_cast<size_t>(kb);
                                    a_ptr = prepacked_a->a_q8 + blk_off * 512u;
                                    sa_ptr = prepacked_a->sa + blk_off * 16u;
                                }
                                else
                                {
                                    const size_t blk_off = static_cast<size_t>(t) * static_cast<size_t>(len);
                                    a_ptr = a_scratch.a_q8.data() + blk_off * 512u;
                                    sa_ptr = a_scratch.sa.data() + blk_off * 16u;
                                }
                                if (gpu_aligned)
                                    dispatchSingleScaleZTileAMX<CPUProjectionNumericalPolicy::GPUAlignedExpert, false, false, false>(
                                        zp, a_ptr, sa_ptr, nullptr, nullptr, len, m_tile, col_off, dst + r0, mode);
                                else
                                    dispatchSingleScaleZTileAMX<CPUProjectionNumericalPolicy::BackendNative, false, false, false>(
                                        zp, a_ptr, sa_ptr, nullptr, nullptr, len, m_tile, col_off, dst + r0, mode);
                            }
                        }
                    };

                    for (int kt = 0; kt < parts; ++kt)
                    {
                        const int kb_start = (k_tiles <= 1) ? kb_range_begin : std::min(kb_range_begin + kt * bpt, kb_range_end);
                        const int kb_end = (k_tiles <= 1) ? kb_range_end : std::min(kb_start + bpt, kb_range_end);
                        if (kb_start >= kb_end)
                        {
                            if (kt == 0)
                            {
                                for (int r = 0; r < band_rows; ++r)
                                    std::memset(band_out[r], 0, static_cast<size_t>(active_z) * 16u * sizeof(float));
                            }
                            else if (gpu_aligned)
                            {
                                const __m512 z = _mm512_setzero_ps();
                                for (int r = 0; r < band_rows; ++r)
                                    for (int zi = 0; zi < active_z; ++zi)
                                        _mm512_storeu_ps(band_out[r] + zi * 16, addOrderedAVX512(_mm512_loadu_ps(band_out[r] + zi * 16), z));
                            }
                            continue;
                        }
                        const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= q_depth);
                        if (kt == 0 || can_fold_direct)
                        {
                            for (int kb = kb_start; kb < kb_end; kb += q_depth)
                            {
                                const int end = std::min(kb + q_depth, kb_end);
                                const PanelAccumModeAMX mode = can_fold_direct
                                    ? PanelAccumModeAMX::FoldOrdered
                                    : ((kb > kb_start) ? PanelAccumModeAMX::Accumulate : PanelAccumModeAMX::Write);
                                run_q8_slice(kb, end - kb, band_out, mode);
                            }
                        }
                        else
                        {
                            if (q8_part_buf.size() < static_cast<size_t>(band_rows))
                                q8_part_buf.resize(static_cast<size_t>(band_rows));
                            auto *part_ptr = reinterpret_cast<float (*)[kPanelChunkColsAMX]>(q8_part_buf.data());
                            for (int kb = kb_start; kb < kb_end; kb += q_depth)
                            {
                                const int end = std::min(kb + q_depth, kb_end);
                                run_q8_slice(kb, end - kb, part_ptr,
                                             (kb > kb_start) ? PanelAccumModeAMX::Accumulate : PanelAccumModeAMX::Write);
                            }
                            for (int r = 0; r < band_rows; ++r)
                            {
                                for (int zi = 0; zi < active_z; ++zi)
                                {
                                    const int c = zi * 16;
                                    const __m512 a = _mm512_loadu_ps(band_out[r] + c);
                                    const __m512 b = _mm512_loadu_ps(part_ptr[r] + c);
                                    _mm512_storeu_ps(band_out[r] + c, gpu_aligned ? addOrderedAVX512(a, b) : _mm512_add_ps(a, b));
                                }
                            }
                        }
                    }
                }
                return;
            }

            // Small-tile Q8_Direct (1..3 tiles, M <= 48): zero weight copies with ping-pong TMUL/AVX-512 overlap
            // and a single hoisted LDTILECFG (exact fractional mr for M <= 16, constant 16 for M in 17..48).
            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? kb_range_begin : std::min(kb_range_begin + kt * bpt, kb_range_end);
                const int kb_end = (k_tiles <= 1) ? kb_range_end : std::min(kb_start + bpt, kb_range_end);
                const int len = kb_end - kb_start;
                if (len <= 0)
                {
                    if (kt == 0)
                    {
                        for (int r = 0; r < strip_rows; ++r)
                            std::memset(out_buf[r], 0, static_cast<size_t>(active_z) * 16u * sizeof(float));
                    }
                    else if (gpu_aligned)
                    {
                        const __m512 z = _mm512_setzero_ps();
                        for (int r = 0; r < strip_rows; ++r)
                            for (int zi = 0; zi < active_z; ++zi)
                                _mm512_storeu_ps(out_buf[r] + zi * 16, addOrderedAVX512(_mm512_loadu_ps(out_buf[r] + zi * 16), z));
                    }
                    continue;
                }
                if (!use_prepacked)
                {
                    packBandASliceAMX<false, false, false>(
                        row_ptrs, nullptr, scale_ptrs, strip_rows, 16, kb_start, len, a_scratch);
                }
                const uint8_t *const w_start = base_root + (chunk_origin + static_cast<size_t>(kb_start)) * block_stride;
                const PanelAccumModeAMX mode = (kt == 0) ? PanelAccumModeAMX::Write : PanelAccumModeAMX::FoldOrdered;
                for (int z = 0; z < active_z; ++z)
                {
                    for (int t = 0; t < total_tiles; ++t)
                    {
                        const int r0 = t * 16;
                        const int m_tile = std::min(16, strip_rows - r0);
                        const int8_t *a_ptr = nullptr;
                        const float *sa_ptr = nullptr;
                        if (use_prepacked)
                        {
                            const int gt = t + prepacked_a->row_tile_offset;
                            const size_t blk_off =
                                static_cast<size_t>(gt) * static_cast<size_t>(prepacked_a->k_blocks) +
                                static_cast<size_t>(kb_start);
                            a_ptr = prepacked_a->a_q8 + blk_off * 512u;
                            sa_ptr = prepacked_a->sa + blk_off * 16u;
                        }
                        else
                        {
                            const size_t blk_off = static_cast<size_t>(t) * static_cast<size_t>(len);
                            a_ptr = a_scratch.a_q8.data() + blk_off * 512u;
                            sa_ptr = a_scratch.sa.data() + blk_off * 16u;
                        }
                        if (gpu_aligned)
                            dispatchQ8DirectZTileAMX<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                                w_start, block_stride, data_off, a_ptr, sa_ptr, len, m_tile, z, plan.prefetch_blocks, out_buf + r0, mode);
                        else
                            dispatchQ8DirectZTileAMX<CPUProjectionNumericalPolicy::BackendNative>(
                                w_start, block_stride, data_off, a_ptr, sa_ptr, len, m_tile, z, plan.prefetch_blocks, out_buf + r0, mode);
                    }
                }
            }
        }

        template <PanelCodebookKindAMX Kind>
        inline void prefetchSingleScaleSliceQuarterAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int next_kb,
            int next_end,
            int z,
            int active_z) noexcept
        {
            if (next_kb >= next_end || active_z <= 0)
                return;
            if constexpr (Kind == PanelCodebookKindAMX::Q4_0 ||
                          Kind == PanelCodebookKindAMX::Q4_1 ||
                          Kind == PanelCodebookKindAMX::IQ4_NL ||
                          Kind == PanelCodebookKindAMX::Q5_0 ||
                          Kind == PanelCodebookKindAMX::Q5_1 ||
                          Kind == PanelCodebookKindAMX::Q2_0 ||
                          Kind == PanelCodebookKindAMX::MXFP4)
            {
                const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
                const size_t total_bytes = static_cast<size_t>(next_end - next_kb) * block_stride;
                const char *const base = reinterpret_cast<const char *>(
                    packed.interleavedBase() +
                    (static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row) +
                     static_cast<size_t>(next_kb)) * block_stride);
                const size_t q_beg = (total_bytes * static_cast<size_t>(z)) / static_cast<size_t>(active_z);
                const size_t q_end = (total_bytes * static_cast<size_t>(z + 1)) / static_cast<size_t>(active_z);
                for (size_t off = q_beg; off < q_end; off += 128u)
                    _mm_prefetch(base + off, _MM_HINT_T1);
            }
            else
            {
                constexpr int CB =
                    (Kind == PanelCodebookKindAMX::Q4_K)    ? 5  :
                    (Kind == PanelCodebookKindAMX::Q5_K)    ? 7  :
                    (Kind == PanelCodebookKindAMX::IQ4_XS)  ? 4  :
                    (Kind == PanelCodebookKindAMX::IQ3_S)   ? 11 :
                    (Kind == PanelCodebookKindAMX::IQ3_XXS) ? 12 :
                    (Kind == PanelCodebookKindAMX::IQ2_XXS) ? 15 : 16;
                constexpr auto enc =
                    (Kind == PanelCodebookKindAMX::Q4_K)   ? CPUNativeQuantisedEncoding::Q4KSuperblockCoded :
                    (Kind == PanelCodebookKindAMX::IQ4_XS) ? CPUNativeQuantisedEncoding::NibbleLUTSourceScale :
                                                             CPUNativeQuantisedEncoding::CompactMultiScale;
                constexpr bool is_affine = (Kind == PanelCodebookKindAMX::Q4_K || Kind == PanelCodebookKindAMX::Q5_K);
                constexpr auto geom = preparedBlockGeometry(enc, is_affine, CB, 0);
                const auto geo = packed.geometry();
                const auto *const root = packed.interleavedBase() + geo.rowBytes() * chunk;
                const int sb_end = std::min(next_end, static_cast<int>(geo.superblockEnd(next_kb)));
                if (z == 0)
                {
                    const char *const hdr = reinterpret_cast<const char *>(root + geo.headerOffset(0, next_kb));
                    _mm_prefetch(hdr, _MM_HINT_T1);
                    _mm_prefetch(hdr + 128, _MM_HINT_T1);
                }
                const size_t total_bytes = static_cast<size_t>(sb_end - next_kb) * geom.block_stride;
                const char *const base = reinterpret_cast<const char *>(root + geo.blockOffset(0, next_kb));
                const size_t q_beg = (total_bytes * static_cast<size_t>(z)) / static_cast<size_t>(active_z);
                const size_t q_end = (total_bytes * static_cast<size_t>(z + 1)) / static_cast<size_t>(active_z);
                for (size_t off = q_beg; off < q_end; off += 128u)
                    _mm_prefetch(base + off, _MM_HINT_T1);
            }
        }

        template <PanelCodebookKindAMX Kind>
        LLAMINAR_AMX_EXACT_NOINLINE void runSingleScaleRangeAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkColsAMX],
            int chunk,
            int kb_range_begin,
            int kb_range_end,
            int k_tiles,
            int bpt,
            const float *const *scale_ptrs,
            int cols,
            const PrepackedAMXInputView *prepacked_a) noexcept
        {
            constexpr bool HasMin =
                (Kind == PanelCodebookKindAMX::Q4_K ||
                 Kind == PanelCodebookKindAMX::Q5_K ||
                 Kind == PanelCodebookKindAMX::Q4_1 ||
                 Kind == PanelCodebookKindAMX::Q5_1 ||
                 Kind == PanelCodebookKindAMX::IQ1_S);
            constexpr bool ExactMultiScaleFP =
                (Kind == PanelCodebookKindAMX::IQ3_XXS ||
                 Kind == PanelCodebookKindAMX::IQ2_XXS ||
                 Kind == PanelCodebookKindAMX::IQ1_S);
            constexpr bool WeightsNonNegative =
                (Kind == PanelCodebookKindAMX::Q4_K ||
                 Kind == PanelCodebookKindAMX::Q5_K ||
                 Kind == PanelCodebookKindAMX::Q4_1 ||
                 Kind == PanelCodebookKindAMX::Q5_1);

            const int range_blocks = kb_range_end - kb_range_begin;
            const auto &cache = detectedCacheSizesAMX();
            const auto plan = computeAMXCacheTilingPlan(
                cache, range_blocks, /*is_dual_scale=*/false, /*is_q8_direct=*/false);
            const int part_blocks = (k_tiles <= 1) ? range_blocks : std::min(bpt, range_blocks);
            // Quarter-major only wins when a partition exceeds the all-z L1d depth (part_blocks > k_slice_depth)
            // AND enough tiles (strip_rows > 64) amortize 4 separate z passes while out_buf grows beyond L1d.
            const bool use_quarter_major = (strip_rows > 64) && (part_blocks > plan.k_slice_depth);
            const int slice_depth = use_quarter_major ? plan.k_quarter_depth : plan.k_slice_depth;
            const size_t per_row_slice_bytes =
                static_cast<size_t>(slice_depth) * 36u + kPanelChunkColsAMX * sizeof(float);
            const int outer_band = std::clamp(
                (static_cast<int>((cache.l2_bytes / 2u) / per_row_slice_bytes) / 16) * 16,
                plan.outer_band_rows, 512);
            const int active_z = activeZSubchunks(cols);
            const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);

            const bool use_prepacked =
                (prepacked_a != nullptr && prepacked_a->a_q8 != nullptr && prepacked_a->sa != nullptr &&
                 (!HasMin || (prepacked_a->sum_f != nullptr && prepacked_a->sum_sa != nullptr)) &&
                 prepacked_a->total_rows >= strip_rows && prepacked_a->k_blocks >= kb_range_end);

            // Compact stack buffer with ZERO dead padding between q[len-1], scale[0], and min[0]:
            // - Quarter-major (M > 64 & part_blocks > k_slice_depth): 1 quarter at Depth=32 on 48 KiB L1d = 20 KiB
            //   pinned across row strips (4x fewer out_buf reloads vs Depth=8).
            // - All-z 1-pass (M <= 64 or short partition): 4 quarters at Depth=8 = 20 KiB linear sequential DRAM unpack.
            alignas(64) uint8_t panel_raw[std::max(
                static_cast<size_t>(kMaxQuarterPanelDepthAMX) * 640u,
                4u * static_cast<size_t>(kMaxPanelDepthAMX) * 640u)];
            thread_local BandASliceScratch a_scratch;
            thread_local std::vector<AlignedPanelChunkRowAMX> part_buf;

            // Configure tile rows ONCE: exact fractional mr for single-tile (M <= 16), constant 16 for
            // multi-tile (M > 16) to avoid serializing LDTILECFG pipeline flushes between full & tail tiles.
            AMXTileScope tile_scope(AMXCfgKind::SingleScale, std::min(16, strip_rows));
            const int parts = std::max(1, k_tiles);

            const int total_chunks = (packed.N + 63) / 64;
            const bool can_fuse_small_bpt =
                (k_tiles > 1 && bpt > 0 && bpt < slice_depth && !use_quarter_major && range_blocks > 0);

            for (int b0 = 0; b0 < strip_rows; b0 += outer_band)
            {
                const int band_rows = std::min(outer_band, strip_rows - b0);
                const int num_tiles = (band_rows + 15) >> 4;
                const Q8_1Block *const *band_rows_ptr = row_ptrs ? (row_ptrs + b0) : nullptr;
                const float *const *band_scales_ptr = scale_ptrs ? (scale_ptrs + b0) : nullptr;
                float (*band_out)[kPanelChunkColsAMX] = out_buf + b0;

                auto run_slice = [&](int kb, int len, float (*dst)[kPanelChunkColsAMX],
                                     PanelAccumModeAMX mode, int fused_bpt = 0,
                                     bool is_first_group = true, bool append_zero_tail = false) {
                    if (!use_prepacked)
                    {
                        packBandASliceAMX<HasMin, false, false>(
                            band_rows_ptr, nullptr, band_scales_ptr,
                            band_rows, 16, kb, len, a_scratch);
                    }
                    const int next_kb = kb + len;
                    const int next_end = std::min(next_kb + slice_depth, kb_range_end);

                    auto consume_z = [&](const SingleZPanelViewAMX &zp, int z) {
                        if (next_kb < next_end)
                            prefetchSingleScaleSliceQuarterAMX<Kind>(packed, chunk, next_kb, next_end, z, active_z);
                        else if (chunk + 1 < total_chunks)
                            prefetchSingleScaleSliceQuarterAMX<Kind>(packed, chunk + 1, 0, std::min(slice_depth, packed.blocks_per_row), z, active_z);
                        const int col_off = z * 16;
                        for (int t = 0; t < num_tiles; ++t)
                        {
                            const int r0 = t * 16;
                            const int m_tile = std::min(16, band_rows - r0);
                            const int8_t *a_ptr = nullptr;
                            const float *sa_ptr = nullptr;
                            const float *sf_ptr = nullptr;
                            const float *ssa_ptr = nullptr;
                            if (use_prepacked)
                            {
                                const int gt = ((b0 + r0) >> 4) + prepacked_a->row_tile_offset;
                                const size_t blk_off = static_cast<size_t>(gt) * static_cast<size_t>(prepacked_a->k_blocks) + static_cast<size_t>(kb);
                                a_ptr = prepacked_a->a_q8 + blk_off * 512u;
                                sa_ptr = prepacked_a->sa + blk_off * 16u;
                                sf_ptr = HasMin ? (prepacked_a->sum_f + blk_off * 16u) : nullptr;
                                ssa_ptr = HasMin ? (prepacked_a->sum_sa + blk_off * 16u) : nullptr;
                            }
                            else
                            {
                                const size_t blk_off = static_cast<size_t>(t) * static_cast<size_t>(len);
                                a_ptr = a_scratch.a_q8.data() + blk_off * 512u;
                                sa_ptr = a_scratch.sa.data() + blk_off * 16u;
                                sf_ptr = HasMin ? (a_scratch.sum_f.data() + blk_off * 16u) : nullptr;
                                ssa_ptr = HasMin ? (a_scratch.sum_sa.data() + blk_off * 16u) : nullptr;
                            }

                            if (fused_bpt > 0)
                            {
                                if (gpu_aligned)
                                    dispatchSingleScaleZTileFusedBptAMX<CPUProjectionNumericalPolicy::GPUAlignedExpert, HasMin, ExactMultiScaleFP, WeightsNonNegative>(
                                        zp, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst + r0,
                                        is_first_group, fused_bpt, append_zero_tail);
                                else
                                    dispatchSingleScaleZTileFusedBptAMX<CPUProjectionNumericalPolicy::BackendNative, HasMin, ExactMultiScaleFP, WeightsNonNegative>(
                                        zp, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst + r0,
                                        is_first_group, fused_bpt, append_zero_tail);
                            }
                            else
                            {
                                if (gpu_aligned)
                                    dispatchSingleScaleZTileAMX<CPUProjectionNumericalPolicy::GPUAlignedExpert, HasMin, ExactMultiScaleFP, WeightsNonNegative>(
                                        zp, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst + r0, mode);
                                else
                                    dispatchSingleScaleZTileAMX<CPUProjectionNumericalPolicy::BackendNative, HasMin, ExactMultiScaleFP, WeightsNonNegative>(
                                        zp, a_ptr, sa_ptr, sf_ptr, ssa_ptr, len, m_tile, col_off, dst + r0, mode);
                            }
                        }
                    };

                    if (use_quarter_major)
                    {
                        SingleZPanelViewAMX zp = makeCompactSingleZPanelView(panel_raw, len, HasMin);
                        for (int z = 0; z < active_z; ++z)
                        {
                            packSingleScalePanelRangeAMX<Kind, true>(
                                packed, chunk, z, z + 1, kb, kb + len, plan.prefetch_blocks, &zp);
                            consume_z(zp, z);
                        }
                    }
                    else
                    {
                        const size_t stride_z = static_cast<size_t>(len) * (HasMin ? 640u : 576u);
                        SingleZPanelViewAMX z_views[4];
                        for (int z = 0; z < active_z; ++z)
                            z_views[z] = makeCompactSingleZPanelView(panel_raw + static_cast<size_t>(z) * stride_z, len, HasMin);
                        packSingleScalePanelRangeAMX<Kind, false>(
                            packed, chunk, 0, active_z, kb, kb + len, plan.prefetch_blocks, z_views);
                        for (int z = 0; z < active_z; ++z)
                            consume_z(z_views[z], z);
                    }
                };

                if (can_fuse_small_bpt)
                {
                    const int fused_kb_end = std::min(kb_range_end, kb_range_begin + parts * bpt);
                    const int active_parts = (fused_kb_end - kb_range_begin + bpt - 1) / bpt;
                    const bool has_empty_tail = (active_parts < parts);
                    const int group_blocks = std::max(bpt, (slice_depth / bpt) * bpt);
                    for (int kb = kb_range_begin; kb < fused_kb_end; kb += group_blocks)
                    {
                        const int len = std::min(group_blocks, fused_kb_end - kb);
                        const bool is_first = (kb == kb_range_begin);
                        const bool append_z = has_empty_tail && (kb + len >= fused_kb_end);
                        run_slice(kb, len, band_out, PanelAccumModeAMX::Write, bpt, is_first, append_z);
                    }
                    continue;
                }

                for (int kt = 0; kt < parts; ++kt)
                {
                    const int kb_start = (k_tiles <= 1) ? kb_range_begin : std::min(kb_range_begin + kt * bpt, kb_range_end);
                    const int kb_end = (k_tiles <= 1) ? kb_range_end : std::min(kb_start + bpt, kb_range_end);
                    if (kb_start >= kb_end)
                    {
                        if (kt == 0)
                        {
                            for (int r = 0; r < band_rows; ++r)
                                std::memset(band_out[r], 0, static_cast<size_t>(active_z) * 16u * sizeof(float));
                            break;
                        }
                        if (gpu_aligned)
                        {
                            const __m512 z = _mm512_setzero_ps();
                            for (int r = 0; r < band_rows; ++r)
                                for (int zi = 0; zi < active_z; ++zi)
                                    _mm512_storeu_ps(band_out[r] + zi * 16, addOrderedAVX512(_mm512_loadu_ps(band_out[r] + zi * 16), z));
                        }
                        break;
                    }
                    const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= slice_depth);
                    if (kt == 0 || can_fold_direct)
                    {
                        for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                        {
                            const int end = std::min(kb + slice_depth, kb_end);
                            const PanelAccumModeAMX mode = can_fold_direct
                                ? PanelAccumModeAMX::FoldOrdered
                                : ((kb > kb_start) ? PanelAccumModeAMX::Accumulate : PanelAccumModeAMX::Write);
                            run_slice(kb, end - kb, band_out, mode);
                        }
                    }
                    else
                    {
                        if (part_buf.size() < static_cast<size_t>(band_rows))
                            part_buf.resize(static_cast<size_t>(band_rows));
                        auto *part_ptr = reinterpret_cast<float (*)[kPanelChunkColsAMX]>(part_buf.data());
                        for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                        {
                            const int end = std::min(kb + slice_depth, kb_end);
                            run_slice(kb, end - kb, part_ptr,
                                      (kb > kb_start) ? PanelAccumModeAMX::Accumulate : PanelAccumModeAMX::Write);
                        }
                        for (int r = 0; r < band_rows; ++r)
                        {
                            for (int zi = 0; zi < active_z; ++zi)
                            {
                                const int c = zi * 16;
                                const __m512 a = _mm512_loadu_ps(band_out[r] + c);
                                const __m512 b = _mm512_loadu_ps(part_ptr[r] + c);
                                _mm512_storeu_ps(band_out[r] + c, gpu_aligned ? addOrderedAVX512(a, b) : _mm512_add_ps(a, b));
                            }
                        }
                    }
                }
            }
        }

        // =====================================================================
        // 1-z Dual-Scale Weight Packers & Zero-Spill Consumer
        // =====================================================================

        enum class DualScaleExtraKindAMX : uint8_t
        {
            None = 0,
            Q2KEmin = 1,
            IQ1MSigns = 2,
        };

        template <PanelCodebookKindAMX Kind>
        LLAMINAR_AMX_EXACT_NOINLINE void packDualScaleZPanelAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int z,
            int kb_begin,
            int kb_end,
            int prefetch_blocks,
            DualZPanelAMX &panel) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const int col = z * 16;
            if constexpr (Kind == PanelCodebookKindAMX::Q6_K)
            {
                const auto geo = packed.geometry();
                const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;
                const __m512i nibble_mask = _mm512_set1_epi8(0x0F);
                const __m512i v10 = _mm512_set1_epi8(0x10);
                const __m512i v20 = _mm512_set1_epi8(0x20);
                const __m512i sub_32 = _mm512_set1_epi8(32);

                int out_base = 0;
                for (int first = kb_begin; first < kb_end;)
                {
                    const int last = std::min(kb_end, static_cast<int>(geo.superblockEnd(first)));
                    const int sb_len = last - first;
                    const uint8_t *const header = root + geo.headerOffset(0, first);
                    const __m512 base_f32 = _mm512_cvtph_ps(_mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(reinterpret_cast<const uint16_t *>(header) + col)));

                    for (int bi = 0; bi < sb_len; ++bi)
                    {
                        const int dst_bi = out_base + bi;
                        const int kb = first + bi;
                        const uint8_t *const unit = root + geo.blockOffset(0, kb);
                        if (bi + prefetch_blocks < sb_len)
                        {
                            const char *pf = reinterpret_cast<const char *>(root + geo.blockOffset(0, kb + prefetch_blocks));
                            _mm_prefetch(pf + z * 64, _MM_HINT_T1);
                        }
                        const uint16_t *const coefficients = reinterpret_cast<const uint16_t *>(unit + 1536) + col;
                        const __m512i words = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(coefficients)));
                        const __m512 sc_low = _mm512_mul_ps(
                            base_f32, _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 24), 24)));
                        const __m512 sc_high = _mm512_mul_ps(
                            base_f32, _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 16), 24)));
                        _mm512_store_ps(panel.scale_low[dst_bi], sc_low);
                        _mm512_store_ps(panel.scale_high[dst_bi], sc_high);
                        for (int group = 0; group < 4; ++group)
                        {
                            const __m512i raw = _mm512_load_si512(unit + group * 256 + z * 64);
                            __m512i low_nib = _mm512_and_si512(raw, nibble_mask);
                            __m512i high_nib = _mm512_and_si512(_mm512_srli_epi16(raw, 4), nibble_mask);
                            const uint8_t *ml_ptr = unit + 1024 + group * 64 + z * 16;
                            const uint8_t *mh_ptr = unit + 1024 + (group + 4) * 64 + z * 16;
                            uint64_t l0 = 0, l1 = 0, h0 = 0, h1 = 0;
                            std::memcpy(&l0, ml_ptr, 8);
                            std::memcpy(&l1, ml_ptr + 8, 8);
                            std::memcpy(&h0, mh_ptr, 8);
                            std::memcpy(&h1, mh_ptr + 8, 8);
                            low_nib = _mm512_mask_add_epi8(low_nib, static_cast<__mmask64>(l0), low_nib, v10);
                            low_nib = _mm512_mask_add_epi8(low_nib, static_cast<__mmask64>(l1), low_nib, v20);
                            high_nib = _mm512_mask_add_epi8(high_nib, static_cast<__mmask64>(h0), high_nib, v10);
                            high_nib = _mm512_mask_add_epi8(high_nib, static_cast<__mmask64>(h1), high_nib, v20);
                            _mm512_store_si512(panel.q[dst_bi][group], _mm512_sub_epi8(low_nib, sub_32));
                            _mm512_store_si512(panel.q[dst_bi][group + 4], _mm512_sub_epi8(high_nib, sub_32));
                        }
                    }
                    out_base += sb_len;
                    first = last;
                }
                return;
            }
            else
            {
                using Ops = multi_scale::SIMD<16>;
                using I = typename Ops::I;
                using F = typename Ops::F;
                using L = coded_metadata::Lanes<Ops>;
                constexpr int CB =
                    (Kind == PanelCodebookKindAMX::Q3_K)   ? 9  :
                    (Kind == PanelCodebookKindAMX::Q2_K)   ? 10 :
                    (Kind == PanelCodebookKindAMX::IQ2_S)  ? 13 :
                    (Kind == PanelCodebookKindAMX::IQ2_XS) ? 14 : 17;
                constexpr auto enc = CPUNativeQuantisedEncoding::CompactMultiScale;
                constexpr auto geom = preparedBlockGeometry(enc, /*affine=*/false, CB, 0);
                constexpr auto data_off = preparedDataStride(enc, CB);
                const auto geo = packed.geometry();
                const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;
                const __m512i sub_4 = _mm512_set1_epi8(4);

                int out_base = 0;
                for (int k_sb = kb_begin; k_sb < kb_end;)
                {
                    const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                    const int sb_len = next - k_sb;
                    const auto *u = root + geo.blockOffset(0, k_sb);
                    const auto *hdr = root + geo.headerOffset(0, k_sb);
                    const auto header = L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, col);

                    for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                    {
                        const int dst_bi = out_base + bi;
                        if (bi + prefetch_blocks < sb_len)
                        {
                            const char *pf = reinterpret_cast<const char *>(u + static_cast<size_t>(prefetch_blocks) * geom.block_stride);
                            _mm_prefetch(pf + col * 4, _MM_HINT_T1);
                        }
                        if constexpr (Kind == PanelCodebookKindAMX::Q3_K || Kind == PanelCodebookKindAMX::Q2_K)
                        {
                            auto dec = [&]<int G>() {
                                __m512i wv = std::bit_cast<__m512i>(multi_scale::decodeLinear<CB, G, 16, Ops>(u, col));
                                if constexpr (Kind == PanelCodebookKindAMX::Q3_K)
                                    wv = _mm512_sub_epi8(wv, sub_4);
                                _mm512_store_si512(panel.q[dst_bi][G], wv);
                            };
                            dec.template operator()<0>();
                            dec.template operator()<1>();
                            dec.template operator()<2>();
                            dec.template operator()<3>();
                            dec.template operator()<4>();
                            dec.template operator()<5>();
                            dec.template operator()<6>();
                            dec.template operator()<7>();
                        }
                        else // IQ2_S (13), IQ2_XS (14), IQ1_M (17)
                        {
                            const I w0 = multi_scale::payloadWord<CB, Ops>(u, 0, col);
                            const I w1 = multi_scale::payloadWord<CB, Ops>(u, 1, col);
                            [[maybe_unused]] const I w2 = [&]() {
                                if constexpr (CB == 13 || CB == 14)
                                    return multi_scale::payloadWord<CB, Ops>(u, 2, col);
                                else
                                    return I{};
                            }();
                            const uint64_t *const table =
                                (CB == 17) ? llaminar2::iq1s_grid :
                                (CB == 13) ? llaminar2::iq2s_grid :
                                             llaminar2::iq2xs_grid;
                            auto decode_q = [&]<int Q>() {
                                I index = (w0 >> (Q * 8)) & 255;
                                if constexpr (CB == 17)
                                    index |= ((w1 >> ((Q / 2) * 8 + (Q % 2) * 4)) & 7) << 8;
                                else if constexpr (CB == 13)
                                    index |= ((w1 >> (Q * 2)) & 3) << 8;
                                else
                                    index |= ((w1 >> Q) & 1) << 8;
                                I lo, hi;
                                Ops::gridPair(table, index, lo, hi);
                                if constexpr (CB == 13 || CB == 14)
                                {
                                    constexpr int sb = 5 + Q;
                                    const I sw = (sb / 4 == 1) ? w1 : w2;
                                    const I signs = Ops::template repeatByte<sb % 4>(sw);
                                    lo = Ops::template signGrid<0>(lo, signs);
                                    hi = Ops::template signGrid<1>(hi, signs);
                                }
                                std::memcpy(panel.q[dst_bi][2 * Q], &lo, 64);
                                std::memcpy(panel.q[dst_bi][2 * Q + 1], &hi, 64);
                            };
                            decode_q.template operator()<0>();
                            decode_q.template operator()<1>();
                            decode_q.template operator()<2>();
                            decode_q.template operator()<3>();
                            if constexpr (Kind == PanelCodebookKindAMX::IQ1_M)
                                std::memcpy(panel.extra0[dst_bi], &w1, 64);
                        }

                        const auto code = multi_scale::compactCode<CB, Ops>(u, static_cast<int>(data_off), col);
                        if constexpr (Kind == PanelCodebookKindAMX::IQ2_S)
                        {
                            const F low_c = __builtin_convertvector(code & 15, F);
                            const F high_c = __builtin_convertvector((code >> 4) & 15, F);
                            const F base = L::half(header);
                            const F sc0 = (base * (low_c + 0.5f)) * 0.25f;
                            const F sc1 = (base * (high_c + 0.5f)) * 0.25f;
                            std::memcpy(panel.scale_low[dst_bi], &sc0, 64);
                            std::memcpy(panel.scale_high[dst_bi], &sc1, 64);
                        }
                        else
                        {
                            const auto factors = coded_metadata::reconstruct<static_cast<uint8_t>(CB), Ops>(code, header);
                            std::memcpy(panel.scale_low[dst_bi], &factors.primary, 64);
                            std::memcpy(panel.scale_high[dst_bi], &factors.secondary, 64);
                            if constexpr (Kind == PanelCodebookKindAMX::Q2_K)
                            {
                                std::memcpy(panel.extra0[dst_bi], &factors.emin_low, 64);
                                std::memcpy(panel.extra1[dst_bi], &factors.emin_high, 64);
                            }
                        }
                    }
                    out_base += sb_len;
                    k_sb = next;
                }
            }
        }

        template <bool Ordered, DualScaleExtraKindAMX ExtraKind>
        LLAMINAR_AMX_EXACT_INLINE __m512 accumDualScaleDotAMX(
            __m512 acc,
            __m512i dot_lo,
            __m512i dot_hi,
            __m512 sl,
            __m512 sh,
            __m512 e0,
            __m512 e1,
            __m512i signs,
            float sa,
            int32_t sum0,
            int32_t sum1,
            const std::array<int, 4> *qsums) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const __m512 lt = _mm512_mul_ps(sl, _mm512_cvtepi32_ps(dot_lo));
            const __m512 ht = _mm512_mul_ps(sh, _mm512_cvtepi32_ps(dot_hi));
            const __m512 act_scale = _mm512_set1_ps(sa);
            __m512 contrib = _mm512_mul_ps(act_scale, _mm512_add_ps(lt, ht));
            if constexpr (ExtraKind == DualScaleExtraKindAMX::Q2KEmin)
            {
                const __m512 corr0 = _mm512_mul_ps(e0, _mm512_set1_ps(static_cast<float>(sum0)));
                const __m512 corr1 = _mm512_mul_ps(e1, _mm512_set1_ps(static_cast<float>(sum1)));
                const __m512 corr = _mm512_mul_ps(act_scale, _mm512_add_ps(corr0, corr1));
                contrib = _mm512_add_ps(contrib, corr);
            }
            else if constexpr (ExtraKind == DualScaleExtraKindAMX::IQ1MSigns)
            {
                const auto &qs = *qsums;
                const __m512i base_bits = _mm512_set1_epi32(0x3e000000);
                const __m512i one = _mm512_set1_epi32(1);
                auto delta_v = [&](int bit, int s) __attribute__((always_inline)) -> __m512 {
                    const __m512i sb = _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(signs, bit), one), 31);
                    const __m512 dv = _mm512_castsi512_ps(_mm512_xor_si512(base_bits, sb));
                    return _mm512_mul_ps(dv, _mm512_set1_ps(static_cast<float>(s)));
                };
                const __m512 corr0 = _mm512_mul_ps(_mm512_add_ps(delta_v(3, qs[0]), delta_v(7, qs[1])), sl);
                const __m512 corr1 = _mm512_mul_ps(_mm512_add_ps(delta_v(11, qs[2]), delta_v(15, qs[3])), sh);
                const __m512 corr = _mm512_mul_ps(act_scale, _mm512_add_ps(corr0, corr1));
                contrib = _mm512_add_ps(contrib, corr);
            }
            return Ordered ? addOrderedAVX512(acc, contrib) : _mm512_add_ps(acc, contrib);
        }

        template <bool Ordered, DualScaleExtraKindAMX ExtraKind>
        LLAMINAR_AMX_EXACT_INLINE __m512 accumDualScaleRowAMX(
            __m512 acc,
            const int32_t *c_lo_row,
            const int32_t *c_hi_row,
            __m512 sl,
            __m512 sh,
            __m512 e0,
            __m512 e1,
            __m512i signs,
            float sa,
            int32_t sum0,
            int32_t sum1,
            const std::array<int, 4> *qsums) noexcept
        {
            return accumDualScaleDotAMX<Ordered, ExtraKind>(
                acc, _mm512_load_si512(c_lo_row), _mm512_load_si512(c_hi_row),
                sl, sh, e0, e1, signs, sa, sum0, sum1, qsums);
        }

        /** @brief Exact sum of 16 signed int8 activation bytes (used by DualScale VNNI tail). */
        LLAMINAR_AMX_EXACT_INLINE int32_t sum16SignedInt8SSE(const int8_t *qs) noexcept
        {
            const __m128i sign8 = _mm_set1_epi8(static_cast<char>(-128));
            const __m128i zero = _mm_setzero_si128();
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qs));
            const __m128i sad = _mm_sad_epu8(_mm_xor_si128(v, sign8), zero);
            const int64_t total = _mm_cvtsi128_si64(sad) + _mm_extract_epi64(sad, 1);
            return static_cast<int32_t>(total) - 2048;
        }

        /**
         * @brief L1d-hot AVX-512 VNNI remainder tail (`FixedM` in {1..5}) consuming the already-unpacked
         *        `DualZPanelAMX` with zero `ldtilecfg` reconfiguration and 0-ULP parity.
         */
        template <bool Ordered, DualScaleExtraKindAMX ExtraKind, int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeDualScaleZTileVNNITailAMX(
            const DualZPanelAMX &panel,
            const int8_t *a_q8_tile,
            const float *sa_tile,
            const int32_t *sum0_tile,
            const int32_t *sum1_tile,
            const std::array<int, 4> *qsums_tile,
            int panel_len,
            int col_offset,
            float (*dst_buf)[kPanelChunkColsAMX],
            PanelAccumModeAMX mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const bool load_init = (mode == PanelAccumModeAMX::Accumulate);
            const __m512i sign8 = _mm512_set1_epi8(static_cast<char>(-128));

            __m512 fp[FixedM];
#pragma GCC unroll 5
            for (int r = 0; r < FixedM; ++r)
                fp[r] = load_init ? _mm512_loadu_ps(dst_buf[r] + col_offset) : _mm512_setzero_ps();

            for (int bi = 0; bi < panel_len; ++bi)
            {
                __m512i dot_lo[FixedM];
                __m512i dot_hi[FixedM];
#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                {
                    dot_lo[r] = _mm512_setzero_si512();
                    dot_hi[r] = _mm512_setzero_si512();
                }

                const int8_t *const a_blk_i8 = a_q8_tile + static_cast<size_t>(bi) * 512u;
                const int32_t *const a_blk = reinterpret_cast<const int32_t *>(a_blk_i8);
#pragma GCC unroll 4
                for (int g = 0; g < 4; ++g)
                {
                    const __m512i w_lo = _mm512_xor_si512(_mm512_load_si512(panel.q[bi][g]), sign8);
                    const __m512i w_hi = _mm512_xor_si512(_mm512_load_si512(panel.q[bi][4 + g]), sign8);
#pragma GCC unroll 5
                    for (int r = 0; r < FixedM; ++r)
                    {
                        dot_lo[r] = _mm512_dpbusd_epi32(dot_lo[r], w_lo, _mm512_set1_epi32(a_blk[r * 8 + g]));
                        dot_hi[r] = _mm512_dpbusd_epi32(dot_hi[r], w_hi, _mm512_set1_epi32(a_blk[r * 8 + 4 + g]));
                    }
                }

                const __m512 sl = _mm512_load_ps(panel.scale_low[bi]);
                const __m512 sh = _mm512_load_ps(panel.scale_high[bi]);
                const __m512 e0 = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin) ? _mm512_load_ps(panel.extra0[bi]) : _mm512_setzero_ps();
                const __m512 e1 = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin) ? _mm512_load_ps(panel.extra1[bi]) : _mm512_setzero_ps();
                const __m512i signs = (ExtraKind == DualScaleExtraKindAMX::IQ1MSigns) ? _mm512_load_si512(panel.extra0[bi]) : _mm512_setzero_si512();
                const float *sa = sa_tile + static_cast<size_t>(bi) * 16u;
                const int32_t *s0 = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin) ? (sum0_tile + static_cast<size_t>(bi) * 16u) : nullptr;
                const int32_t *s1 = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin) ? (sum1_tile + static_cast<size_t>(bi) * 16u) : nullptr;
                const std::array<int, 4> *qs = (ExtraKind == DualScaleExtraKindAMX::IQ1MSigns) ? (qsums_tile + static_cast<size_t>(bi) * 16u) : nullptr;

#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                {
                    const int32_t sa_lo = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin)
                        ? s0[r] : sum16SignedInt8SSE(a_blk_i8 + static_cast<size_t>(r) * 32u);
                    const int32_t sa_hi = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin)
                        ? s1[r] : sum16SignedInt8SSE(a_blk_i8 + static_cast<size_t>(r) * 32u + 16u);
                    const __m512i d_lo = _mm512_sub_epi32(dot_lo[r], _mm512_set1_epi32(sa_lo * 128));
                    const __m512i d_hi = _mm512_sub_epi32(dot_hi[r], _mm512_set1_epi32(sa_hi * 128));
                    fp[r] = accumDualScaleDotAMX<Ordered, ExtraKind>(
                        fp[r], d_lo, d_hi, sl, sh, e0, e1, signs, sa[r],
                        s0 ? s0[r] : 0, s1 ? s1[r] : 0, qs ? &qs[r] : nullptr);
                }
            }

            if (mode == PanelAccumModeAMX::FoldOrdered)
            {
#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                {
                    const __m512 prev = _mm512_loadu_ps(dst_buf[r] + col_offset);
                    _mm512_storeu_ps(dst_buf[r] + col_offset, Ordered ? addOrderedAVX512(prev, fp[r]) : _mm512_add_ps(prev, fp[r]));
                }
            }
            else
            {
#pragma GCC unroll 5
                for (int r = 0; r < FixedM; ++r)
                    _mm512_storeu_ps(dst_buf[r] + col_offset, fp[r]);
            }
        }

        template <bool Ordered, DualScaleExtraKindAMX ExtraKind, int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void consumeDualScaleZTileAMX(
            const DualZPanelAMX &panel,
            const int8_t *a_q8_tile,
            const float *sa_tile,
            const int32_t *sum0_tile,
            const int32_t *sum1_tile,
            const std::array<int, 4> *qsums_tile,
            int panel_len,
            int m_tile_runtime,
            int col_offset,
            float (*dst_buf)[kPanelChunkColsAMX],
            PanelAccumModeAMX mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            alignas(64) int32_t c_buf[4][16][16]; // 4 KiB L1d-hot (ping-pong: 0..1 vs 2..3)
            if (m_tile_runtime < FixedM)
            {
                const __m512i z0 = _mm512_setzero_si512();
                for (int r = m_tile_runtime; r < FixedM; ++r)
                {
                    _mm512_store_si512(c_buf[0][r], z0);
                    _mm512_store_si512(c_buf[1][r], z0);
                    _mm512_store_si512(c_buf[2][r], z0);
                    _mm512_store_si512(c_buf[3][r], z0);
                }
            }
            const bool load_init = (mode == PanelAccumModeAMX::Accumulate);

            __m512 fp[FixedM];
#pragma GCC unroll 16
            for (int r = 0; r < FixedM; ++r)
                fp[r] = (load_init && r < m_tile_runtime) ? _mm512_loadu_ps(dst_buf[r] + col_offset) : _mm512_setzero_ps();

            auto launch01 = [&](int k) __attribute__((always_inline)) {
                const int8_t *const a = a_q8_tile + static_cast<size_t>(k) * 512u;
                _tile_zero(0);
                _tile_zero(1);
                _tile_loadd(4, a + 0, 32);
                _tile_loadd(5, a + 16, 32);
                _tile_loadd(6, panel.q[k][0], 64);
                _tile_loadd(7, panel.q[k][4], 64);
                _tile_dpbssd(0, 4, 6);
                _tile_dpbssd(1, 5, 7);
            };
            auto launch23 = [&](int k) __attribute__((always_inline)) {
                const int8_t *const a = a_q8_tile + static_cast<size_t>(k) * 512u;
                _tile_zero(2);
                _tile_zero(3);
                _tile_loadd(4, a + 0, 32);
                _tile_loadd(5, a + 16, 32);
                _tile_loadd(6, panel.q[k][0], 64);
                _tile_loadd(7, panel.q[k][4], 64);
                _tile_dpbssd(2, 4, 6);
                _tile_dpbssd(3, 5, 7);
            };
            auto drain = [&](int c_base, int k) __attribute__((always_inline)) {
                const __m512 sl = _mm512_load_ps(panel.scale_low[k]);
                const __m512 sh = _mm512_load_ps(panel.scale_high[k]);
                const __m512 e0 = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin) ? _mm512_load_ps(panel.extra0[k]) : _mm512_setzero_ps();
                const __m512 e1 = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin) ? _mm512_load_ps(panel.extra1[k]) : _mm512_setzero_ps();
                const __m512i sg = (ExtraKind == DualScaleExtraKindAMX::IQ1MSigns) ? _mm512_load_si512(panel.extra0[k]) : _mm512_setzero_si512();
                const float *sa = sa_tile + static_cast<size_t>(k) * 16u;
                const int32_t *s0 = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin) ? (sum0_tile + static_cast<size_t>(k) * 16u) : nullptr;
                const int32_t *s1 = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin) ? (sum1_tile + static_cast<size_t>(k) * 16u) : nullptr;
                const std::array<int, 4> *qs = (ExtraKind == DualScaleExtraKindAMX::IQ1MSigns) ? (qsums_tile + static_cast<size_t>(k) * 16u) : nullptr;
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    fp[r] = accumDualScaleRowAMX<Ordered, ExtraKind>(
                        fp[r], c_buf[c_base][r], c_buf[c_base + 1][r], sl, sh, e0, e1, sg, sa[r],
                        s0 ? s0[r] : 0, s1 ? s1[r] : 0, qs ? &qs[r] : nullptr);
                }
            };

            if (panel_len > 0)
            {
                // True TMUL/AVX-512 ping-pong: launch block k+1 on tmm2/3 before draining block k from tmm0/1.
                launch01(0);
                int bi = 0;
                for (; bi + 2 < panel_len; bi += 2)
                {
                    launch23(bi + 1);
                    _tile_stored(0, c_buf[0][0], 64);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi + 0);

                    launch01(bi + 2);
                    _tile_stored(2, c_buf[2][0], 64);
                    _tile_stored(3, c_buf[3][0], 64);
                    drain(2, bi + 1);
                }
                if (bi + 1 < panel_len)
                {
                    launch23(bi + 1);
                    _tile_stored(0, c_buf[0][0], 64);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi + 0);

                    _tile_stored(2, c_buf[2][0], 64);
                    _tile_stored(3, c_buf[3][0], 64);
                    drain(2, bi + 1);
                }
                else
                {
                    _tile_stored(0, c_buf[0][0], 64);
                    _tile_stored(1, c_buf[1][0], 64);
                    drain(0, bi + 0);
                }
            }
            if (mode == PanelAccumModeAMX::FoldOrdered)
            {
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    if (r < m_tile_runtime)
                    {
                        const __m512 prev = _mm512_loadu_ps(dst_buf[r] + col_offset);
                        _mm512_storeu_ps(dst_buf[r] + col_offset, Ordered ? addOrderedAVX512(prev, fp[r]) : _mm512_add_ps(prev, fp[r]));
                    }
                }
            }
            else
            {
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    if (r < m_tile_runtime)
                        _mm512_storeu_ps(dst_buf[r] + col_offset, fp[r]);
                }
            }
        }

        template <PanelCodebookKindAMX Kind>
        LLAMINAR_AMX_EXACT_NOINLINE void runDualScaleRangeAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkColsAMX],
            int chunk,
            int kb_range_begin,
            int kb_range_end,
            int k_tiles,
            int bpt,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs,
            int cols,
            const PrepackedAMXInputView *prepacked_a) noexcept
        {
            constexpr DualScaleExtraKindAMX ExtraKind =
                (Kind == PanelCodebookKindAMX::Q2_K)  ? DualScaleExtraKindAMX::Q2KEmin :
                (Kind == PanelCodebookKindAMX::IQ1_M) ? DualScaleExtraKindAMX::IQ1MSigns :
                                                        DualScaleExtraKindAMX::None;
            constexpr bool NeedQ2K = (ExtraKind == DualScaleExtraKindAMX::Q2KEmin);
            constexpr bool NeedIQ1M = (ExtraKind == DualScaleExtraKindAMX::IQ1MSigns);

            const int range_blocks = kb_range_end - kb_range_begin;
            const auto plan = computeAMXCacheTilingPlan(
                detectedCacheSizesAMX(), range_blocks, /*is_dual_scale=*/true, /*is_q8_direct=*/false);
            const int slice_depth = (strip_rows > 32)
                ? std::min(kMaxPanelDepthAMX, plan.k_quarter_depth)
                : plan.k_slice_depth;
            const int outer_band = plan.outer_band_rows;
            const int active_z = activeZSubchunks(cols);
            const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);

            const bool use_prepacked =
                (!NeedIQ1M && prepacked_a != nullptr && prepacked_a->a_q8 != nullptr && prepacked_a->sa != nullptr &&
                 (!NeedQ2K || (prepacked_a->sum0 != nullptr && prepacked_a->sum1 != nullptr)) &&
                 prepacked_a->total_rows >= strip_rows && prepacked_a->k_blocks >= kb_range_end);

            alignas(64) DualZPanelAMX z_panel;
            thread_local BandASliceScratch a_scratch;
            thread_local std::vector<AlignedPanelChunkRowAMX> ds_part_buf;

            AMXTileScope tile_scope(AMXCfgKind::DualScale, std::min(16, strip_rows));
            const int tile_rows_pad = tile_scope.configuredRows();
            const int parts = std::max(1, k_tiles);

            for (int b0 = 0; b0 < strip_rows; b0 += outer_band)
            {
                const int band_rows = std::min(outer_band, strip_rows - b0);
                const int num_tiles = (band_rows + 15) >> 4;
                const Q8_1Block *const *band_rows_ptr = row_ptrs ? (row_ptrs + b0) : nullptr;
                const int16_t *const *band_lows_ptr = low_sum_ptrs ? (low_sum_ptrs + b0) : nullptr;
                const float *const *band_scales_ptr = scale_ptrs ? (scale_ptrs + b0) : nullptr;
                float (*band_out)[kPanelChunkColsAMX] = out_buf + b0;

                auto run_slice = [&](int kb, int len, float (*dst)[kPanelChunkColsAMX], PanelAccumModeAMX mode) {
                    if (!use_prepacked)
                    {
                        packBandASliceAMX<false, NeedQ2K, NeedIQ1M>(
                            band_rows_ptr, band_lows_ptr, band_scales_ptr,
                            band_rows, tile_rows_pad, kb, len, a_scratch);
                    }
                    for (int z = 0; z < active_z; ++z)
                    {
                        packDualScaleZPanelAMX<Kind>(
                            packed, chunk, z, kb, kb + len, plan.prefetch_blocks, z_panel);
                        const int col_off = z * 16;
                        for (int t = 0; t < num_tiles; ++t)
                        {
                            const int r0 = t * 16;
                            const int m_tile = std::min(16, band_rows - r0);
                            const int8_t *a_ptr = nullptr;
                            const float *sa_ptr = nullptr;
                            const int32_t *s0_ptr = nullptr;
                            const int32_t *s1_ptr = nullptr;
                            const std::array<int, 4> *qs_ptr = nullptr;
                            if (use_prepacked)
                            {
                                const int gt = ((b0 + r0) >> 4) + prepacked_a->row_tile_offset;
                                const size_t blk_off = static_cast<size_t>(gt) * static_cast<size_t>(prepacked_a->k_blocks) + static_cast<size_t>(kb);
                                a_ptr = prepacked_a->a_q8 + blk_off * 512u;
                                sa_ptr = prepacked_a->sa + blk_off * 16u;
                                s0_ptr = NeedQ2K ? (prepacked_a->sum0 + blk_off * 16u) : nullptr;
                                s1_ptr = NeedQ2K ? (prepacked_a->sum1 + blk_off * 16u) : nullptr;
                            }
                            else
                            {
                                const size_t blk_off = static_cast<size_t>(t) * static_cast<size_t>(len);
                                a_ptr = a_scratch.a_q8.data() + blk_off * 512u;
                                sa_ptr = a_scratch.sa.data() + blk_off * 16u;
                                s0_ptr = NeedQ2K ? (a_scratch.sum0.data() + blk_off * 16u) : nullptr;
                                s1_ptr = NeedQ2K ? (a_scratch.sum1.data() + blk_off * 16u) : nullptr;
                                qs_ptr = NeedIQ1M ? (a_scratch.qsums.data() + blk_off * 16u) : nullptr;
                            }

                            auto call_ds_vnni = [&]<int FM>() {
                                if (ordered)
                                    consumeDualScaleZTileVNNITailAMX<true, ExtraKind, FM>(
                                        z_panel, a_ptr, sa_ptr, s0_ptr, s1_ptr, qs_ptr, len, col_off, dst + r0, mode);
                                else
                                    consumeDualScaleZTileVNNITailAMX<false, ExtraKind, FM>(
                                        z_panel, a_ptr, sa_ptr, s0_ptr, s1_ptr, qs_ptr, len, col_off, dst + r0, mode);
                            };
                            auto call_ds = [&]<int FM>() {
                                if (ordered)
                                    consumeDualScaleZTileAMX<true, ExtraKind, FM>(
                                        z_panel, a_ptr, sa_ptr, s0_ptr, s1_ptr, qs_ptr, len, m_tile, col_off, dst + r0, mode);
                                else
                                    consumeDualScaleZTileAMX<false, ExtraKind, FM>(
                                        z_panel, a_ptr, sa_ptr, s0_ptr, s1_ptr, qs_ptr, len, m_tile, col_off, dst + r0, mode);
                            };
                            switch (m_tile)
                            {
                            case 1: call_ds_vnni.template operator()<1>(); break;
                            case 2: call_ds_vnni.template operator()<2>(); break;
                            case 3: call_ds_vnni.template operator()<3>(); break;
                            case 4: call_ds_vnni.template operator()<4>(); break;
                            case 5: call_ds_vnni.template operator()<5>(); break;
                            case 6: call_ds.template operator()<6>(); break;
                            default:
                                if (m_tile <= 8)
                                    call_ds.template operator()<8>();
                                else if (m_tile <= 12)
                                    call_ds.template operator()<12>();
                                else
                                    call_ds.template operator()<16>();
                                break;
                            }
                        }
                    }
                };

                for (int kt = 0; kt < parts; ++kt)
                {
                    const int kb_start = (k_tiles <= 1) ? kb_range_begin : std::min(kb_range_begin + kt * bpt, kb_range_end);
                    const int kb_end = (k_tiles <= 1) ? kb_range_end : std::min(kb_start + bpt, kb_range_end);
                    if (kb_start >= kb_end)
                    {
                        if (kt == 0)
                        {
                            for (int r = 0; r < band_rows; ++r)
                                std::memset(band_out[r], 0, static_cast<size_t>(active_z) * 16u * sizeof(float));
                        }
                        else if (ordered)
                        {
                            const __m512 z = _mm512_setzero_ps();
                            for (int r = 0; r < band_rows; ++r)
                                for (int zi = 0; zi < active_z; ++zi)
                                    _mm512_storeu_ps(band_out[r] + zi * 16, addOrderedAVX512(_mm512_loadu_ps(band_out[r] + zi * 16), z));
                        }
                        continue;
                    }
                    const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= slice_depth);
                    if (kt == 0 || can_fold_direct)
                    {
                        for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                        {
                            const int end = std::min(kb + slice_depth, kb_end);
                            const PanelAccumModeAMX mode = can_fold_direct
                                ? PanelAccumModeAMX::FoldOrdered
                                : ((kb > kb_start) ? PanelAccumModeAMX::Accumulate : PanelAccumModeAMX::Write);
                            run_slice(kb, end - kb, band_out, mode);
                        }
                    }
                    else
                    {
                        if (ds_part_buf.size() < static_cast<size_t>(band_rows))
                            ds_part_buf.resize(static_cast<size_t>(band_rows));
                        auto *part_ptr = reinterpret_cast<float (*)[kPanelChunkColsAMX]>(ds_part_buf.data());
                        for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                        {
                            const int end = std::min(kb + slice_depth, kb_end);
                            run_slice(kb, end - kb, part_ptr,
                                      (kb > kb_start) ? PanelAccumModeAMX::Accumulate : PanelAccumModeAMX::Write);
                        }
                        for (int r = 0; r < band_rows; ++r)
                        {
                            for (int zi = 0; zi < active_z; ++zi)
                            {
                                const int c = zi * 16;
                                const __m512 a = _mm512_loadu_ps(band_out[r] + c);
                                const __m512 b = _mm512_loadu_ps(part_ptr[r] + c);
                                _mm512_storeu_ps(band_out[r] + c, ordered ? addOrderedAVX512(a, b) : _mm512_add_ps(a, b));
                            }
                        }
                    }
                }
            }
        }

        inline bool dispatchCodebookRangeAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkColsAMX],
            int chunk,
            int kb_begin,
            int kb_end,
            int k_tiles,
            int bpt,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs,
            int cols,
            const PrepackedAMXInputView *prepacked_a) noexcept
        {
            if (strip_rows <= 0 || cols <= 0)
                return true;
            if (kb_begin >= kb_end)
            {
                for (int r = 0; r < strip_rows; ++r)
                    std::memset(out_buf[r], 0, static_cast<size_t>(std::min(cols, kPanelChunkColsAMX)) * sizeof(float));
                return true;
            }
            switch (classifyCodebookPanelAMX(packed))
            {
            case PanelCodebookKindAMX::Q8_Direct:
                runQ8DirectRangeAMX(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q4_K:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::Q4_K>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q5_K:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::Q5_K>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::IQ4_XS:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::IQ4_XS>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::IQ4_NL:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::IQ4_NL>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q4_0:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::Q4_0>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q4_1:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::Q4_1>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q2_0:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::Q2_0>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q5_0:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::Q5_0>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q5_1:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::Q5_1>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::MXFP4:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::MXFP4>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::IQ3_S:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::IQ3_S>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::IQ3_XXS:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::IQ3_XXS>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::IQ2_XXS:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::IQ2_XXS>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::IQ1_S:
                runSingleScaleRangeAMX<PanelCodebookKindAMX::IQ1_S>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q6_K:
                runDualScaleRangeAMX<PanelCodebookKindAMX::Q6_K>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, low_sum_ptrs, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q3_K:
                runDualScaleRangeAMX<PanelCodebookKindAMX::Q3_K>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, low_sum_ptrs, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::Q2_K:
                runDualScaleRangeAMX<PanelCodebookKindAMX::Q2_K>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, low_sum_ptrs, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::IQ2_S:
                runDualScaleRangeAMX<PanelCodebookKindAMX::IQ2_S>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, low_sum_ptrs, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::IQ2_XS:
                runDualScaleRangeAMX<PanelCodebookKindAMX::IQ2_XS>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, low_sum_ptrs, scale_ptrs, cols, prepacked_a);
                return true;
            case PanelCodebookKindAMX::IQ1_M:
                runDualScaleRangeAMX<PanelCodebookKindAMX::IQ1_M>(packed, row_ptrs, strip_rows, out_buf, chunk, kb_begin, kb_end, k_tiles, bpt, low_sum_ptrs, scale_ptrs, cols, prepacked_a);
                return true;
            default:
                return false;
            }
        }

        inline void storeRowChunkAVX512(
            float *dst,
            const float *src,
            const float *bias,
            int cols_in_chunk,
            bool use_nt_store) noexcept
        {
            const bool aligned_nt = use_nt_store && cols_in_chunk == kPanelChunkColsAMX &&
                                    ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u);
            if (cols_in_chunk == kPanelChunkColsAMX)
            {
                for (int zi = 0; zi < 4; ++zi)
                {
                    __m512 v = _mm512_load_ps(src + zi * 16);
                    if (bias)
                        v = _mm512_add_ps(v, _mm512_loadu_ps(bias + zi * 16));
                    if (aligned_nt)
                        _mm512_stream_ps(dst + zi * 16, v);
                    else
                        _mm512_storeu_ps(dst + zi * 16, v);
                }
            }
            else
            {
                int c = 0;
                for (; c + 16 <= cols_in_chunk; c += 16)
                {
                    __m512 v = _mm512_load_ps(src + c);
                    if (bias)
                        v = _mm512_add_ps(v, _mm512_loadu_ps(bias + c));
                    _mm512_storeu_ps(dst + c, v);
                }
                for (; c < cols_in_chunk; ++c)
                    dst[c] = bias ? (src[c] + bias[c]) : src[c];
            }
        }

        template <int FixedM>
        LLAMINAR_AMX_EXACT_NOINLINE void dotQ4ShadowTile16BatchAMXImpl(
            const uint8_t *tiles_base,
            size_t tile_stride_bytes,
            int tile_begin,
            int tile_count,
            const uint8_t *stream_end,
            const int8_t *a_amx,
            const float *da_amx,
            const float *neg8_amx,
            int bpr,
            int rows,
            float (*out_tiles)[16][16]) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const int m_tile = std::clamp(rows, 1, FixedM);
            const __m512i mask0f = _mm512_set1_epi8(0x0F);
            alignas(64) int8_t b_buf[2][8][64];
            alignas(64) int32_t c_buf[2][16][16];
            if (m_tile < FixedM)
            {
                const __m512i z0 = _mm512_setzero_si512();
                for (int r = m_tile; r < FixedM; ++r)
                {
                    _mm512_store_si512(c_buf[0][r], z0);
                    _mm512_store_si512(c_buf[1][r], z0);
                }
            }
            const int pairs = bpr >> 1;
            constexpr size_t kPairBytes = 576u;

            auto prefetch_pair = [&](const uint8_t *pair_ptr) __attribute__((always_inline)) {
                const uint8_t *pf_u8 = pair_ptr + 3u * kPairBytes;
                if (pf_u8 + kPairBytes <= stream_end)
                {
                    const char *pf = reinterpret_cast<const char *>(pf_u8);
                    _mm_prefetch(pf + 0u, _MM_HINT_T1);
                    _mm_prefetch(pf + 128u, _MM_HINT_T1);
                    _mm_prefetch(pf + 256u, _MM_HINT_T1);
                    _mm_prefetch(pf + 384u, _MM_HINT_T1);
                    _mm_prefetch(pf + 512u, _MM_HINT_T1);
                }
            };
            auto unpack_b = [&](int slot, const uint8_t *nib_ptr) __attribute__((always_inline)) {
#pragma GCC unroll 4
                for (int j4 = 0; j4 < 4; ++j4)
                {
                    const __m512i raw = _mm512_loadu_si512(nib_ptr + static_cast<size_t>(j4) * 64u);
                    _mm512_store_si512(b_buf[slot][j4], _mm512_and_si512(raw, mask0f));
                    _mm512_store_si512(b_buf[slot][j4 + 4], _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask0f));
                }
            };
            auto launch0 = [&](int kb) __attribute__((always_inline)) {
                _tile_zero(0);
                _tile_loadd(4, a_amx + static_cast<size_t>(kb) * 512u, 32);
                _tile_loadd(5, b_buf[0][0], 64);
                _tile_dpbssd(0, 4, 5);
            };
            auto launch1 = [&](int kb) __attribute__((always_inline)) {
                _tile_zero(1);
                _tile_loadd(6, a_amx + static_cast<size_t>(kb) * 512u, 32);
                _tile_loadd(7, b_buf[1][0], 64);
                _tile_dpbssd(1, 6, 7);
            };

            for (int ti = 0; ti < tile_count; ++ti)
            {
                const uint8_t *p = tiles_base + static_cast<size_t>(tile_begin + ti) * tile_stride_bytes;
                __m512 acc[FixedM];
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                    acc[r] = _mm512_setzero_ps();

                auto drain = [&](int slot, int kb, const uint8_t *dw_ptr) __attribute__((always_inline)) {
                    const __m512 dw = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(dw_ptr)));
                    const float *const da = da_amx + static_cast<size_t>(kb) * 16u;
                    const float *const n8 = neg8_amx + static_cast<size_t>(kb) * 16u;
#pragma GCC unroll 16
                    for (int r = 0; r < FixedM; ++r)
                    {
                        const __m512 inner = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_load_si512(c_buf[slot][r])),
                            _mm512_set1_ps(da[r]), _mm512_set1_ps(n8[r]));
                        acc[r] = _mm512_fmadd_ps(dw, inner, acc[r]);
                    }
                };

                if (pairs > 0)
                {
                    prefetch_pair(p);
                    unpack_b(0, p);
                    launch0(0);
                    for (int kp = 0; kp < pairs; ++kp)
                    {
                        const int kb0 = kp * 2;
                        const int kb1 = kb0 + 1;
                        unpack_b(1, p + 256u);
                        launch1(kb1);
                        _tile_stored(0, c_buf[0][0], 64);
                        drain(0, kb0, p + 512u);

                        const uint8_t *const p_next = p + kPairBytes;
                        if (kp + 1 < pairs)
                        {
                            prefetch_pair(p_next);
                            unpack_b(0, p_next);
                            launch0(kb1 + 1);
                            _tile_stored(1, c_buf[1][0], 64);
                            drain(1, kb1, p + 544u);
                        }
                        else if ((bpr & 1) != 0)
                        {
                            unpack_b(0, p_next);
                            launch0(bpr - 1);
                            _tile_stored(1, c_buf[1][0], 64);
                            drain(1, kb1, p + 544u);
                            _tile_stored(0, c_buf[0][0], 64);
                            drain(0, bpr - 1, p_next + 256u);
                        }
                        else
                        {
                            _tile_stored(1, c_buf[1][0], 64);
                            drain(1, kb1, p + 544u);
                        }
                        p = p_next;
                    }
                }
                else if ((bpr & 1) != 0)
                {
                    unpack_b(0, p);
                    launch0(0);
                    _tile_stored(0, c_buf[0][0], 64);
                    drain(0, 0, p + 256u);
                }
#pragma GCC unroll 16
                for (int r = 0; r < FixedM; ++r)
                {
                    if (r < m_tile)
                        _mm512_storeu_ps(out_tiles[ti][r], acc[r]);
                }
            }
        }
    } // namespace

    // =========================================================================
    // Public Entrypoints
    // =========================================================================

    void enterAMXWorkerRegion() noexcept
    {
        ++threadAMXState().region_depth;
    }

    void leaveAMXWorkerRegion() noexcept
    {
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

    void packAMXContiguousTile(
        const Q8_1Block *A_q8_tile,
        const int16_t *low_tile,
        const float *scale_tile,
        int tile_rows,
        int k_blocks,
        size_t row_kb_stride,
        int8_t *dst_a_q8,
        float *dst_sa,
        float *dst_sum_f,
        float *dst_sum_sa,
        int32_t *dst_sum0,
        int32_t *dst_sum1) noexcept
    {
        const int m_tile = std::clamp(tile_rows, 0, 16);
        const __m256i zero = _mm256_setzero_si256();
        for (int kb = 0; kb < k_blocks; ++kb)
        {
            const size_t base_idx = static_cast<size_t>(kb) * 16u;
            for (int r = 0; r < m_tile; ++r)
            {
                const size_t src_idx = static_cast<size_t>(r) * row_kb_stride + static_cast<size_t>(kb);
                const Q8_1Block &ab = A_q8_tile[src_idx];
                const size_t idx = base_idx + static_cast<size_t>(r);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(dst_a_q8 + idx * 32u),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ab.qs)));
                const float sa_val = scale_tile ? scale_tile[src_idx] : nativeQuantisedFP16ScaleToFP32(ab.d);
                dst_sa[idx] = sa_val;
                if (dst_sum_f)
                {
                    const float sf = static_cast<float>(ab.sum_qs);
                    dst_sum_f[idx] = sf;
                    if (dst_sum_sa)
                        dst_sum_sa[idx] = sf * sa_val;
                }
                if (dst_sum0 && dst_sum1)
                {
                    const int s0 = low_tile ? static_cast<int>(low_tile[src_idx]) : q6k_detail::activationLowHalfSum(ab);
                    dst_sum0[idx] = s0;
                    dst_sum1[idx] = static_cast<int>(ab.sum_qs) - s0;
                }
            }
            for (int r = m_tile; r < 16; ++r)
            {
                const size_t idx = base_idx + static_cast<size_t>(r);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_a_q8 + idx * 32u), zero);
                dst_sa[idx] = 0.0f;
                if (dst_sum_f)
                {
                    dst_sum_f[idx] = 0.0f;
                    if (dst_sum_sa)
                        dst_sum_sa[idx] = 0.0f;
                }
                if (dst_sum0 && dst_sum1)
                {
                    dst_sum0[idx] = 0;
                    dst_sum1[idx] = 0;
                }
            }
        }
    }

    void packAMXTwoTermTile(
        const Q8_1Block *primary_tile,
        const Q8_1Block *residual_tile,
        const int16_t *low_pair_tile,
        const float *scale_pair_tile,
        int pair_rows,
        int k_blocks,
        int8_t *dst_a_q8,
        float *dst_sa,
        float *dst_sum_f,
        float *dst_sum_sa,
        int32_t *dst_sum0,
        int32_t *dst_sum1) noexcept
    {
        const int pairs = std::clamp(pair_rows, 0, 8);
        const int m_tile = pairs * 2;
        const __m256i zero = _mm256_setzero_si256();
        for (int kb = 0; kb < k_blocks; ++kb)
        {
            const size_t base_idx = static_cast<size_t>(kb) * 16u;
            for (int p = 0; p < pairs; ++p)
            {
                const size_t roff = static_cast<size_t>(p) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb);
                const size_t p0_off = static_cast<size_t>(2 * p + 0) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb);
                const size_t p1_off = static_cast<size_t>(2 * p + 1) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb);
                const Q8_1Block *const blks[2] = {primary_tile + roff, residual_tile + roff};
                const size_t poff[2] = {p0_off, p1_off};
                for (int term = 0; term < 2; ++term)
                {
                    const size_t idx = base_idx + static_cast<size_t>(2 * p + term);
                    const Q8_1Block &ab = *blks[term];
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i *>(dst_a_q8 + idx * 32u),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ab.qs)));
                    const float sa_val = scale_pair_tile ? scale_pair_tile[poff[term]]
                                                         : nativeQuantisedFP16ScaleToFP32(ab.d);
                    dst_sa[idx] = sa_val;
                    if (dst_sum_f)
                    {
                        const float sf = static_cast<float>(ab.sum_qs);
                        dst_sum_f[idx] = sf;
                        if (dst_sum_sa)
                            dst_sum_sa[idx] = sf * sa_val;
                    }
                    if (dst_sum0 && dst_sum1)
                    {
                        const int s0 = low_pair_tile ? static_cast<int>(low_pair_tile[poff[term]])
                                                     : q6k_detail::activationLowHalfSum(ab);
                        dst_sum0[idx] = s0;
                        dst_sum1[idx] = static_cast<int>(ab.sum_qs) - s0;
                    }
                }
            }
            for (int r = m_tile; r < 16; ++r)
            {
                const size_t idx = base_idx + static_cast<size_t>(r);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_a_q8 + idx * 32u), zero);
                dst_sa[idx] = 0.0f;
                if (dst_sum_f)
                {
                    dst_sum_f[idx] = 0.0f;
                    if (dst_sum_sa)
                        dst_sum_sa[idx] = 0.0f;
                }
                if (dst_sum0 && dst_sum1)
                {
                    dst_sum0[idx] = 0;
                    dst_sum1[idx] = 0;
                }
            }
        }
    }

    void packAMXIndexedRows(
        const Q8_1Block *const *row_ptrs,
        const int16_t *const *low_ptrs,
        const float *const *scale_ptrs,
        int strip_rows,
        int k_blocks,
        int8_t *dst_a_q8,
        float *dst_sa,
        float *dst_sum_f,
        float *dst_sum_sa,
        int32_t *dst_sum0,
        int32_t *dst_sum1) noexcept
    {
        const int num_tiles = (strip_rows + 15) >> 4;
        const __m256i zero = _mm256_setzero_si256();
        for (int t = 0; t < num_tiles; ++t)
        {
            const int r0 = t * 16;
            const int m_tile = std::min(16, strip_rows - r0);
            const size_t t_blk = static_cast<size_t>(t) * static_cast<size_t>(k_blocks);
            int8_t *const ta = dst_a_q8 + t_blk * 512u;
            float *const tsa = dst_sa + t_blk * 16u;
            float *const tsf = dst_sum_f ? (dst_sum_f + t_blk * 16u) : nullptr;
            float *const tssa = dst_sum_sa ? (dst_sum_sa + t_blk * 16u) : nullptr;
            int32_t *const ts0 = dst_sum0 ? (dst_sum0 + t_blk * 16u) : nullptr;
            int32_t *const ts1 = dst_sum1 ? (dst_sum1 + t_blk * 16u) : nullptr;

            for (int kb = 0; kb < k_blocks; ++kb)
            {
                const size_t base_idx = static_cast<size_t>(kb) * 16u;
                for (int r = 0; r < m_tile; ++r)
                {
                    const Q8_1Block &ab = row_ptrs[r0 + r][kb];
                    const size_t idx = base_idx + static_cast<size_t>(r);
                    _mm256_storeu_si256(
                        reinterpret_cast<__m256i *>(ta + idx * 32u),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ab.qs)));
                    const float sa_val = scale_ptrs ? scale_ptrs[r0 + r][kb]
                                                    : nativeQuantisedFP16ScaleToFP32(ab.d);
                    tsa[idx] = sa_val;
                    if (tsf)
                    {
                        const float sf = static_cast<float>(ab.sum_qs);
                        tsf[idx] = sf;
                        if (tssa)
                            tssa[idx] = sf * sa_val;
                    }
                    if (ts0 && ts1)
                    {
                        const int s0 = low_ptrs ? static_cast<int>(low_ptrs[r0 + r][kb])
                                                : q6k_detail::activationLowHalfSum(ab);
                        ts0[idx] = s0;
                        ts1[idx] = static_cast<int>(ab.sum_qs) - s0;
                    }
                }
                for (int r = m_tile; r < 16; ++r)
                {
                    const size_t idx = base_idx + static_cast<size_t>(r);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(ta + idx * 32u), zero);
                    tsa[idx] = 0.0f;
                    if (tsf)
                    {
                        tsf[idx] = 0.0f;
                        if (tssa)
                            tssa[idx] = 0.0f;
                    }
                    if (ts0 && ts1)
                    {
                        ts0[idx] = 0;
                        ts1[idx] = 0;
                    }
                }
            }
        }
    }

    bool runCodebookStripChunkPanelAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kPanelChunkColsAMX],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt,
        const int16_t *const *low_sum_ptrs,
        const float *const *scale_ptrs,
        int cols,
        const PrepackedAMXInputView *prepacked_a) noexcept
    {
        return dispatchCodebookRangeAMX(
            packed, row_ptrs, strip_rows, out_buf, chunk, 0, k_blocks, k_tiles, bpt,
            low_sum_ptrs, scale_ptrs, cols, prepacked_a);
    }

    bool runCodebookStripChunkKRangePanelAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kPanelChunkColsAMX],
        int chunk,
        int kb_start,
        int kb_end,
        int cols) noexcept
    {
        const int len = std::max(0, kb_end - kb_start);
        return dispatchCodebookRangeAMX(
            packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, 1, len,
            nullptr, nullptr, cols, nullptr);
    }

    bool runCodebookContiguousBandPanelAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_band,
        const int16_t *low_band,
        const float *scale_band,
        int band_rows,
        int k_blocks,
        float *dst_band,
        size_t dst_ldc,
        const float *bias_chunk,
        int chunk,
        int k_tiles,
        int bpt,
        int cols_in_chunk,
        bool use_nt_store,
        const PrepackedAMXInputView *prepacked_a) noexcept
    {
        if (band_rows <= 0 || cols_in_chunk <= 0)
            return true;
        if (!supportsCodebookPanelAMX(packed))
            return false;

        thread_local std::vector<const Q8_1Block *> row_ptrs;
        thread_local std::vector<const int16_t *> low_ptrs;
        thread_local std::vector<const float *> scale_ptrs;
        thread_local std::vector<AlignedPanelChunkRowAMX> out_rows;

        if (out_rows.size() < static_cast<size_t>(band_rows))
            out_rows.resize(static_cast<size_t>(band_rows));

        const auto kind = classifyCodebookPanelAMX(packed);
        const bool needs_sum =
            kind == PanelCodebookKindAMX::Q4_K || kind == PanelCodebookKindAMX::Q5_K ||
            kind == PanelCodebookKindAMX::Q4_1 || kind == PanelCodebookKindAMX::Q5_1 ||
            kind == PanelCodebookKindAMX::IQ1_S;
        const bool have_prepacked =
            (prepacked_a != nullptr && prepacked_a->a_q8 != nullptr && prepacked_a->sa != nullptr &&
             prepacked_a->total_rows >= band_rows && prepacked_a->k_blocks >= k_blocks &&
             kind != PanelCodebookKindAMX::IQ1_M &&
             (!needs_sum || (prepacked_a->sum_f != nullptr && prepacked_a->sum_sa != nullptr)) &&
             (kind != PanelCodebookKindAMX::Q2_K || (prepacked_a->sum0 != nullptr && prepacked_a->sum1 != nullptr)));
        if (!have_prepacked)
        {
            if (row_ptrs.size() < static_cast<size_t>(band_rows))
                row_ptrs.resize(static_cast<size_t>(band_rows));
            if (low_band && low_ptrs.size() < static_cast<size_t>(band_rows))
                low_ptrs.resize(static_cast<size_t>(band_rows));
            if (scale_band && scale_ptrs.size() < static_cast<size_t>(band_rows))
                scale_ptrs.resize(static_cast<size_t>(band_rows));
            for (int r = 0; r < band_rows; ++r)
            {
                const size_t off = static_cast<size_t>(r) * static_cast<size_t>(k_blocks);
                row_ptrs[static_cast<size_t>(r)] = A_q8_band + off;
                if (low_band)
                    low_ptrs[static_cast<size_t>(r)] = low_band + off;
                if (scale_band)
                    scale_ptrs[static_cast<size_t>(r)] = scale_band + off;
            }
        }

        auto *out_ptr = reinterpret_cast<float (*)[kPanelChunkColsAMX]>(out_rows.data());
        const bool ok = dispatchCodebookRangeAMX(
            packed,
            have_prepacked ? nullptr : row_ptrs.data(),
            band_rows,
            out_ptr,
            chunk,
            0,
            k_blocks,
            k_tiles,
            bpt,
            (!have_prepacked && low_band) ? low_ptrs.data() : nullptr,
            (!have_prepacked && scale_band) ? scale_ptrs.data() : nullptr,
            cols_in_chunk,
            have_prepacked ? prepacked_a : nullptr);
        if (!ok)
            return false;

        const size_t col_off = static_cast<size_t>(chunk) * static_cast<size_t>(kPanelChunkColsAMX);
        for (int r = 0; r < band_rows; ++r)
        {
            float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + col_off;
            storeRowChunkAVX512(dst, out_ptr[r], bias_chunk, cols_in_chunk, use_nt_store);
        }
        return true;
    }

    bool runCodebookTwoTermChunkPanelAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *primary_base,
        const Q8_1Block *residual_base,
        float *output,
        size_t output_ldc,
        int live_rows,
        int chunk,
        int cols_in_chunk,
        const int16_t *low_pair_base,
        const float *scale_pair_base,
        bool use_nt_store,
        const PrepackedAMXInputView *prepacked_a,
        bool output_is_chunk_local) noexcept
    {
        if (live_rows <= 0 || cols_in_chunk <= 0)
            return true;
        if (!supportsCodebookPanelAMX(packed))
            return false;

        const auto kind = classifyCodebookPanelAMX(packed);
        if (kind == PanelCodebookKindAMX::Q8_Direct)
        {
            runQ8DirectTwoTermChunkAMX(
                packed, primary_base, residual_base, scale_pair_base,
                output, output_ldc, live_rows, chunk, cols_in_chunk, use_nt_store, prepacked_a,
                output_is_chunk_local);
            return true;
        }

        const int total_rows = live_rows * 2;
        const int bpr = packed.blocks_per_row;
        thread_local std::vector<const Q8_1Block *> row_ptrs;
        thread_local std::vector<const int16_t *> low_ptrs;
        thread_local std::vector<const float *> scale_ptrs;
        thread_local std::vector<AlignedPanelChunkRowAMX> out_rows;

        if (out_rows.size() < static_cast<size_t>(total_rows))
            out_rows.resize(static_cast<size_t>(total_rows));

        const bool needs_sum =
            kind == PanelCodebookKindAMX::Q4_K || kind == PanelCodebookKindAMX::Q5_K ||
            kind == PanelCodebookKindAMX::Q4_1 || kind == PanelCodebookKindAMX::Q5_1 ||
            kind == PanelCodebookKindAMX::IQ1_S;
        const bool have_prepacked =
            (prepacked_a != nullptr && prepacked_a->a_q8 != nullptr && prepacked_a->sa != nullptr &&
             prepacked_a->total_rows >= total_rows && prepacked_a->k_blocks >= bpr &&
             kind != PanelCodebookKindAMX::IQ1_M &&
             (!needs_sum || (prepacked_a->sum_f != nullptr && prepacked_a->sum_sa != nullptr)) &&
             (kind != PanelCodebookKindAMX::Q2_K || (prepacked_a->sum0 != nullptr && prepacked_a->sum1 != nullptr)));

        if (!have_prepacked)
        {
            if (row_ptrs.size() < static_cast<size_t>(total_rows))
                row_ptrs.resize(static_cast<size_t>(total_rows));
            if (low_pair_base && low_ptrs.size() < static_cast<size_t>(total_rows))
                low_ptrs.resize(static_cast<size_t>(total_rows));
            if (scale_pair_base && scale_ptrs.size() < static_cast<size_t>(total_rows))
                scale_ptrs.resize(static_cast<size_t>(total_rows));

            for (int r = 0; r < live_rows; ++r)
            {
                const size_t row_off = static_cast<size_t>(r) * static_cast<size_t>(bpr);
                row_ptrs[static_cast<size_t>(2 * r + 0)] = primary_base + row_off;
                row_ptrs[static_cast<size_t>(2 * r + 1)] = residual_base + row_off;
                if (low_pair_base)
                {
                    low_ptrs[static_cast<size_t>(2 * r + 0)] = low_pair_base + static_cast<size_t>(2 * r + 0) * static_cast<size_t>(bpr);
                    low_ptrs[static_cast<size_t>(2 * r + 1)] = low_pair_base + static_cast<size_t>(2 * r + 1) * static_cast<size_t>(bpr);
                }
                if (scale_pair_base)
                {
                    scale_ptrs[static_cast<size_t>(2 * r + 0)] = scale_pair_base + static_cast<size_t>(2 * r + 0) * static_cast<size_t>(bpr);
                    scale_ptrs[static_cast<size_t>(2 * r + 1)] = scale_pair_base + static_cast<size_t>(2 * r + 1) * static_cast<size_t>(bpr);
                }
            }
        }

        auto *out_ptr = reinterpret_cast<float (*)[kPanelChunkColsAMX]>(out_rows.data());
        const bool ok = dispatchCodebookRangeAMX(
            packed,
            have_prepacked ? nullptr : row_ptrs.data(),
            total_rows,
            out_ptr,
            chunk,
            0,
            bpr,
            1,
            bpr,
            (!have_prepacked && low_pair_base) ? low_ptrs.data() : nullptr,
            (!have_prepacked && scale_pair_base) ? scale_ptrs.data() : nullptr,
            cols_in_chunk,
            have_prepacked ? prepacked_a : nullptr);
        if (!ok)
            return false;

        const size_t col_off = output_is_chunk_local
            ? size_t{0}
            : static_cast<size_t>(chunk) * static_cast<size_t>(kPanelChunkColsAMX);
        for (int r = 0; r < live_rows; ++r)
        {
            float *dst = output + static_cast<size_t>(r) * output_ldc + col_off;
            const float *p_row = out_ptr[2 * r + 0];
            const float *r_row = out_ptr[2 * r + 1];
            const bool aligned_nt = use_nt_store && cols_in_chunk == kPanelChunkColsAMX &&
                                    ((reinterpret_cast<uintptr_t>(dst) & 63u) == 0u);
            if (cols_in_chunk == kPanelChunkColsAMX)
            {
                for (int zi = 0; zi < 4; ++zi)
                {
                    const __m512 sum = _mm512_add_ps(_mm512_load_ps(p_row + zi * 16), _mm512_load_ps(r_row + zi * 16));
                    if (aligned_nt)
                        _mm512_stream_ps(dst + zi * 16, sum);
                    else
                        _mm512_storeu_ps(dst + zi * 16, sum);
                }
            }
            else
            {
                int c = 0;
                for (; c + 16 <= cols_in_chunk; c += 16)
                    _mm512_storeu_ps(dst + c, _mm512_add_ps(_mm512_load_ps(p_row + c), _mm512_load_ps(r_row + c)));
                for (; c < cols_in_chunk; ++c)
                    dst[c] = p_row[c] + r_row[c];
            }
        }
        return true;
    }

    void dotQ4ShadowTile16BatchAMX(
        const uint8_t *tiles_base,
        size_t tile_stride_bytes,
        int tile_begin,
        int tile_count,
        const uint8_t *stream_end,
        const int8_t *a_amx,
        const float *da_amx,
        const float *neg8_amx,
        int bpr,
        int rows,
        float (*out_tiles)[16][16]) noexcept
    {
        if (tile_count <= 0 || rows <= 0 || bpr <= 0)
            return;
        const int m_tile = std::clamp(rows, 1, 16);
        AMXTileScope tile_scope(AMXCfgKind::SingleScale, m_tile);
        if (m_tile <= 4)
            dotQ4ShadowTile16BatchAMXImpl<4>(
                tiles_base, tile_stride_bytes, tile_begin, tile_count, stream_end,
                a_amx, da_amx, neg8_amx, bpr, m_tile, out_tiles);
        else if (m_tile <= 8)
            dotQ4ShadowTile16BatchAMXImpl<8>(
                tiles_base, tile_stride_bytes, tile_begin, tile_count, stream_end,
                a_amx, da_amx, neg8_amx, bpr, m_tile, out_tiles);
        else if (m_tile <= 12)
            dotQ4ShadowTile16BatchAMXImpl<12>(
                tiles_base, tile_stride_bytes, tile_begin, tile_count, stream_end,
                a_amx, da_amx, neg8_amx, bpr, m_tile, out_tiles);
        else
            dotQ4ShadowTile16BatchAMXImpl<16>(
                tiles_base, tile_stride_bytes, tile_begin, tile_count, stream_end,
                a_amx, da_amx, neg8_amx, bpr, m_tile, out_tiles);
    }

    namespace
    {
        LLAMINAR_AMX_EXACT_INLINE void decodeMXFP4All4zAMX(
            const uint8_t *u,
            __m512i mxfp4_lut,
            __m512i mask_0F,
            int8_t dst[4][512]) noexcept
        {
#pragma GCC unroll 4
            for (int g = 0; g < 4; ++g)
            {
                const uint8_t *const gp = u + static_cast<size_t>(g) * 256u;
#pragma GCC unroll 4
                for (int z = 0; z < 4; ++z)
                {
                    const __m512i raw = _mm512_loadu_si512(gp + static_cast<size_t>(z) * 64u);
                    const __m512i lo = _mm512_shuffle_epi8(mxfp4_lut, _mm512_and_si512(raw, mask_0F));
                    const __m512i hi = _mm512_shuffle_epi8(
                        mxfp4_lut, _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0F));
                    _mm512_store_si512(dst[z] + static_cast<size_t>(g) * 64u, lo);
                    _mm512_store_si512(dst[z] + static_cast<size_t>(g + 4) * 64u, hi);
                }
            }
        }

        LLAMINAR_AMX_EXACT_INLINE __m512 loadE8M0ScaleAMX(const uint8_t *meta, int z) noexcept
        {
            const __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i *>(meta + z * 16));
            const __m128i biased = _mm_subs_epu8(e, _mm_set1_epi8(1));
            return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(biased), 23));
        }

        LLAMINAR_AMX_EXACT_INLINE void prefetchE8M0BlockAMX(const uint8_t *p, int hint) noexcept
        {
            if (!p)
                return;
            const char *const c = reinterpret_cast<const char *>(p);
            if (hint == _MM_HINT_T0)
            {
#pragma GCC unroll 17
                for (int off = 0; off < 1088; off += 64)
                    _mm_prefetch(c + off, _MM_HINT_T0);
            }
            else
            {
#pragma GCC unroll 17
                for (int off = 0; off < 1088; off += 64)
                    _mm_prefetch(c + off, _MM_HINT_T1);
            }
        }

        LLAMINAR_AMX_EXACT_INLINE const uint8_t *resolveE8M0StreamPtrAMX(
            const uint8_t *cbase,
            const uint8_t *nbase,
            int kb,
            int active_kb_end,
            int dist,
            size_t block_stride) noexcept
        {
            const int pk = kb + dist;
            if (pk < active_kb_end)
                return cbase + static_cast<size_t>(pk) * block_stride;
            if (nbase)
            {
                const int rem = pk - active_kb_end;
                if (rem < active_kb_end)
                    return nbase + static_cast<size_t>(rem) * block_stride;
            }
            return nullptr;
        }

        template <CPUProjectionNumericalPolicy Policy, bool UseKTiles, int FixedM, int NTiles>
        LLAMINAR_AMX_EXACT_NOINLINE void runDirectE8M0KbOuter4zSmallAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            const PrepackedAMXInputView &prepacked_a,
            int m,
            float *output,
            int active_kb_end,
            int bpt,
            bool has_empty_tail) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(NTiles == 1 || NTiles == 2);
            const int N = packed.N;
            const int k_blocks = packed.blocks_per_row;
            const int n_chunks = (N + 63) / 64;
            const uint8_t *const base_ptr = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t data_off = static_cast<size_t>(packed.data_stride);
            const __m512i mxfp4_lut = _mm512_broadcast_i32x4(_mm_load_si128(
                reinterpret_cast<const __m128i *>(MXFP4_DECODE_LUT)));
            const __m512i mask_0F = _mm512_set1_epi8(0x0F);
            const __m512 vzero = _mm512_setzero_ps();

            const int8_t *const a0_base = prepacked_a.a_q8 +
                static_cast<size_t>(prepacked_a.row_tile_offset) * static_cast<size_t>(prepacked_a.k_blocks) * 512u;
            const float *const sa0_base = prepacked_a.sa +
                static_cast<size_t>(prepacked_a.row_tile_offset) * static_cast<size_t>(prepacked_a.k_blocks) * 16u;
            const int8_t *const a1_base = (NTiles == 2)
                ? (a0_base + static_cast<size_t>(prepacked_a.k_blocks) * 512u) : nullptr;
            const float *const sa1_base = (NTiles == 2)
                ? (sa0_base + static_cast<size_t>(prepacked_a.k_blocks) * 16u) : nullptr;

            constexpr int kRowsCap = (NTiles == 1) ? FixedM : 32;
            const int m0 = (NTiles == 1) ? m : 16;
            const int m1 = (NTiles == 2) ? (m - 16) : 0;

            alignas(64) int8_t w_buf[2][4][512];
            alignas(64) int32_t c_buf[2][NTiles][16][16];
            alignas(64) float acc[kRowsCap][4][16];
            alignas(64) float tot[UseKTiles ? kRowsCap : 1][4][16];

            if (m0 < FixedM)
            {
                const __m512i z0 = _mm512_setzero_si512();
                for (int r = m0; r < FixedM; ++r)
                {
                    _mm512_store_si512(c_buf[0][0][r], z0);
                    _mm512_store_si512(c_buf[1][0][r], z0);
                }
            }
            if constexpr (NTiles == 2)
            {
                if (m1 < 16)
                {
                    const __m512i z0 = _mm512_setzero_si512();
                    for (int r = m1; r < 16; ++r)
                    {
                        _mm512_store_si512(c_buf[0][1][r], z0);
                        _mm512_store_si512(c_buf[1][1][r], z0);
                    }
                }
            }

            for (int ch = 0; ch < n_chunks; ++ch)
            {
                const int n_start = ch * 64;
                const int cols = std::min(64, N - n_start);
                const uint8_t *const cbase = base_ptr + packed.blockOffset(ch, 0);
                const uint8_t *const nbase = (ch + 1 < n_chunks) ? (base_ptr + packed.blockOffset(ch + 1, 0)) : nullptr;

                if constexpr (!UseKTiles)
                    std::memset(acc, 0, sizeof(acc));
                bool tot_init = false;
                int in_tile = 0;

                decodeMXFP4All4zAMX(cbase, mxfp4_lut, mask_0F, w_buf[0]);

                for (int kb = 0; kb < active_kb_end; ++kb)
                {
                    const int cur = kb & 1;
                    const int nxt = cur ^ 1;
                    const bool first_in_tile = UseKTiles ? (in_tile == 0) : (kb == 0);
                    const bool fold_now = UseKTiles && (in_tile + 1 == bpt || kb + 1 == active_kb_end);
                    prefetchE8M0BlockAMX(
                        resolveE8M0StreamPtrAMX(cbase, nbase, kb, active_kb_end, 6, block_stride), _MM_HINT_T1);

                    // AMXCfgKind::SingleScale: tmm0..3=C, tmm4/tmm6=A0/A1, tmm5/tmm7=B0/B1
                    _tile_loadd(4, a0_base + static_cast<size_t>(kb) * 512u, 32);
                    if constexpr (NTiles == 2)
                        _tile_loadd(6, a1_base + static_cast<size_t>(kb) * 512u, 32);

                    const uint8_t *const meta = cbase + static_cast<size_t>(kb) * block_stride + data_off;
                    const float *const s0 = sa0_base + static_cast<size_t>(kb) * 16u;
                    const float *const s1 = (NTiles == 2) ? (sa1_base + static_cast<size_t>(kb) * 16u) : nullptr;

                    auto launch_z = [&](int slot, int z) __attribute__((always_inline)) {
                        if (slot == 0)
                        {
                            _tile_zero(0);
                            _tile_loadd(5, w_buf[cur][z], 64);
                            _tile_dpbssd(0, 4, 5);
                            if constexpr (NTiles == 2)
                            {
                                _tile_zero(1);
                                _tile_dpbssd(1, 6, 5);
                            }
                        }
                        else
                        {
                            _tile_zero(2);
                            _tile_loadd(7, w_buf[cur][z], 64);
                            _tile_dpbssd(2, 4, 7);
                            if constexpr (NTiles == 2)
                            {
                                _tile_zero(3);
                                _tile_dpbssd(3, 6, 7);
                            }
                        }
                    };
                    auto store_z = [&](int slot) __attribute__((always_inline)) {
                        if (slot == 0)
                        {
                            _tile_stored(0, c_buf[0][0][0], 64);
                            if constexpr (NTiles == 2)
                                _tile_stored(1, c_buf[0][1][0], 64);
                        }
                        else
                        {
                            _tile_stored(2, c_buf[1][0][0], 64);
                            if constexpr (NTiles == 2)
                                _tile_stored(3, c_buf[1][1][0], 64);
                        }
                    };
                    auto drain_row = [&](int row_idx, const int32_t *c_row, __m512 sc, float sa_val, int z) __attribute__((always_inline)) {
                        __m512 v = first_in_tile ? vzero : _mm512_load_ps(acc[row_idx][z]);
                        v = accumSingleScaleRowAMX<Policy, false, false>(
                            v, c_row, sc, vzero, sa_val, 0.0f, 0.0f);
                        if constexpr (UseKTiles)
                        {
                            if (fold_now)
                            {
                                if (!tot_init)
                                    _mm512_store_ps(tot[row_idx][z], v);
                                else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                    _mm512_store_ps(tot[row_idx][z], addOrderedAVX512(_mm512_load_ps(tot[row_idx][z]), v));
                                else
                                    _mm512_store_ps(tot[row_idx][z], _mm512_add_ps(_mm512_load_ps(tot[row_idx][z]), v));
                                return;
                            }
                        }
                        _mm512_store_ps(acc[row_idx][z], v);
                    };
                    auto drain_z = [&](int slot, int z) __attribute__((always_inline)) {
                        const __m512 sc = loadE8M0ScaleAMX(meta, z);
                        constexpr int kLim0 = (NTiles == 1) ? FixedM : 16;
#pragma GCC unroll 16
                        for (int r = 0; r < kLim0; ++r)
                            drain_row(r, c_buf[slot][0][r], sc, s0[r], z);
                        if constexpr (NTiles == 2)
                        {
#pragma GCC unroll 16
                            for (int r = 0; r < 16; ++r)
                                drain_row(16 + r, c_buf[slot][1][r], sc, s1[r], z);
                        }
                    };

                    launch_z(0, 0);
                    launch_z(1, 1);
                    store_z(0);
                    launch_z(0, 2);
                    store_z(1);
                    drain_z(0, 0);
                    launch_z(1, 3);
                    store_z(0);
                    drain_z(1, 1);
                    if (kb + 1 < active_kb_end)
                        decodeMXFP4All4zAMX(cbase + static_cast<size_t>(kb + 1) * block_stride, mxfp4_lut, mask_0F, w_buf[nxt]);
                    store_z(1);
                    drain_z(0, 2);
                    drain_z(1, 3);

                    if constexpr (UseKTiles)
                    {
                        if (fold_now)
                        {
                            tot_init = true;
                            in_tile = 0;
                        }
                        else
                        {
                            ++in_tile;
                        }
                    }
                }

                for (int r = 0; r < m; ++r)
                {
                    __m512 r0 = _mm512_load_ps(UseKTiles ? tot[r][0] : acc[r][0]);
                    __m512 r1 = _mm512_load_ps(UseKTiles ? tot[r][1] : acc[r][1]);
                    __m512 r2 = _mm512_load_ps(UseKTiles ? tot[r][2] : acc[r][2]);
                    __m512 r3 = _mm512_load_ps(UseKTiles ? tot[r][3] : acc[r][3]);
                    if constexpr (UseKTiles && Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        if (has_empty_tail)
                        {
                            r0 = addOrderedAVX512(r0, vzero);
                            r1 = addOrderedAVX512(r1, vzero);
                            r2 = addOrderedAVX512(r2, vzero);
                            r3 = addOrderedAVX512(r3, vzero);
                        }
                    }
                    float *const dst_row = output + static_cast<size_t>(r) * static_cast<size_t>(N) + n_start;
                    if (cols == 64)
                    {
                        _mm512_storeu_ps(dst_row + 0, r0);
                        _mm512_storeu_ps(dst_row + 16, r1);
                        _mm512_storeu_ps(dst_row + 32, r2);
                        _mm512_storeu_ps(dst_row + 48, r3);
                    }
                    else
                    {
                        alignas(64) float tmp[64];
                        _mm512_store_ps(tmp + 0, r0);
                        _mm512_store_ps(tmp + 16, r1);
                        _mm512_store_ps(tmp + 32, r2);
                        _mm512_store_ps(tmp + 48, r3);
                        std::memcpy(dst_row, tmp, static_cast<size_t>(cols) * sizeof(float));
                    }
                }
            }
            (void)k_blocks;
        }

        template <CPUProjectionNumericalPolicy Policy, bool UseKTiles>
        LLAMINAR_AMX_EXACT_NOINLINE void runDirectE8M0KbOuter4zLargeAMX(
            const CPUNativeQuantisedPackedWeights &packed,
            const PrepackedAMXInputView &prepacked_a,
            int m,
            float *output,
            int active_kb_end,
            int bpt,
            bool has_empty_tail) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const int N = packed.N;
            const int n_chunks = (N + 63) / 64;
            const int num_tiles = (m + 15) >> 4;
            const uint8_t *const base_ptr = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t data_off = static_cast<size_t>(packed.data_stride);
            const __m512i mxfp4_lut = _mm512_broadcast_i32x4(_mm_load_si128(
                reinterpret_cast<const __m128i *>(MXFP4_DECODE_LUT)));
            const __m512i mask_0F = _mm512_set1_epi8(0x0F);
            const __m512 vzero = _mm512_setzero_ps();

            alignas(64) int8_t w_buf[2][4][512];
            alignas(64) int32_t c_buf[2][2][16][16];
            thread_local std::vector<AlignedPanelChunkRowAMX> acc_vec;
            thread_local std::vector<AlignedPanelChunkRowAMX> tot_vec;
            if (acc_vec.size() < static_cast<size_t>(m))
                acc_vec.resize(static_cast<size_t>(m));
            if constexpr (UseKTiles)
            {
                if (tot_vec.size() < static_cast<size_t>(m))
                    tot_vec.resize(static_cast<size_t>(m));
            }
            float (*const acc)[64] = reinterpret_cast<float (*)[64]>(acc_vec.data());
            float (*const tot)[64] = UseKTiles ? reinterpret_cast<float (*)[64]>(tot_vec.data()) : nullptr;

            for (int ch = 0; ch < n_chunks; ++ch)
            {
                const int n_start = ch * 64;
                const int cols = std::min(64, N - n_start);
                const uint8_t *const cbase = base_ptr + packed.blockOffset(ch, 0);
                const uint8_t *const nbase = (ch + 1 < n_chunks) ? (base_ptr + packed.blockOffset(ch + 1, 0)) : nullptr;

                bool tot_init = false;
                int in_tile = 0;

                decodeMXFP4All4zAMX(cbase, mxfp4_lut, mask_0F, w_buf[0]);

                for (int kb = 0; kb < active_kb_end; ++kb)
                {
                    const int cur = kb & 1;
                    const int nxt = cur ^ 1;
                    const bool first_in_tile = UseKTiles ? (in_tile == 0) : (kb == 0);
                    const bool fold_now = UseKTiles && (in_tile + 1 == bpt || kb + 1 == active_kb_end);
                    prefetchE8M0BlockAMX(
                        resolveE8M0StreamPtrAMX(cbase, nbase, kb, active_kb_end, 6, block_stride), _MM_HINT_T1);
                    const uint8_t *const meta = cbase + static_cast<size_t>(kb) * block_stride + data_off;
                    const __m512 sc_all[4] = {
                        loadE8M0ScaleAMX(meta, 0), loadE8M0ScaleAMX(meta, 1),
                        loadE8M0ScaleAMX(meta, 2), loadE8M0ScaleAMX(meta, 3)
                    };

                    for (int t0 = 0; t0 < num_tiles; t0 += 2)
                    {
                        const bool has_t1 = (t0 + 1 < num_tiles);
                        const int r0_base = t0 * 16;
                        const int r1_base = (t0 + 1) * 16;
                        const int m0 = std::min(16, m - r0_base);
                        const int m1 = has_t1 ? std::min(16, m - r1_base) : 0;
                        const size_t blk0 = static_cast<size_t>(t0 + prepacked_a.row_tile_offset) * static_cast<size_t>(prepacked_a.k_blocks) + static_cast<size_t>(kb);
                        const size_t blk1 = has_t1 ? (blk0 + static_cast<size_t>(prepacked_a.k_blocks)) : 0u;
                        const float *const s0 = prepacked_a.sa + blk0 * 16u;
                        const float *const s1 = has_t1 ? (prepacked_a.sa + blk1 * 16u) : nullptr;

                        _tile_loadd(4, prepacked_a.a_q8 + blk0 * 512u, 32);
                        if (has_t1)
                            _tile_loadd(6, prepacked_a.a_q8 + blk1 * 512u, 32);

                        auto launch_z = [&](int slot, int z) __attribute__((always_inline)) {
                            if (slot == 0)
                            {
                                _tile_zero(0);
                                _tile_loadd(5, w_buf[cur][z], 64);
                                _tile_dpbssd(0, 4, 5);
                                if (has_t1)
                                {
                                    _tile_zero(1);
                                    _tile_dpbssd(1, 6, 5);
                                }
                            }
                            else
                            {
                                _tile_zero(2);
                                _tile_loadd(7, w_buf[cur][z], 64);
                                _tile_dpbssd(2, 4, 7);
                                if (has_t1)
                                {
                                    _tile_zero(3);
                                    _tile_dpbssd(3, 6, 7);
                                }
                            }
                        };
                        auto store_z = [&](int slot) __attribute__((always_inline)) {
                            if (slot == 0)
                            {
                                _tile_stored(0, c_buf[0][0][0], 64);
                                if (has_t1) _tile_stored(1, c_buf[0][1][0], 64);
                            }
                            else
                            {
                                _tile_stored(2, c_buf[1][0][0], 64);
                                if (has_t1) _tile_stored(3, c_buf[1][1][0], 64);
                            }
                        };
                        auto drain_row = [&](int row_idx, const int32_t *c_row, __m512 sc, float sa_val, int col) __attribute__((always_inline)) {
                            __m512 v = first_in_tile ? vzero : _mm512_load_ps(acc[row_idx] + col);
                            v = accumSingleScaleRowAMX<Policy, false, false>(
                                v, c_row, sc, vzero, sa_val, 0.0f, 0.0f);
                            if constexpr (UseKTiles)
                            {
                                if (fold_now)
                                {
                                    if (!tot_init)
                                        _mm512_store_ps(tot[row_idx] + col, v);
                                    else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                        _mm512_store_ps(tot[row_idx] + col, addOrderedAVX512(_mm512_load_ps(tot[row_idx] + col), v));
                                    else
                                        _mm512_store_ps(tot[row_idx] + col, _mm512_add_ps(_mm512_load_ps(tot[row_idx] + col), v));
                                    return;
                                }
                            }
                            _mm512_store_ps(acc[row_idx] + col, v);
                        };
                        auto drain_z = [&](int slot, int z) __attribute__((always_inline)) {
                            const __m512 sc = sc_all[z];
                            const int col = z * 16;
                            for (int r = 0; r < m0; ++r)
                                drain_row(r0_base + r, c_buf[slot][0][r], sc, s0[r], col);
                            if (has_t1)
                            {
                                for (int r = 0; r < m1; ++r)
                                    drain_row(r1_base + r, c_buf[slot][1][r], sc, s1[r], col);
                            }
                        };

                        launch_z(0, 0);
                        launch_z(1, 1);
                        store_z(0);
                        launch_z(0, 2);
                        store_z(1);
                        drain_z(0, 0);
                        launch_z(1, 3);
                        store_z(0);
                        drain_z(1, 1);
                        if (t0 + 2 >= num_tiles && kb + 1 < active_kb_end)
                            decodeMXFP4All4zAMX(cbase + static_cast<size_t>(kb + 1) * block_stride, mxfp4_lut, mask_0F, w_buf[nxt]);
                        store_z(1);
                        drain_z(0, 2);
                        drain_z(1, 3);
                    }

                    if constexpr (UseKTiles)
                    {
                        if (fold_now)
                        {
                            tot_init = true;
                            in_tile = 0;
                        }
                        else
                        {
                            ++in_tile;
                        }
                    }
                }

                float (*const src)[64] = UseKTiles ? tot : acc;
                for (int r = 0; r < m; ++r)
                {
                    __m512 r0 = _mm512_load_ps(src[r] + 0);
                    __m512 r1 = _mm512_load_ps(src[r] + 16);
                    __m512 r2 = _mm512_load_ps(src[r] + 32);
                    __m512 r3 = _mm512_load_ps(src[r] + 48);
                    if constexpr (UseKTiles && Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        if (has_empty_tail)
                        {
                            r0 = addOrderedAVX512(r0, vzero);
                            r1 = addOrderedAVX512(r1, vzero);
                            r2 = addOrderedAVX512(r2, vzero);
                            r3 = addOrderedAVX512(r3, vzero);
                        }
                    }
                    float *const dst_row = output + static_cast<size_t>(r) * static_cast<size_t>(N) + n_start;
                    if (cols == 64)
                    {
                        _mm512_storeu_ps(dst_row + 0, r0);
                        _mm512_storeu_ps(dst_row + 16, r1);
                        _mm512_storeu_ps(dst_row + 32, r2);
                        _mm512_storeu_ps(dst_row + 48, r3);
                    }
                    else
                    {
                        alignas(64) float tmp[64];
                        _mm512_store_ps(tmp + 0, r0);
                        _mm512_store_ps(tmp + 16, r1);
                        _mm512_store_ps(tmp + 32, r2);
                        _mm512_store_ps(tmp + 48, r3);
                        std::memcpy(dst_row, tmp, static_cast<size_t>(cols) * sizeof(float));
                    }
                }
            }
        }
    } // namespace

    bool runDirectE8M0KbOuter4zAMX(
        const CPUNativeQuantisedPackedWeights &packed,
        const PrepackedAMXInputView &prepacked_a,
        int m,
        float *output,
        int k_tiles,
        int bpt) noexcept
    {
        if (m < 7 || !output || !packed.hasInterleavedData() ||
            !prepacked_a.a_q8 || !prepacked_a.sa ||
            prepacked_a.total_rows < m || prepacked_a.k_blocks < packed.blocks_per_row)
        {
            return false;
        }
        if (!packed.usesNibbleLUT() || packed.is_asymmetric ||
            packed.scaleEncoding() != CPUNativeQuantisedScaleEncoding::E8M0 ||
            packed.codebook_id != kNativeQuantisedMXFP4Codebook ||
            packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded ||
            packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale)
        {
            return false;
        }
        const int k_blocks = packed.blocks_per_row;
        const bool use_kt = (k_tiles > 1);
        const int eff_bpt = use_kt ? std::max(1, bpt) : k_blocks;
        const int active_kb_end = use_kt ? std::min(k_blocks, k_tiles * eff_bpt) : k_blocks;
        if (active_kb_end <= 0)
        {
            std::memset(output, 0, static_cast<size_t>(m) * static_cast<size_t>(packed.N) * sizeof(float));
            return true;
        }
        const int active_tiles = use_kt ? ((active_kb_end + eff_bpt - 1) / eff_bpt) : 1;
        const bool has_empty_tail = use_kt && (active_tiles < k_tiles);
        const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);

        AMXTileScope tile_scope(AMXCfgKind::SingleScale, std::min(16, m));

        auto dispatch = [&]<CPUProjectionNumericalPolicy Policy, bool UseKT>() {
            if (m <= 8)
                runDirectE8M0KbOuter4zSmallAMX<Policy, UseKT, 8, 1>(packed, prepacked_a, m, output, active_kb_end, eff_bpt, has_empty_tail);
            else if (m <= 12)
                runDirectE8M0KbOuter4zSmallAMX<Policy, UseKT, 12, 1>(packed, prepacked_a, m, output, active_kb_end, eff_bpt, has_empty_tail);
            else if (m <= 16)
                runDirectE8M0KbOuter4zSmallAMX<Policy, UseKT, 16, 1>(packed, prepacked_a, m, output, active_kb_end, eff_bpt, has_empty_tail);
            else if (m <= 32)
                runDirectE8M0KbOuter4zSmallAMX<Policy, UseKT, 16, 2>(packed, prepacked_a, m, output, active_kb_end, eff_bpt, has_empty_tail);
            else
                runDirectE8M0KbOuter4zLargeAMX<Policy, UseKT>(packed, prepacked_a, m, output, active_kb_end, eff_bpt, has_empty_tail);
        };

        if (gpu_aligned)
        {
            if (use_kt) dispatch.template operator()<CPUProjectionNumericalPolicy::GPUAlignedExpert, true>();
            else        dispatch.template operator()<CPUProjectionNumericalPolicy::GPUAlignedExpert, false>();
        }
        else
        {
            if (use_kt) dispatch.template operator()<CPUProjectionNumericalPolicy::BackendNative, true>();
            else        dispatch.template operator()<CPUProjectionNumericalPolicy::BackendNative, false>();
        }
        return true;
    }

} // namespace llaminar2::cpu::native_quantised::codebook_panels_amx

#else // !LLAMINAR_COMPILED_WITH_AMX

namespace llaminar2::cpu::native_quantised::codebook_panels_amx
{
    void enterAMXWorkerRegion() noexcept {}
    void leaveAMXWorkerRegion() noexcept {}

    void packAMXContiguousTile(
        const Q8_1Block *, const int16_t *, const float *, int, int, size_t,
        int8_t *, float *, float *, float *, int32_t *, int32_t *) noexcept
    {
    }

    void packAMXTwoTermTile(
        const Q8_1Block *, const Q8_1Block *, const int16_t *, const float *, int, int,
        int8_t *, float *, float *, float *, int32_t *, int32_t *) noexcept
    {
    }

    void packAMXIndexedRows(
        const Q8_1Block *const *, const int16_t *const *, const float *const *, int, int,
        int8_t *, float *, float *, float *, int32_t *, int32_t *) noexcept
    {
    }

    bool runCodebookStripChunkPanelAMX(
        const CPUNativeQuantisedPackedWeights &, const Q8_1Block *const *, int,
        float (*)[kPanelChunkColsAMX], int, int, int, int,
        const int16_t *const *, const float *const *, int,
        const PrepackedAMXInputView *) noexcept
    {
        return false;
    }

    bool runCodebookStripChunkKRangePanelAMX(
        const CPUNativeQuantisedPackedWeights &, const Q8_1Block *const *, int,
        float (*)[kPanelChunkColsAMX], int, int, int, int) noexcept
    {
        return false;
    }

    bool runCodebookContiguousBandPanelAMX(
        const CPUNativeQuantisedPackedWeights &, const Q8_1Block *, const int16_t *, const float *,
        int, int, float *, size_t, const float *, int, int, int, int, bool,
        const PrepackedAMXInputView *) noexcept
    {
        return false;
    }

    bool runCodebookTwoTermChunkPanelAMX(
        const CPUNativeQuantisedPackedWeights &, const Q8_1Block *, const Q8_1Block *,
        float *, size_t, int, int, int, const int16_t *, const float *, bool,
        const PrepackedAMXInputView *, bool) noexcept
    {
        return false;
    }

    void dotQ4ShadowTile16BatchAMX(
        const uint8_t *, size_t, int, int, const uint8_t *,
        const int8_t *, const float *, const float *, int, int,
        float (*)[16][16]) noexcept
    {
    }

    bool runDirectE8M0KbOuter4zAMX(
        const CPUNativeQuantisedPackedWeights &, const PrepackedAMXInputView &,
        int, float *, int, int) noexcept
    {
        return false;
    }
} // namespace llaminar2::cpu::native_quantised::codebook_panels_amx

#endif // LLAMINAR_COMPILED_WITH_AMX

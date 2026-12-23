/**
 * @file CPUNativeQuantisedGroupedMoE.cpp
 * @brief Single-OMP fused CPU grouped MoE FFN megakernel across all 18 codebooks and Scalar/AVX2/AVX-512.
 *
 * Eliminates both the expert-major Q8 activation copy and the full Gate/Up FP32
 * DRAM round-trip by indexing unique row-major router Q8 rows directly, running
 * LPT-sorted L1d-resident strips through fused Gate + Up -> SwiGLU -> Q8_1,
 * synchronizing once, and streaming weight-stationary Down directly into the
 * caller's destination route bank. Preserves exact ascending K-partition FP32
 * reduction order bitwise identical to serial M=1 decode and GPU-aligned MoE.
 */
#include "CPUNativeQuantisedGemmKernel.h"
#include "CPUNativeQuantisedPackedWeightsSIMD.h"
#include "CPUNativeQuantisedGemv.h"
#include "CPUNativeMXFP4GroupedAVX512.h"
#include "CPUNativeQuantisedScalarReference.h"
#include "CPUNativeQuantisedTileConfig.h"
#if defined(__AVX2__)
#include "CPUNativeX86PackedPrefill.h"
#endif
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "kernels/cpu/primitives/GPUAlignedExpertQ8Primitives.h"
#include "kernels/cpu/primitives/SwiGLUPrimitives.h"
#include "utils/CPUFeatures.h"
#include "utils/Logger.h"
#include "utils/OpenMPUtils.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace llaminar2::cpu::native_quantised
{
namespace
{
    constexpr int kStripMaxRows = 64;
    constexpr int kChunkCols = 64;

    /** @return Whether the runtime ISA executes the native AArch64 tiles (not the explicit scalar reference). */
    [[maybe_unused]] constexpr bool nativeNEONISA(ISALevel isa) noexcept
    {
        return isa == ISALevel::NEON || isa == ISALevel::NEONDotProd;
    }

    /**
     * @brief Bound skewed native ARM prefill strips in complete four-row tiles.
     * @param down One validated route-row span per locally active expert.
     * @param workers Actual original workshare team width.
     * @param isa Admitted runtime instruction family.
     * @return Positive strip extent, a multiple of the projection's native row tile.
     *
     * The whole-expert path owns all columns of a strip through Down. A hot
     * expert with more than one mean worker's tile budget should not keep
     * the rest of the team waiting behind a 64-row task. Four tiles retain
     * coarse work and weight reuse; only the last strip may have a row tail.
     * The canonical per-row K tree, phase ownership and output views do not move.
     */
    int wholeExpertStripRows(std::span<const CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc> down,
                             int workers, ISALevel isa) noexcept
    {
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (nativeNEONISA(isa) && workers > 1 &&
            std::all_of(down.begin(), down.end(), [](const auto &d) { return d.purpose == ProjectionRowsPurpose::Prefill; }))
        {
            constexpr std::size_t rowTile = 4;
            constexpr std::size_t minimumTiles = 4;
            static_assert(kStripMaxRows % rowTile == 0);
            std::size_t tiles = 0;
            for (const auto &d : down)
                tiles += 1u + (static_cast<std::size_t>(d.rows) - 1u) / rowTile;
            const auto ideal = 1u + (tiles - 1u) / static_cast<std::size_t>(workers);
            return static_cast<int>(rowTile * std::clamp(ideal, minimumTiles, kStripMaxRows / rowTile));
        }
#else
        if (workers > 1 && down.size() <= static_cast<size_t>(workers * 6) &&
            std::all_of(down.begin(), down.end(), [](const auto &d) { return d.purpose == ProjectionRowsPurpose::Prefill; }))
        {
            return 32;
        }
        (void)isa;
#endif
        return kStripMaxRows;
    }

    struct Phase1StripTask
    {
        int expert_idx;
        int chunk;
        int strip_begin;
        int strip_rows;
    };

    struct Phase2StripTask
    {
        int expert_idx;
        int chunk_begin;
        int chunk_count;
        int strip_begin;
        int strip_rows;
    };

    struct SinglePassExpertTask
    {
        int expert_idx;
        int strip_begin;
        int strip_rows;
    };

    struct TileConfigCacheKey
    {
        uint8_t codebook_id = 0;
        CPUNativeQuantisedEncoding encoding = CPUNativeQuantisedEncoding::SignedInt8SingleScale;
        bool is_asymmetric = false;
        CPUProjectionNumericalPolicy numerical_policy = CPUProjectionNumericalPolicy::BackendNative;
        int n = 0;
        int k = 0;
        bool operator==(const TileConfigCacheKey &) const = default;
    };

    struct TileConfigCacheEntry
    {
        TileConfigCacheKey key{};
        int k_tiles = 1;
        int k_blocks_per_tile = 1;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i lut512 = _mm512_setzero_si512();
#endif
#if defined(__AVX2__)
        __m256i lut256 = _mm256_setzero_si256();
#endif
    };

    struct PreparedMatrixInfo
    {
        const CPUNativeQuantisedPackedWeights *packed = nullptr;
        int k_blocks = 0;
        int k_tiles = 1;
        int k_blocks_per_tile = 1;
        bool is_nibble = false;
        bool is_signed_int8 = false;
        bool is_compact_ms = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        __m512i lut512 = _mm512_setzero_si512();
#endif
#if defined(__AVX2__)
        __m256i lut256 = _mm256_setzero_si256();
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
        CPUNativeNEONMoEChunk::AdmittedView neon_view{}; ///< Admitted native view of @ref packed.
        multi_scale::NEONByteDot neon_dot = multi_scale::NEONByteDot::ASIMD; ///< Admitted native integer family.
#endif
    };

    inline PreparedMatrixInfo prepareMatrixInfoCached(
        const CPUNativeQuantisedPackedWeights &packed,
        int n,
        int k,
        int workers,
        const CPUCacheGeometry &cache,
        std::array<TileConfigCacheEntry, 16> &tile_cache,
        size_t &tile_cache_count)
    {
        PreparedMatrixInfo info{};
        info.packed = &packed;
        info.k_blocks = packed.blocks_per_row;
        info.is_nibble = packed.usesNibbleLUT();
        info.is_signed_int8 = packed.usesSignedInt8SingleScale() && !packed.is_asymmetric;
        info.is_compact_ms = packed.usesCompactMultiScale();
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (nativeNEONISA(activeISALevel()))
        {
            // The native tile owns the canonical K tree of native serial decode.
            info.neon_view = CPUNativeNEONMoEChunk::admit(packed);
            info.neon_dot = neon_execution::instruction(ISAPath::AUTO);
            info.k_tiles = CPUNativeNEONMoEChunk::partitions(info.neon_view.get());
            info.k_blocks_per_tile = (info.k_blocks + info.k_tiles - 1) / info.k_tiles;
            (void)n; (void)k; (void)workers; (void)cache; (void)tile_cache; (void)tile_cache_count;
            return info;
        }
#endif

        const TileConfigCacheKey key{
            packed.codebook_id,
            packed.encoding,
            packed.is_asymmetric,
            packed.numerical_policy,
            n,
            k};
        for (size_t i = 0; i < tile_cache_count; ++i)
        {
            if (tile_cache[i].key == key)
            {
                info.k_tiles = tile_cache[i].k_tiles;
                info.k_blocks_per_tile = tile_cache[i].k_blocks_per_tile;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                info.lut512 = tile_cache[i].lut512;
#endif
#if defined(__AVX2__)
                info.lut256 = tile_cache[i].lut256;
#endif
                return info;
            }
        }

        const auto cfg = serialTileConfigForPreparedProjection(
            packed.preparedFootprint(),
            packed.codebook_id,
            packed.numerical_policy,
            n,
            k,
            workers,
            cache);
        info.k_tiles = std::max(1, cfg.k_tiles);
        info.k_blocks_per_tile = (info.k_blocks + info.k_tiles - 1) / info.k_tiles;
        // Per MoEProjectionNumericalContract::oneNativeQuantisedBlockPerOrderedPartition,
        // when every ordered partition contains exactly one Q8 block (e.g., K <= 512),
        // accumulating partitions from +0 and folding left-to-right is bitwise identical
        // to one contiguous ascending K loop from +0, eliminating k_tiles x dispatch
        // and stack-fold overhead.
        if (info.k_tiles > 1 && info.k_tiles == info.k_blocks && info.k_blocks_per_tile == 1)
        {
            info.k_tiles = 1;
            info.k_blocks_per_tile = info.k_blocks;
        }
        const bool needs_lut = info.is_nibble && nibbleDecodeKind(packed.codebook_id) == NibbleDecodeKind::LUT;
        (void)needs_lut;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (needs_lut)
            info.lut512 = build_decode_lut(packed.codebook_id);
#endif
#if defined(__AVX2__)
        if (needs_lut)
            info.lut256 = build_decode_lut_avx2_for_codebook(packed.codebook_id);
#endif
        if (tile_cache_count < tile_cache.size())
        {
            auto &slot = tile_cache[tile_cache_count++];
            slot.key = key;
            slot.k_tiles = info.k_tiles;
            slot.k_blocks_per_tile = info.k_blocks_per_tile;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            slot.lut512 = info.lut512;
#endif
#if defined(__AVX2__)
            slot.lut256 = info.lut256;
#endif
        }
        return info;
    }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    /** @brief Three-row 4z single-pass UnsignedInt8 (`Q8_0`) AVX-512 kernel for grouped MoE strips. */
    template <CPUProjectionNumericalPolicy Policy>
    inline void gemm_3row_unsigned_int8_4z_impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *rows,
        float (*out_buf)[64],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt,
        int kb_origin = 0) noexcept
    {
        const uint8_t *const base = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
        const Q8_1Block *const r0 = rows[0], *const r1 = rows[1], *const r2 = rows[2];
        alignas(64) float red_buf[3][64];

        for (int kt = 0; kt < k_tiles; ++kt)
        {
            const int kb_start = (k_tiles <= 1) ? kb_origin : (kb_origin + kt * bpt);
            const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
            __m512 fp00 = _mm512_setzero_ps(), fp01 = _mm512_setzero_ps(), fp02 = _mm512_setzero_ps(), fp03 = _mm512_setzero_ps();
            __m512 fp10 = _mm512_setzero_ps(), fp11 = _mm512_setzero_ps(), fp12 = _mm512_setzero_ps(), fp13 = _mm512_setzero_ps();
            __m512 fp20 = _mm512_setzero_ps(), fp21 = _mm512_setzero_ps(), fp22 = _mm512_setzero_ps(), fp23 = _mm512_setzero_ps();

            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const Q8_1Block &a0 = r0[kb], &a1 = r1[kb], &a2 = r2[kb];
                const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                __m512i i00 = _mm512_setzero_si512(), i01 = _mm512_setzero_si512(), i02 = _mm512_setzero_si512(), i03 = _mm512_setzero_si512();
                __m512i i10 = _mm512_setzero_si512(), i11 = _mm512_setzero_si512(), i12 = _mm512_setzero_si512(), i13 = _mm512_setzero_si512();
                __m512i i20 = _mm512_setzero_si512(), i21 = _mm512_setzero_si512(), i22 = _mm512_setzero_si512(), i23 = _mm512_setzero_si512();

                const __m512i sign_bit = _mm512_set1_epi8(-128);
                for (int g = 0; g < 8; ++g)
                {
                    int32_t w0, w1, w2;
                    std::memcpy(&w0, a0.qs + g * 4, 4); std::memcpy(&w1, a1.qs + g * 4, 4); std::memcpy(&w2, a2.qs + g * 4, 4);
                    const __m512i a0_bc = _mm512_set1_epi32(w0), a1_bc = _mm512_set1_epi32(w1), a2_bc = _mm512_set1_epi32(w2);
                    const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;
                    const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp + 0), sign_bit);
                    i00 = _mm512_dpbusd_epi32(i00, b0, a0_bc); i10 = _mm512_dpbusd_epi32(i10, b0, a1_bc); i20 = _mm512_dpbusd_epi32(i20, b0, a2_bc);
                    const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
                    i01 = _mm512_dpbusd_epi32(i01, b1, a0_bc); i11 = _mm512_dpbusd_epi32(i11, b1, a1_bc); i21 = _mm512_dpbusd_epi32(i21, b1, a2_bc);
                    const __m512i b2 = _mm512_xor_si512(_mm512_load_si512(gp + 128), sign_bit);
                    i02 = _mm512_dpbusd_epi32(i02, b2, a0_bc); i12 = _mm512_dpbusd_epi32(i12, b2, a1_bc); i22 = _mm512_dpbusd_epi32(i22, b2, a2_bc);
                    const __m512i b3 = _mm512_xor_si512(_mm512_load_si512(gp + 192), sign_bit);
                    i03 = _mm512_dpbusd_epi32(i03, b3, a0_bc); i13 = _mm512_dpbusd_epi32(i13, b3, a1_bc); i23 = _mm512_dpbusd_epi32(i23, b3, a2_bc);
                }
                const __m512i ub0 = _mm512_set1_epi32(static_cast<int32_t>(a0.sum_qs) * 128);
                const __m512i ub1 = _mm512_set1_epi32(static_cast<int32_t>(a1.sum_qs) * 128);
                const __m512i ub2 = _mm512_set1_epi32(static_cast<int32_t>(a2.sum_qs) * 128);
                const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + packed.data_stride);
                const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                const float d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                const float d2 = nativeQuantisedFP16ScaleToFP32(a2.d);
                const __m512 s0 = loadScales512(packed, sc_ptr + 0);
                fp00 = accumulateSingleScaleBlockAVX512(fp00, _mm512_sub_epi32(i00, ub0), s0, d0, Policy);
                fp10 = accumulateSingleScaleBlockAVX512(fp10, _mm512_sub_epi32(i10, ub1), s0, d1, Policy);
                fp20 = accumulateSingleScaleBlockAVX512(fp20, _mm512_sub_epi32(i20, ub2), s0, d2, Policy);
                const __m512 s1 = loadScales512(packed, sc_ptr + 16);
                fp01 = accumulateSingleScaleBlockAVX512(fp01, _mm512_sub_epi32(i01, ub0), s1, d0, Policy);
                fp11 = accumulateSingleScaleBlockAVX512(fp11, _mm512_sub_epi32(i11, ub1), s1, d1, Policy);
                fp21 = accumulateSingleScaleBlockAVX512(fp21, _mm512_sub_epi32(i21, ub2), s1, d2, Policy);
                const __m512 s2 = loadScales512(packed, sc_ptr + 32);
                fp02 = accumulateSingleScaleBlockAVX512(fp02, _mm512_sub_epi32(i02, ub0), s2, d0, Policy);
                fp12 = accumulateSingleScaleBlockAVX512(fp12, _mm512_sub_epi32(i12, ub1), s2, d1, Policy);
                fp22 = accumulateSingleScaleBlockAVX512(fp22, _mm512_sub_epi32(i22, ub2), s2, d2, Policy);
                const __m512 s3 = loadScales512(packed, sc_ptr + 48);
                fp03 = accumulateSingleScaleBlockAVX512(fp03, _mm512_sub_epi32(i03, ub0), s3, d0, Policy);
                fp13 = accumulateSingleScaleBlockAVX512(fp13, _mm512_sub_epi32(i13, ub1), s3, d1, Policy);
                fp23 = accumulateSingleScaleBlockAVX512(fp23, _mm512_sub_epi32(i23, ub2), s3, d2, Policy);
            }

            if (k_tiles <= 1)
            {
                _mm512_store_ps(out_buf[0] + 0, fp00); _mm512_store_ps(out_buf[0] + 16, fp01);
                _mm512_store_ps(out_buf[0] + 32, fp02); _mm512_store_ps(out_buf[0] + 48, fp03);
                _mm512_store_ps(out_buf[1] + 0, fp10); _mm512_store_ps(out_buf[1] + 16, fp11);
                _mm512_store_ps(out_buf[1] + 32, fp12); _mm512_store_ps(out_buf[1] + 48, fp13);
                _mm512_store_ps(out_buf[2] + 0, fp20); _mm512_store_ps(out_buf[2] + 16, fp21);
                _mm512_store_ps(out_buf[2] + 32, fp22); _mm512_store_ps(out_buf[2] + 48, fp23);
            }
            else if (kt == 0)
            {
                _mm512_store_ps(red_buf[0] + 0, fp00); _mm512_store_ps(red_buf[0] + 16, fp01);
                _mm512_store_ps(red_buf[0] + 32, fp02); _mm512_store_ps(red_buf[0] + 48, fp03);
                _mm512_store_ps(red_buf[1] + 0, fp10); _mm512_store_ps(red_buf[1] + 16, fp11);
                _mm512_store_ps(red_buf[1] + 32, fp12); _mm512_store_ps(red_buf[1] + 48, fp13);
                _mm512_store_ps(red_buf[2] + 0, fp20); _mm512_store_ps(red_buf[2] + 16, fp21);
                _mm512_store_ps(red_buf[2] + 32, fp22); _mm512_store_ps(red_buf[2] + 48, fp23);
            }
            else
            {
                const bool last = (kt + 1 == k_tiles);
                float *d0 = last ? out_buf[0] : red_buf[0];
                float *d1 = last ? out_buf[1] : red_buf[1];
                float *d2 = last ? out_buf[2] : red_buf[2];
                _mm512_store_ps(d0 + 0,  addOrderedAVX512(_mm512_load_ps(red_buf[0] + 0),  fp00));
                _mm512_store_ps(d0 + 16, addOrderedAVX512(_mm512_load_ps(red_buf[0] + 16), fp01));
                _mm512_store_ps(d0 + 32, addOrderedAVX512(_mm512_load_ps(red_buf[0] + 32), fp02));
                _mm512_store_ps(d0 + 48, addOrderedAVX512(_mm512_load_ps(red_buf[0] + 48), fp03));
                _mm512_store_ps(d1 + 0,  addOrderedAVX512(_mm512_load_ps(red_buf[1] + 0),  fp10));
                _mm512_store_ps(d1 + 16, addOrderedAVX512(_mm512_load_ps(red_buf[1] + 16), fp11));
                _mm512_store_ps(d1 + 32, addOrderedAVX512(_mm512_load_ps(red_buf[1] + 32), fp12));
                _mm512_store_ps(d1 + 48, addOrderedAVX512(_mm512_load_ps(red_buf[1] + 48), fp13));
                _mm512_store_ps(d2 + 0,  addOrderedAVX512(_mm512_load_ps(red_buf[2] + 0),  fp20));
                _mm512_store_ps(d2 + 16, addOrderedAVX512(_mm512_load_ps(red_buf[2] + 16), fp21));
                _mm512_store_ps(d2 + 32, addOrderedAVX512(_mm512_load_ps(red_buf[2] + 32), fp22));
                _mm512_store_ps(d2 + 48, addOrderedAVX512(_mm512_load_ps(red_buf[2] + 48), fp23));
            }
        }
    }

    __attribute__((noinline)) void gemm_3row_unsigned_int8_4z(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *rows,
        float (*out_buf)[64],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt,
        int kb_origin = 0) noexcept
    {
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            gemm_3row_unsigned_int8_4z_impl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, rows, out_buf, chunk, k_blocks, k_tiles, bpt, kb_origin);
        else
            gemm_3row_unsigned_int8_4z_impl<CPUProjectionNumericalPolicy::BackendNative>(
                packed, rows, out_buf, chunk, k_blocks, k_tiles, bpt, kb_origin);
    }

    /**
     * @brief Exact 0-ULP 16-col (1-ZMM / 64B cache-line) SignedInt8SingleScale (Q8_0) AVX-512 GEMV.
     *
     * Increases task parallelism 4x on low-M/low-expert CPU follower decode (e.g. 1-2 active experts
     * at TP2 intermediate=256 -> 32-64 Gate/Up tasks across 28 physical cores instead of 8-16) with
     * zero wasted cache-line bytes (1 ZMM = 64 B) and exact K-partition accumulation order.
     */
    template <CPUProjectionNumericalPolicy Policy>
    inline void runSignedInt8Subchunk16AVX512Impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *rows,
        int strip_rows,
        float (*out_buf)[16],
        int chunk,
        int z_sub,
        int k_blocks,
        int k_tiles,
        int bpt) noexcept
    {
        const uint8_t *const base = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
        const size_t z_byte_off = static_cast<size_t>(z_sub) * 64u;
        const int z_col_off = z_sub * 16;
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        for (int r = 0; r < strip_rows; ++r)
        {
            const Q8_1Block *const row = rows[r];
            __m512 total = _mm512_setzero_ps();
            for (int kt = 0; kt < k_tiles; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? 0 : kt * bpt;
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                __m512 fp = _mm512_setzero_ps();
                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const Q8_1Block &a = row[kb];
                    const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride + z_byte_off;
                    __m512i iacc = _mm512_setzero_si512();
                    for (int g = 0; g < 8; ++g)
                    {
                        int32_t w;
                        std::memcpy(&w, a.qs + g * 4, 4);
                        const __m512i a_bc = _mm512_set1_epi32(w);
                        const __m512i b = _mm512_xor_si512(_mm512_load_si512(unit + static_cast<size_t>(g) * 256u), sign_bit);
                        iacc = _mm512_dpbusd_epi32(iacc, b, a_bc);
                    }
                    const __m512i ub = _mm512_set1_epi32(static_cast<int32_t>(a.sum_qs) * 128);
                    const __m512 sc = loadScales512(packed, packed.admittedChunkScales(chunk, kb) + z_col_off);
                    const float d = nativeQuantisedFP16ScaleToFP32(a.d);
                    fp = accumulateSingleScaleBlockAVX512(fp, _mm512_sub_epi32(iacc, ub), sc, d, Policy);
                }
                total = (kt == 0) ? fp : addOrderedAVX512(total, fp);
            }
            _mm512_store_ps(out_buf[r], total);
        }
    }

    __attribute__((noinline)) void runSignedInt8Subchunk16AVX512(
        const PreparedMatrixInfo &m,
        const Q8_1Block *const *rows,
        int strip_rows,
        float (*out_buf)[16],
        int chunk,
        int z_sub) noexcept
    {
        if (m.packed->numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            runSignedInt8Subchunk16AVX512Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                *m.packed, rows, strip_rows, out_buf, chunk, z_sub, m.k_blocks, m.k_tiles, m.k_blocks_per_tile);
        else
            runSignedInt8Subchunk16AVX512Impl<CPUProjectionNumericalPolicy::BackendNative>(
                *m.packed, rows, strip_rows, out_buf, chunk, z_sub, m.k_blocks, m.k_tiles, m.k_blocks_per_tile);
    }

    /** @brief Return true when this prepared matrix supports 0-ULP 16-col AVX-512 subchunk decode. */
    [[nodiscard]] inline bool supportsFineSubchunk16AVX512(const PreparedMatrixInfo &m) noexcept
    {
        const auto &p = *m.packed;
        return m.is_signed_int8 ||
               p.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded ||
               p.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale ||
               p.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale ||
               p.usesQ6KNativeDualScale();
    }

    /**
     * @brief Exact 0-ULP 16-col (1-ZMM) AVX-512 subchunk dispatcher across Q8_0, Q4_K, IQ4_XS, Q5_0/Q5_1, and Q6_K.
     *
     * Enables 4x finer task parallelism on low-M/low-expert CPU follower decode (e.g. 3 active experts
     * at TP2 intermediate=320 -> 120 Gate/Up tasks across 28 physical cores instead of 30) while preserving
     * exact ascending K-partition FP32 accumulation order.
     */
    __attribute__((noinline)) void runFineSubchunk16AVX512(
        const PreparedMatrixInfo &m,
        const Q8_1Block *const *rows,
        int strip_rows,
        float (*out_buf)[16],
        int chunk,
        int z_sub) noexcept
    {
        const auto &packed = *m.packed;
        if (m.is_signed_int8)
        {
            runSignedInt8Subchunk16AVX512(m, rows, strip_rows, out_buf, chunk, z_sub);
            return;
        }
        const int k_blocks = m.k_blocks;
        const int k_tiles = m.k_tiles;
        const int bpt = m.k_blocks_per_tile;
        if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded ||
            packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale)
        {
            auto run_coded = [&]<std::size_t R>(int r0) {
                std::array<const Q8_1Block *, R> in{};
                std::array<float *, R> out{};
                for (std::size_t i = 0; i < R; ++i) { in[i] = rows[r0 + static_cast<int>(i)]; out[i] = out_buf[r0 + static_cast<int>(i)]; }
                if (k_tiles <= 1)
                    projectCodedNibbleSubchunk16AVX512<R, multi_scale::Reduction::Contiguous>(
                        packed, in, out, chunk, z_sub, 0, k_blocks, m.lut512, false);
                else
                    projectCodedNibbleSubchunk16AVX512<R, multi_scale::Reduction::OrderedPartitions>(
                        packed, in, out, chunk, z_sub, 0, k_blocks, m.lut512, false, k_tiles, bpt);
            };
            int r = 0;
            for (; r + 4 <= strip_rows; r += 4) run_coded.template operator()<4>(r);
            if (r + 3 <= strip_rows) { run_coded.template operator()<3>(r); r += 3; }
            if (r + 2 <= strip_rows) { run_coded.template operator()<2>(r); r += 2; }
            for (; r < strip_rows; ++r) run_coded.template operator()<1>(r);
            return;
        }
        alignas(64) float p0[16], p1[16], p2[16], p3[16];
        auto fold16 = [](float *dst, const float *src) noexcept {
            _mm512_store_ps(dst, addOrderedAVX512(_mm512_load_ps(dst), _mm512_load_ps(src)));
        };
        const bool is_q5 = (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale);
        for (int kt = 0; kt < k_tiles; ++kt)
        {
            const int kb_start = (k_tiles <= 1) ? 0 : kt * bpt;
            const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
            const bool first = (kt == 0);
            auto run_group = [&]<std::size_t R>(int r0) {
                std::array<const Q8_1Block *, R> in{};
                std::array<float *, R> dst{};
                float *tmp[4] = {p0, p1, p2, p3};
                for (std::size_t i = 0; i < R; ++i)
                {
                    in[i] = rows[r0 + static_cast<int>(i)];
                    dst[i] = first ? out_buf[r0 + static_cast<int>(i)] : tmp[i];
                }
                if (is_q5)
                    q5::dispatchSubchunk16<R>(packed, in, dst, chunk, z_sub, kb_start, kb_end, false);
                else
                    gemmQ6KNativeSubchunk16AVX512<R>(packed, in, dst, chunk, z_sub, kb_start, kb_end, false);
                if (!first)
                    for (std::size_t i = 0; i < R; ++i)
                        fold16(out_buf[r0 + static_cast<int>(i)], tmp[i]);
            };
            int r = 0;
            for (; r + 4 <= strip_rows; r += 4) run_group.template operator()<4>(r);
            if (r + 3 <= strip_rows) { run_group.template operator()<3>(r); r += 3; }
            if (r + 2 <= strip_rows) { run_group.template operator()<2>(r); r += 2; }
            for (; r < strip_rows; ++r) run_group.template operator()<1>(r);
        }
    }

    /**
     * @brief Six-row 2z single-term UnsignedInt8 (`Q8_0`) AVX-512 kernel for grouped MoE strips.
     *
     * Halves weight loads, sign-XORs, and scale loads per VNNI compared to 3-row 4z while
     * staying strictly within the 32-ZMM register budget (24 accumulators + 8 temps, 0 spills)
     * and preserving exact ascending K-partition FP32 reduction order.
     */
    template <CPUProjectionNumericalPolicy Policy>
    inline void gemm_6row_unsigned_int8_2z_impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *rows,
        float (*out_buf)[64],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt,
        int kb_origin = 0) noexcept
    {
        const uint8_t *const base = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
        const Q8_1Block *const r0 = rows[0], *const r1 = rows[1], *const r2 = rows[2];
        const Q8_1Block *const r3 = rows[3], *const r4 = rows[4], *const r5 = rows[5];
        alignas(64) float red_buf[6][64];

        for (int kt = 0; kt < k_tiles; ++kt)
        {
            const int kb_start = (k_tiles <= 1) ? kb_origin : (kb_origin + kt * bpt);
            const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
            const bool last = (kt + 1 == k_tiles);

            for (int zbase = 0; zbase < 4; zbase += 2)
            {
                __m512 fp0_0 = _mm512_setzero_ps(), fp0_1 = _mm512_setzero_ps();
                __m512 fp1_0 = _mm512_setzero_ps(), fp1_1 = _mm512_setzero_ps();
                __m512 fp2_0 = _mm512_setzero_ps(), fp2_1 = _mm512_setzero_ps();
                __m512 fp3_0 = _mm512_setzero_ps(), fp3_1 = _mm512_setzero_ps();
                __m512 fp4_0 = _mm512_setzero_ps(), fp4_1 = _mm512_setzero_ps();
                __m512 fp5_0 = _mm512_setzero_ps(), fp5_1 = _mm512_setzero_ps();

                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const Q8_1Block &a0 = r0[kb], &a1 = r1[kb], &a2 = r2[kb];
                    const Q8_1Block &a3 = r3[kb], &a4 = r4[kb], &a5 = r5[kb];
                    const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                    __m512i i0_0 = _mm512_setzero_si512(), i0_1 = _mm512_setzero_si512();
                    __m512i i1_0 = _mm512_setzero_si512(), i1_1 = _mm512_setzero_si512();
                    __m512i i2_0 = _mm512_setzero_si512(), i2_1 = _mm512_setzero_si512();
                    __m512i i3_0 = _mm512_setzero_si512(), i3_1 = _mm512_setzero_si512();
                    __m512i i4_0 = _mm512_setzero_si512(), i4_1 = _mm512_setzero_si512();
                    __m512i i5_0 = _mm512_setzero_si512(), i5_1 = _mm512_setzero_si512();

                    const __m512i sign_bit = _mm512_set1_epi8(-128);
                    for (int g = 0; g < 8; ++g)
                    {
                        int32_t w0, w1, w2, w3, w4, w5;
                        std::memcpy(&w0, a0.qs + g * 4, 4); std::memcpy(&w1, a1.qs + g * 4, 4);
                        std::memcpy(&w2, a2.qs + g * 4, 4); std::memcpy(&w3, a3.qs + g * 4, 4);
                        std::memcpy(&w4, a4.qs + g * 4, 4); std::memcpy(&w5, a5.qs + g * 4, 4);
                        const __m512i a0_bc = _mm512_set1_epi32(w0), a1_bc = _mm512_set1_epi32(w1);
                        const __m512i a2_bc = _mm512_set1_epi32(w2), a3_bc = _mm512_set1_epi32(w3);
                        const __m512i a4_bc = _mm512_set1_epi32(w4), a5_bc = _mm512_set1_epi32(w5);
                        const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + static_cast<size_t>(zbase) * 64u;
                        const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp), sign_bit);
                        i0_0 = _mm512_dpbusd_epi32(i0_0, b0, a0_bc); i1_0 = _mm512_dpbusd_epi32(i1_0, b0, a1_bc);
                        i2_0 = _mm512_dpbusd_epi32(i2_0, b0, a2_bc); i3_0 = _mm512_dpbusd_epi32(i3_0, b0, a3_bc);
                        i4_0 = _mm512_dpbusd_epi32(i4_0, b0, a4_bc); i5_0 = _mm512_dpbusd_epi32(i5_0, b0, a5_bc);
                        const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
                        i0_1 = _mm512_dpbusd_epi32(i0_1, b1, a0_bc); i1_1 = _mm512_dpbusd_epi32(i1_1, b1, a1_bc);
                        i2_1 = _mm512_dpbusd_epi32(i2_1, b1, a2_bc); i3_1 = _mm512_dpbusd_epi32(i3_1, b1, a3_bc);
                        i4_1 = _mm512_dpbusd_epi32(i4_1, b1, a4_bc); i5_1 = _mm512_dpbusd_epi32(i5_1, b1, a5_bc);
                    }
                    const __m512i u0 = _mm512_set1_epi32(static_cast<int32_t>(a0.sum_qs) * 128);
                    const __m512i u1 = _mm512_set1_epi32(static_cast<int32_t>(a1.sum_qs) * 128);
                    const __m512i u2 = _mm512_set1_epi32(static_cast<int32_t>(a2.sum_qs) * 128);
                    const __m512i u3 = _mm512_set1_epi32(static_cast<int32_t>(a3.sum_qs) * 128);
                    const __m512i u4 = _mm512_set1_epi32(static_cast<int32_t>(a4.sum_qs) * 128);
                    const __m512i u5 = _mm512_set1_epi32(static_cast<int32_t>(a5.sum_qs) * 128);
                    const uint16_t *const sc_ptr = reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + zbase * 16;
                    const __m512 sc0 = loadScales512(packed, sc_ptr);
                    const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
                    const float d0 = nativeQuantisedFP16ScaleToFP32(a0.d), d1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                    const float d2 = nativeQuantisedFP16ScaleToFP32(a2.d), d3 = nativeQuantisedFP16ScaleToFP32(a3.d);
                    const float d4 = nativeQuantisedFP16ScaleToFP32(a4.d), d5 = nativeQuantisedFP16ScaleToFP32(a5.d);

                    fp0_0 = accumulateSingleScaleBlockAVX512(fp0_0, _mm512_sub_epi32(i0_0, u0), sc0, d0, Policy);
                    fp0_1 = accumulateSingleScaleBlockAVX512(fp0_1, _mm512_sub_epi32(i0_1, u0), sc1, d0, Policy);
                    fp1_0 = accumulateSingleScaleBlockAVX512(fp1_0, _mm512_sub_epi32(i1_0, u1), sc0, d1, Policy);
                    fp1_1 = accumulateSingleScaleBlockAVX512(fp1_1, _mm512_sub_epi32(i1_1, u1), sc1, d1, Policy);
                    fp2_0 = accumulateSingleScaleBlockAVX512(fp2_0, _mm512_sub_epi32(i2_0, u2), sc0, d2, Policy);
                    fp2_1 = accumulateSingleScaleBlockAVX512(fp2_1, _mm512_sub_epi32(i2_1, u2), sc1, d2, Policy);
                    fp3_0 = accumulateSingleScaleBlockAVX512(fp3_0, _mm512_sub_epi32(i3_0, u3), sc0, d3, Policy);
                    fp3_1 = accumulateSingleScaleBlockAVX512(fp3_1, _mm512_sub_epi32(i3_1, u3), sc1, d3, Policy);
                    fp4_0 = accumulateSingleScaleBlockAVX512(fp4_0, _mm512_sub_epi32(i4_0, u4), sc0, d4, Policy);
                    fp4_1 = accumulateSingleScaleBlockAVX512(fp4_1, _mm512_sub_epi32(i4_1, u4), sc1, d4, Policy);
                    fp5_0 = accumulateSingleScaleBlockAVX512(fp5_0, _mm512_sub_epi32(i5_0, u5), sc0, d5, Policy);
                    fp5_1 = accumulateSingleScaleBlockAVX512(fp5_1, _mm512_sub_epi32(i5_1, u5), sc1, d5, Policy);
                }

                const int col0 = zbase * 16;
                const int col1 = (zbase + 1) * 16;
                if (k_tiles <= 1)
                {
                    _mm512_store_ps(out_buf[0] + col0, fp0_0); _mm512_store_ps(out_buf[0] + col1, fp0_1);
                    _mm512_store_ps(out_buf[1] + col0, fp1_0); _mm512_store_ps(out_buf[1] + col1, fp1_1);
                    _mm512_store_ps(out_buf[2] + col0, fp2_0); _mm512_store_ps(out_buf[2] + col1, fp2_1);
                    _mm512_store_ps(out_buf[3] + col0, fp3_0); _mm512_store_ps(out_buf[3] + col1, fp3_1);
                    _mm512_store_ps(out_buf[4] + col0, fp4_0); _mm512_store_ps(out_buf[4] + col1, fp4_1);
                    _mm512_store_ps(out_buf[5] + col0, fp5_0); _mm512_store_ps(out_buf[5] + col1, fp5_1);
                }
                else if (kt == 0)
                {
                    _mm512_store_ps(red_buf[0] + col0, fp0_0); _mm512_store_ps(red_buf[0] + col1, fp0_1);
                    _mm512_store_ps(red_buf[1] + col0, fp1_0); _mm512_store_ps(red_buf[1] + col1, fp1_1);
                    _mm512_store_ps(red_buf[2] + col0, fp2_0); _mm512_store_ps(red_buf[2] + col1, fp2_1);
                    _mm512_store_ps(red_buf[3] + col0, fp3_0); _mm512_store_ps(red_buf[3] + col1, fp3_1);
                    _mm512_store_ps(red_buf[4] + col0, fp4_0); _mm512_store_ps(red_buf[4] + col1, fp4_1);
                    _mm512_store_ps(red_buf[5] + col0, fp5_0); _mm512_store_ps(red_buf[5] + col1, fp5_1);
                }
                else
                {
                    auto fold_row = [&](int r, __m512 v0, __m512 v1) {
                        float *dst = last ? out_buf[r] : red_buf[r];
                        _mm512_store_ps(dst + col0, addOrderedAVX512(_mm512_load_ps(red_buf[r] + col0), v0));
                        _mm512_store_ps(dst + col1, addOrderedAVX512(_mm512_load_ps(red_buf[r] + col1), v1));
                    };
                    fold_row(0, fp0_0, fp0_1); fold_row(1, fp1_0, fp1_1); fold_row(2, fp2_0, fp2_1);
                    fold_row(3, fp3_0, fp3_1); fold_row(4, fp4_0, fp4_1); fold_row(5, fp5_0, fp5_1);
                }
            }
        }
    }

    __attribute__((noinline)) void gemm_6row_unsigned_int8_2z(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *rows,
        float (*out_buf)[64],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt,
        int kb_origin = 0) noexcept
    {
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            gemm_6row_unsigned_int8_2z_impl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, rows, out_buf, chunk, k_blocks, k_tiles, bpt, kb_origin);
        else
            gemm_6row_unsigned_int8_2z_impl<CPUProjectionNumericalPolicy::BackendNative>(
                packed, rows, out_buf, chunk, k_blocks, k_tiles, bpt, kb_origin);
    }

    /**
     * @brief Decode-once L1d panel Q6_K AVX-512 strip kernel (bit-exact with CPUNativeQuantisedQ6Kernels.h).
     *
     * Unpacks each <=8-block K slice (8 uint8 dot groups + scale_low + scale_high across 64 cols = 20 KiB)
     * ONCE into a worker-local L1d panel, then streams all rows of the strip through 4-row x 2-ZMM VNNI
     * tiles using exact q6k_detail::addScaledDotsAVX512<Ordered> arithmetic.
     */
    struct alignas(64) Q6KPanelBlockAVX512
    {
        alignas(64) uint8_t q[8][4][64];     ///< [group 0..7][z 0..3][64 unsigned Q6 bytes in 0..63]
        alignas(64) float scale_low[4][16];  ///< [z 0..3][16 FP32 scales for groups 0..3]
        alignas(64) float scale_high[4][16]; ///< [z 0..3][16 FP32 scales for groups 4..7]
    };

#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    void packQ6KPanelAVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int kb_begin,
        int kb_end,
        Q6KPanelBlockAVX512 *panel) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const auto geometry = q6k_detail::q6Geometry(packed.blocks_per_row);
        const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
        const __m512i nibble_mask = _mm512_set1_epi8(0x0F);
        constexpr int blocks_per_superblock = native_quantised_superblock::kBlocksPerSuperblock;
        int out_idx = 0;
        for (int first = kb_begin; first < kb_end;)
        {
            const int last = first + std::min(blocks_per_superblock - first % blocks_per_superblock, kb_end - first);
            const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
            const auto *unit = data + geometry.blockOffset(0, first);
            for (int kb = first; kb < last; ++kb, unit += geometry.block_stride, ++out_idx)
            {
                auto &dst = panel[out_idx];
                const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                for (int z = 0; z < 4; ++z)
                {
                    const auto sc = q6k_detail::sourceScalesAVX512(bases + z * 16, coefficients + z * 16);
                    _mm512_store_ps(dst.scale_low[z], sc.low);
                    _mm512_store_ps(dst.scale_high[z], sc.high);
                    for (int group = 0; group < 4; ++group)
                    {
                        const __m512i raw = _mm512_load_si512(unit + group * 256 + z * 64);
                        const __m512i low_nib = _mm512_and_si512(raw, nibble_mask);
                        const __m512i high_nib = _mm512_and_si512(_mm512_srli_epi16(raw, 4), nibble_mask);
                        const __m512i raw_low = q6k_detail::mergeHighBitplanesAVX512(
                            low_nib, unit + 1024 + group * 64 + z * 16);
                        const __m512i raw_high = q6k_detail::mergeHighBitplanesAVX512(
                            high_nib, unit + 1024 + (group + 4) * 64 + z * 16);
                        _mm512_store_si512(dst.q[group][z], raw_low);
                        _mm512_store_si512(dst.q[group + 4][z], raw_high);
                    }
                }
            }
            first = last;
        }
    }

    template <bool Ordered>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    void consumeQ6KPanelRowsAVX512(
        const Q6KPanelBlockAVX512 *panel,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        int kb_begin,
        float (*dst_buf)[64],
        bool accumulate_dst) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        int r = 0;
        for (; r + 4 <= strip_rows; r += 4)
        {
            const Q8_1Block *const a0 = row_ptrs[r] + kb_begin;
            const Q8_1Block *const a1 = row_ptrs[r + 1] + kb_begin;
            const Q8_1Block *const a2 = row_ptrs[r + 2] + kb_begin;
            const Q8_1Block *const a3 = row_ptrs[r + 3] + kb_begin;
            for (int zbase = 0; zbase < 4; zbase += 2)
            {
                const int c0 = zbase * 16, c1 = (zbase + 1) * 16;
                __m512 fp0_0 = accumulate_dst ? _mm512_load_ps(dst_buf[r] + c0) : _mm512_setzero_ps();
                __m512 fp0_1 = accumulate_dst ? _mm512_load_ps(dst_buf[r] + c1) : _mm512_setzero_ps();
                __m512 fp1_0 = accumulate_dst ? _mm512_load_ps(dst_buf[r + 1] + c0) : _mm512_setzero_ps();
                __m512 fp1_1 = accumulate_dst ? _mm512_load_ps(dst_buf[r + 1] + c1) : _mm512_setzero_ps();
                __m512 fp2_0 = accumulate_dst ? _mm512_load_ps(dst_buf[r + 2] + c0) : _mm512_setzero_ps();
                __m512 fp2_1 = accumulate_dst ? _mm512_load_ps(dst_buf[r + 2] + c1) : _mm512_setzero_ps();
                __m512 fp3_0 = accumulate_dst ? _mm512_load_ps(dst_buf[r + 3] + c0) : _mm512_setzero_ps();
                __m512 fp3_1 = accumulate_dst ? _mm512_load_ps(dst_buf[r + 3] + c1) : _mm512_setzero_ps();
                for (int bi = 0; bi < panel_len; ++bi)
                {
                    const auto &blk = panel[bi];
                    __m512i dl0_0 = _mm512_setzero_si512(), dl0_1 = _mm512_setzero_si512();
                    __m512i dl1_0 = _mm512_setzero_si512(), dl1_1 = _mm512_setzero_si512();
                    __m512i dl2_0 = _mm512_setzero_si512(), dl2_1 = _mm512_setzero_si512();
                    __m512i dl3_0 = _mm512_setzero_si512(), dl3_1 = _mm512_setzero_si512();
                    for (int g = 0; g < 4; ++g)
                    {
                        const __m512i x0 = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a0[bi], g * 4));
                        const __m512i x1 = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a1[bi], g * 4));
                        const __m512i x2 = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a2[bi], g * 4));
                        const __m512i x3 = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a3[bi], g * 4));
                        const __m512i w0 = _mm512_load_si512(blk.q[g][zbase]);
                        dl0_0 = _mm512_dpbusd_epi32(dl0_0, w0, x0); dl1_0 = _mm512_dpbusd_epi32(dl1_0, w0, x1);
                        dl2_0 = _mm512_dpbusd_epi32(dl2_0, w0, x2); dl3_0 = _mm512_dpbusd_epi32(dl3_0, w0, x3);
                        const __m512i w1 = _mm512_load_si512(blk.q[g][zbase + 1]);
                        dl0_1 = _mm512_dpbusd_epi32(dl0_1, w1, x0); dl1_1 = _mm512_dpbusd_epi32(dl1_1, w1, x1);
                        dl2_1 = _mm512_dpbusd_epi32(dl2_1, w1, x2); dl3_1 = _mm512_dpbusd_epi32(dl3_1, w1, x3);
                    }
                    __m512i dh0_0 = _mm512_setzero_si512(), dh0_1 = _mm512_setzero_si512();
                    __m512i dh1_0 = _mm512_setzero_si512(), dh1_1 = _mm512_setzero_si512();
                    __m512i dh2_0 = _mm512_setzero_si512(), dh2_1 = _mm512_setzero_si512();
                    __m512i dh3_0 = _mm512_setzero_si512(), dh3_1 = _mm512_setzero_si512();
                    for (int g = 0; g < 4; ++g)
                    {
                        const __m512i x0 = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a0[bi], g * 4 + 16));
                        const __m512i x1 = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a1[bi], g * 4 + 16));
                        const __m512i x2 = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a2[bi], g * 4 + 16));
                        const __m512i x3 = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a3[bi], g * 4 + 16));
                        const __m512i w0 = _mm512_load_si512(blk.q[g + 4][zbase]);
                        dh0_0 = _mm512_dpbusd_epi32(dh0_0, w0, x0); dh1_0 = _mm512_dpbusd_epi32(dh1_0, w0, x1);
                        dh2_0 = _mm512_dpbusd_epi32(dh2_0, w0, x2); dh3_0 = _mm512_dpbusd_epi32(dh3_0, w0, x3);
                        const __m512i w1 = _mm512_load_si512(blk.q[g + 4][zbase + 1]);
                        dh0_1 = _mm512_dpbusd_epi32(dh0_1, w1, x0); dh1_1 = _mm512_dpbusd_epi32(dh1_1, w1, x1);
                        dh2_1 = _mm512_dpbusd_epi32(dh2_1, w1, x2); dh3_1 = _mm512_dpbusd_epi32(dh3_1, w1, x3);
                    }
                    const __m512 sl0 = _mm512_load_ps(blk.scale_low[zbase]);
                    const __m512 sh0 = _mm512_load_ps(blk.scale_high[zbase]);
                    const __m512 sl1 = _mm512_load_ps(blk.scale_low[zbase + 1]);
                    const __m512 sh1 = _mm512_load_ps(blk.scale_high[zbase + 1]);
                    fp0_0 = q6k_detail::addScaledDotsAVX512<Ordered>(fp0_0, dl0_0, dh0_0, a0[bi], sl0, sh0);
                    fp0_1 = q6k_detail::addScaledDotsAVX512<Ordered>(fp0_1, dl0_1, dh0_1, a0[bi], sl1, sh1);
                    fp1_0 = q6k_detail::addScaledDotsAVX512<Ordered>(fp1_0, dl1_0, dh1_0, a1[bi], sl0, sh0);
                    fp1_1 = q6k_detail::addScaledDotsAVX512<Ordered>(fp1_1, dl1_1, dh1_1, a1[bi], sl1, sh1);
                    fp2_0 = q6k_detail::addScaledDotsAVX512<Ordered>(fp2_0, dl2_0, dh2_0, a2[bi], sl0, sh0);
                    fp2_1 = q6k_detail::addScaledDotsAVX512<Ordered>(fp2_1, dl2_1, dh2_1, a2[bi], sl1, sh1);
                    fp3_0 = q6k_detail::addScaledDotsAVX512<Ordered>(fp3_0, dl3_0, dh3_0, a3[bi], sl0, sh0);
                    fp3_1 = q6k_detail::addScaledDotsAVX512<Ordered>(fp3_1, dl3_1, dh3_1, a3[bi], sl1, sh1);
                }
                _mm512_store_ps(dst_buf[r] + c0, fp0_0);     _mm512_store_ps(dst_buf[r] + c1, fp0_1);
                _mm512_store_ps(dst_buf[r + 1] + c0, fp1_0); _mm512_store_ps(dst_buf[r + 1] + c1, fp1_1);
                _mm512_store_ps(dst_buf[r + 2] + c0, fp2_0); _mm512_store_ps(dst_buf[r + 2] + c1, fp2_1);
                _mm512_store_ps(dst_buf[r + 3] + c0, fp3_0); _mm512_store_ps(dst_buf[r + 3] + c1, fp3_1);
            }
        }
        for (; r < strip_rows; ++r)
        {
            const Q8_1Block *const a0 = row_ptrs[r] + kb_begin;
            __m512 fp0 = accumulate_dst ? _mm512_load_ps(dst_buf[r] + 0) : _mm512_setzero_ps();
            __m512 fp1 = accumulate_dst ? _mm512_load_ps(dst_buf[r] + 16) : _mm512_setzero_ps();
            __m512 fp2 = accumulate_dst ? _mm512_load_ps(dst_buf[r] + 32) : _mm512_setzero_ps();
            __m512 fp3 = accumulate_dst ? _mm512_load_ps(dst_buf[r] + 48) : _mm512_setzero_ps();
            for (int bi = 0; bi < panel_len; ++bi)
            {
                const auto &blk = panel[bi];
                __m512i dl0 = _mm512_setzero_si512(), dl1 = _mm512_setzero_si512();
                __m512i dl2 = _mm512_setzero_si512(), dl3 = _mm512_setzero_si512();
                __m512i dh0 = _mm512_setzero_si512(), dh1 = _mm512_setzero_si512();
                __m512i dh2 = _mm512_setzero_si512(), dh3 = _mm512_setzero_si512();
                for (int g = 0; g < 4; ++g)
                {
                    const __m512i xl = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a0[bi], g * 4));
                    dl0 = _mm512_dpbusd_epi32(dl0, _mm512_load_si512(blk.q[g][0]), xl);
                    dl1 = _mm512_dpbusd_epi32(dl1, _mm512_load_si512(blk.q[g][1]), xl);
                    dl2 = _mm512_dpbusd_epi32(dl2, _mm512_load_si512(blk.q[g][2]), xl);
                    dl3 = _mm512_dpbusd_epi32(dl3, _mm512_load_si512(blk.q[g][3]), xl);
                    const __m512i xh = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(a0[bi], g * 4 + 16));
                    dh0 = _mm512_dpbusd_epi32(dh0, _mm512_load_si512(blk.q[g + 4][0]), xh);
                    dh1 = _mm512_dpbusd_epi32(dh1, _mm512_load_si512(blk.q[g + 4][1]), xh);
                    dh2 = _mm512_dpbusd_epi32(dh2, _mm512_load_si512(blk.q[g + 4][2]), xh);
                    dh3 = _mm512_dpbusd_epi32(dh3, _mm512_load_si512(blk.q[g + 4][3]), xh);
                }
                fp0 = q6k_detail::addScaledDotsAVX512<Ordered>(fp0, dl0, dh0, a0[bi], _mm512_load_ps(blk.scale_low[0]), _mm512_load_ps(blk.scale_high[0]));
                fp1 = q6k_detail::addScaledDotsAVX512<Ordered>(fp1, dl1, dh1, a0[bi], _mm512_load_ps(blk.scale_low[1]), _mm512_load_ps(blk.scale_high[1]));
                fp2 = q6k_detail::addScaledDotsAVX512<Ordered>(fp2, dl2, dh2, a0[bi], _mm512_load_ps(blk.scale_low[2]), _mm512_load_ps(blk.scale_high[2]));
                fp3 = q6k_detail::addScaledDotsAVX512<Ordered>(fp3, dl3, dh3, a0[bi], _mm512_load_ps(blk.scale_low[3]), _mm512_load_ps(blk.scale_high[3]));
            }
            _mm512_store_ps(dst_buf[r] + 0, fp0);  _mm512_store_ps(dst_buf[r] + 16, fp1);
            _mm512_store_ps(dst_buf[r] + 32, fp2); _mm512_store_ps(dst_buf[r] + 48, fp3);
        }
    }

    __attribute__((noinline)) void runQ6KStripChunkPanelAVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kChunkCols],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt) noexcept
    {
        constexpr int kPanelDepth = 8;
        alignas(64) Q6KPanelBlockAVX512 panel[kPanelDepth];
        alignas(64) float part_buf[kStripMaxRows][kChunkCols];
        const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        auto consume = [&](int len, int kb_begin, float (*dst)[kChunkCols], bool acc) {
            if (ordered)
                consumeQ6KPanelRowsAVX512<true>(panel, len, row_ptrs, strip_rows, kb_begin, dst, acc);
            else
                consumeQ6KPanelRowsAVX512<false>(panel, len, row_ptrs, strip_rows, kb_begin, dst, acc);
        };
        for (int kt = 0; kt < k_tiles; ++kt)
        {
            const int kb_start = (k_tiles <= 1) ? 0 : kt * bpt;
            const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
            float (*dst)[kChunkCols] = (kt == 0) ? out_buf : part_buf;
            if (kb_start >= kb_end)
            {
                if (kt == 0)
                {
                    for (int r = 0; r < strip_rows; ++r)
                        std::memset(out_buf[r], 0, kChunkCols * sizeof(float));
                }
                else
                {
                    const __m512 z = _mm512_setzero_ps();
                    for (int r = 0; r < strip_rows; ++r)
                    {
                        for (int c = 0; c < 64; c += 16)
                            _mm512_store_ps(out_buf[r] + c, addOrderedAVX512(_mm512_load_ps(out_buf[r] + c), z));
                    }
                }
                continue;
            }
            for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
            {
                const int end = std::min(kb + kPanelDepth, kb_end);
                packQ6KPanelAVX512(packed, chunk, kb, end, panel);
                consume(end - kb, kb, dst, kb > kb_start);
            }
            if (kt > 0)
            {
                for (int r = 0; r < strip_rows; ++r)
                    foldOrderedAVX512Partition<false>(out_buf[r], part_buf[r], false, kChunkCols);
            }
        }
    }

    /** @brief Dedicated zero-spill single-row AVX-512 GEMV fast path for M=1 decode strips. */
    __attribute__((noinline)) void runSingleRowChunkOrderedAVX512(
        const PreparedMatrixInfo &m,
        const Q8_1Block *row,
        float *out_row,
        int chunk,
        int cols) noexcept
    {
        const auto &packed = *m.packed;
        const int k_blocks = m.k_blocks;
        const int k_tiles = m.k_tiles;
        const int bpt = m.k_blocks_per_tile;
        if (k_tiles <= 1)
        {
            if (m.is_nibble)
                gemv_native_quantised_avx512_chunk_native<false>(
                    packed, row, out_row, chunk, 0, k_blocks, m.lut512, false, kChunkCols);
            else
                gemv_native_quantised_avx512_chunk_non_nibble<false>(
                    packed, row, out_row, chunk, 0, k_blocks, false, kChunkCols);
            (void)cols;
            return;
        }
        // Single-call in-register ordered K-partition GEMV matching M=1 StandaloneMoE
        // (eliminates k_tiles-1 stack store/load folds and repeated dispatch overhead).
        if (m.is_nibble)
            dispatch_native_avx512_ordered_partitions(
                packed, row, out_row, chunk, k_blocks, k_tiles, bpt, m.lut512);
        else
            gemvNonNibbleAVX512OrderedPartitions(
                packed, row, out_row, chunk, k_blocks, k_tiles, bpt);
        (void)cols;
    }
#endif // __AVX512F__ && __AVX512VNNI__ && __AVX512BW__

    /**
     * @brief Compute one 64-column chunk for a strip of `strip_rows <= 32` rows
     *        in exact ascending K-partition FP32 reduction order.
     *
     * Keeps each `(chunk, k_tile)` weight slice L1d-resident across the entire
     * row strip and dispatches across all 18 NativeQuantised codebooks and
     * runtime `AVX512 / AVX2 / Scalar` ISAs.
     */
    inline void runStripChunkOrdered(
        const PreparedMatrixInfo &m,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kChunkCols],
        int chunk,
        int cols,
        ISALevel isa,
        [[maybe_unused]] ProjectionRowsPurpose purpose) noexcept
    {
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (nativeNEONISA(isa))
        {
            // Native four-row tiles plus one tail tile, each with the serial K tree.
            CPUNativeNEONMoEChunk::strip(m.neon_dot, m.neon_view.get(), row_ptrs, out_buf, strip_rows, chunk);
            return;
        }
#endif
        const auto &packed = *m.packed;
        const int k_blocks = m.k_blocks;
        const int k_tiles = m.k_tiles;
        const int bpt = m.k_blocks_per_tile;
        const bool bounded = (cols < kChunkCols);

#if defined(__AVX2__)
        // Decode-once L1d panel prefill for compact coded formats (Q4_K, Q5_K, IQ4_NL/XS, Q5_0, IQ3_S)
        // on AVX-512 and AVX2: unpacks each <=8-block K slice once and reuses it across all strip rows
        // with exact serial M=1 arithmetic (zero activation copy, zero heap alloc).
        if (purpose == ProjectionRowsPurpose::Prefill && strip_rows >= 4 &&
            (isa >= ISALevel::AVX2))
        {
            const auto panel_fmt = x86_panel::formatFor(packed.encoding, packed.codebook_id);
            if (panel_fmt != x86_panel::Format::None)
            {
                int lanes = 8;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (isa >= ISALevel::AVX512)
                    lanes = 16;
#endif
                const int strip_w = (lanes == 16) ? x86_panel::wide_strip : 8;
                const int parts = std::max(1, k_tiles);
                const size_t need = x86_panel::workerFloats(panel_fmt, strip_w, strip_rows, k_blocks, parts);
                // Max stack slot: 8 blocks * 10 planes * 64 + 64 rows * 64 = 9216 floats (36 KiB).
                constexpr size_t kMaxStackSlotFloats =
                    static_cast<size_t>(x86_panel::depth * 10 * 64 + kStripMaxRows * 64 + 16);
                if (need <= kMaxStackSlotFloats)
                {
                    alignas(64) float panel_slot[kMaxStackSlotFloats];
                    x86_panel::projectIndexedStripChunk(
                        packed.readView(), panel_fmt, row_ptrs, out_buf, strip_rows, parts, lanes, chunk, panel_slot);
                    return;
                }
            }
        }
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
        {
            if (purpose == ProjectionRowsPurpose::Prefill && strip_rows >= 4 &&
                packed.usesQ6KNativeDualScale())
            {
                runQ6KStripChunkPanelAVX512(packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt);
                return;
            }
            if (m.is_compact_ms)
            {
                int r = 0;
                if (k_tiles <= 1)
                {
                    for (; r + 4 <= strip_rows; r += 4)
                        multi_scale::dispatch<16>(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                            std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                            chunk, 0, k_blocks, false, cols);
                    if (r + 3 <= strip_rows)
                    {
                        multi_scale::dispatch<16>(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                            std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                            chunk, 0, k_blocks, false, cols);
                        r += 3;
                    }
                    if (r + 2 <= strip_rows)
                    {
                        multi_scale::dispatch<16>(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1]},
                            std::array{out_buf[r], out_buf[r + 1]},
                            chunk, 0, k_blocks, false, cols);
                        r += 2;
                    }
                    for (; r < strip_rows; ++r)
                        multi_scale::dispatch<16>(packed,
                            std::array{row_ptrs[r]}, std::array{out_buf[r]},
                            chunk, 0, k_blocks, false, cols);
                }
                else
                {
                    for (; r + 4 <= strip_rows; r += 4)
                        multi_scale::dispatchOrdered<16, 4>(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                            std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                            chunk, k_blocks, k_tiles, bpt, cols);
                    if (r + 3 <= strip_rows)
                    {
                        multi_scale::dispatchOrdered<16, 3>(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                            std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                            chunk, k_blocks, k_tiles, bpt, cols);
                        r += 3;
                    }
                    if (r + 2 <= strip_rows)
                    {
                        multi_scale::dispatchOrdered<16, 2>(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1]},
                            std::array{out_buf[r], out_buf[r + 1]},
                            chunk, k_blocks, k_tiles, bpt, cols);
                        r += 2;
                    }
                    for (; r < strip_rows; ++r)
                        multi_scale::dispatchOrdered<16, 1>(packed,
                            std::array{row_ptrs[r]}, std::array{out_buf[r]},
                            chunk, k_blocks, k_tiles, bpt, cols);
                }
                return;
            }

            if (strip_rows == 1)
            {
                runSingleRowChunkOrderedAVX512(m, row_ptrs[0], out_buf[0], chunk, cols);
                (void)bounded;
                return;
            }

            // Register-resident 4z wide-row fast path for symmetric SignedInt8SingleScale (Q8_0):
            // share each 32-bit activation broadcast across 4 ZMM weight columns and handle both
            // single-partition and ordered multi-partition geometries without stack folds.
            int row_offset = 0;
            if (purpose == ProjectionRowsPurpose::Prefill && !bounded && m.is_nibble && !packed.is_asymmetric &&
                packed.codebook_id == kNativeQuantisedMXFP4Codebook &&
                packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0)
            {
                // Keep verification/decode on their native schedules. The
                // wide tile owns only complete groups of eight live rows.
                const auto wide = packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert
                    ? &groupedMXFP4RowsAVX512<CPUProjectionNumericalPolicy::GPUAlignedExpert>
                    : &groupedMXFP4RowsAVX512<CPUProjectionNumericalPolicy::BackendNative>;
                for (; row_offset + kMXFP4GroupedAVX512Rows <= strip_rows; row_offset += kMXFP4GroupedAVX512Rows)
                    wide(packed, row_ptrs + row_offset, out_buf + row_offset, chunk, k_blocks, k_tiles, bpt, m.lut512);
                if (row_offset == strip_rows) return;
            }
            if (m.is_nibble &&
                (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded ||
                 packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale))
            {
                // 12-row / 8-row / 6-row register-resident AVX-512 tiles amortize Q4_K / IQ4_XS
                // weight loads and superblock scale reconstruction while keeping exact K-tree order.
                auto runNibbleWide = [&]<std::size_t R>() {
                    for (; row_offset + static_cast<int>(R) <= strip_rows; row_offset += static_cast<int>(R))
                    {
                        std::array<const Q8_1Block *, R> in{};
                        std::array<float *, R> out{};
                        for (std::size_t i = 0; i < R; ++i)
                        {
                            in[i] = row_ptrs[row_offset + static_cast<int>(i)];
                            out[i] = out_buf[row_offset + static_cast<int>(i)];
                        }
                        if (k_tiles <= 1)
                            projectCodedNibbleAVX512<R, multi_scale::Reduction::Contiguous>(
                                packed, in, out, chunk, 0, k_blocks, m.lut512, false);
                        else
                            projectCodedNibbleAVX512<R, multi_scale::Reduction::OrderedPartitions>(
                                packed, in, out, chunk, 0, k_blocks, m.lut512, false, k_tiles, bpt);
                    }
                };
                // Single-pass 4z (4-row / 3-row / 2-row / 1-row) AVX-512 tiles stream each 64-col
                // Q4_K / IQ4_XS chunk linearly once per K partition with zero ZMM spills.
                runNibbleWide.template operator()<4>();
                runNibbleWide.template operator()<3>();
                runNibbleWide.template operator()<2>();
                runNibbleWide.template operator()<1>();
                if (row_offset == strip_rows)
                {
                    (void)bounded;
                    return;
                }
            }
            if (m.is_signed_int8)
            {
                for (; row_offset + 6 <= strip_rows; row_offset += 6)
                    gemm_6row_unsigned_int8_2z(
                        packed, row_ptrs + row_offset, out_buf + row_offset, chunk, k_blocks, k_tiles, bpt);
                if (strip_rows - row_offset == 5)
                {
                    // Reuse one 6-row 2z weight pass with a dummy 6th row instead of 3+2 (2 passes!).
                    const Q8_1Block *pad6[6] = {
                        row_ptrs[row_offset + 0], row_ptrs[row_offset + 1], row_ptrs[row_offset + 2],
                        row_ptrs[row_offset + 3], row_ptrs[row_offset + 4], row_ptrs[row_offset + 4]};
                    alignas(64) float tmp6[6][64];
                    gemm_6row_unsigned_int8_2z(packed, pad6, tmp6, chunk, k_blocks, k_tiles, bpt);
                    for (int rr = 0; rr < 5; ++rr)
                        std::memcpy(out_buf[row_offset + rr], tmp6[rr], sizeof(tmp6[rr]));
                    row_offset += 5;
                }
                else if (strip_rows - row_offset == 3)
                {
                    gemm_3row_unsigned_int8_4z(
                        packed, row_ptrs + row_offset, out_buf + row_offset, chunk, k_blocks, k_tiles, bpt);
                    row_offset += 3;
                }
                if (row_offset == strip_rows)
                {
                    (void)bounded;
                    return;
                }
            }

            // Remaining rows (< 8 or < 6 for fast paths, or full strip for Q8_0/Q6_K/ExpandedInt8):
            // K-tile outer keeps each weight slice L1d-hot across the row tail and folds in exact order.
            alignas(64) float p0[kChunkCols], p1[kChunkCols], p2[kChunkCols], p3[kChunkCols];
            alignas(64) float p4[kChunkCols], p5[kChunkCols], p6[kChunkCols], p7[kChunkCols];
            alignas(64) float p8[kChunkCols], p9[kChunkCols], p10[kChunkCols], p11[kChunkCols];
            for (int kt = 0; kt < k_tiles; ++kt)
            {
                const int kb_start = kt * bpt;
                const int kb_end = std::min(kb_start + bpt, k_blocks);
                const bool first = (kt == 0);
                int r = row_offset;
                if (m.is_nibble)
                {
                    for (; r + 4 <= strip_rows; r += 4)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        float *d1 = first ? out_buf[r + 1] : p1;
                        float *d2 = first ? out_buf[r + 2] : p2;
                        float *d3 = first ? out_buf[r + 3] : p3;
                        gemm_4row_native_1z_chunk<false>(
                            packed, row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3],
                            d0, d1, d2, d3, chunk, kb_start, kb_end, m.lut512, false, kChunkCols);
                        if (!first)
                        {
                            foldOrderedAVX512Partition<false>(out_buf[r], p0, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 2], p2, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 3], p3, false, kChunkCols);
                        }
                    }
                    if (r + 3 <= strip_rows)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        float *d1 = first ? out_buf[r + 1] : p1;
                        float *d2 = first ? out_buf[r + 2] : p2;
                        gemm_3row_native_2z_chunk<false>(
                            packed, row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2],
                            d0, d1, d2, chunk, kb_start, kb_end, m.lut512, false, kChunkCols);
                        if (!first)
                        {
                            foldOrderedAVX512Partition<false>(out_buf[r], p0, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 2], p2, false, kChunkCols);
                        }
                        r += 3;
                    }
                    if (r + 2 <= strip_rows)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        float *d1 = first ? out_buf[r + 1] : p1;
                        gemm_2row_native_chunk<false>(
                            packed, row_ptrs[r], row_ptrs[r + 1],
                            d0, d1, chunk, kb_start, kb_end, m.lut512, false, kChunkCols);
                        if (!first)
                        {
                            foldOrderedAVX512Partition<false>(out_buf[r], p0, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                        }
                        r += 2;
                    }
                    for (; r < strip_rows; ++r)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        gemv_native_quantised_avx512_chunk_native<false>(
                            packed, row_ptrs[r], d0, chunk, kb_start, kb_end, m.lut512, false, kChunkCols);
                        if (!first)
                            foldOrderedAVX512Partition<false>(out_buf[r], p0, false, kChunkCols);
                    }
                }
                else
                {
                    if (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale)
                    {
                        float *tmp12[12] = {p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11};
                        auto runQ5Wide = [&]<std::size_t R>() {
                            for (; r + static_cast<int>(R) <= strip_rows; r += static_cast<int>(R))
                            {
                                std::array<const Q8_1Block *, R> in{};
                                std::array<float *, R> dst{};
                                for (std::size_t i = 0; i < R; ++i)
                                {
                                    in[i] = row_ptrs[r + static_cast<int>(i)];
                                    dst[i] = first ? out_buf[r + static_cast<int>(i)] : tmp12[i];
                                }
                                q5::dispatch<16>(packed, in, dst, chunk, kb_start, kb_end, false);
                                if (!first)
                                {
                                    for (std::size_t i = 0; i < R; ++i)
                                        foldOrderedAVX512Partition<false>(out_buf[r + static_cast<int>(i)], tmp12[i], false, kChunkCols);
                                }
                            }
                        };
                        runQ5Wide.template operator()<4>();
                        runQ5Wide.template operator()<3>();
                    }
                    else if (packed.usesQ6KNativeDualScale())
                    {
                        float *tmp4[4] = {p0, p1, p2, p3};
                        auto runQ6Multi = [&]<std::size_t R>() {
                            for (; r + static_cast<int>(R) <= strip_rows; r += static_cast<int>(R))
                            {
                                std::array<const Q8_1Block *, R> in{};
                                std::array<float *, R> dst{};
                                for (std::size_t i = 0; i < R; ++i)
                                {
                                    in[i] = row_ptrs[r + static_cast<int>(i)];
                                    dst[i] = first ? out_buf[r + static_cast<int>(i)] : tmp4[i];
                                }
                                gemmQ6KNativeMultiStripAVX512Chunk<R>(packed, in, dst, chunk, kb_start, kb_end, false);
                                if (!first)
                                {
                                    for (std::size_t i = 0; i < R; ++i)
                                        foldOrderedAVX512Partition<false>(out_buf[r + static_cast<int>(i)], tmp4[i], false, kChunkCols);
                                }
                            }
                        };
                        runQ6Multi.template operator()<3>();
                        runQ6Multi.template operator()<2>();
                    }
                    for (; r + 4 <= strip_rows; r += 4)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        float *d1 = first ? out_buf[r + 1] : p1;
                        float *d2 = first ? out_buf[r + 2] : p2;
                        float *d3 = first ? out_buf[r + 3] : p3;
                        gemm_4row_non_nibble_2z_chunk<false, false>(
                            packed, row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3],
                            d0, d1, d2, d3, chunk, kb_start, kb_end, false, kChunkCols);
                        if (!first)
                        {
                            foldOrderedAVX512Partition<false>(out_buf[r], p0, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 2], p2, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 3], p3, false, kChunkCols);
                        }
                    }
                    if (r + 2 <= strip_rows)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        float *d1 = first ? out_buf[r + 1] : p1;
                        gemm_2row_non_nibble_chunk<false, false>(
                            packed, row_ptrs[r], row_ptrs[r + 1],
                            d0, d1, chunk, kb_start, kb_end, false, kChunkCols);
                        if (!first)
                        {
                            foldOrderedAVX512Partition<false>(out_buf[r], p0, false, kChunkCols);
                            foldOrderedAVX512Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                        }
                        r += 2;
                    }
                    for (; r < strip_rows; ++r)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        gemv_native_quantised_avx512_chunk_non_nibble<false>(
                            packed, row_ptrs[r], d0, chunk, kb_start, kb_end, false, kChunkCols);
                        if (!first)
                            foldOrderedAVX512Partition<false>(out_buf[r], p0, false, kChunkCols);
                    }
                }
            }
            (void)bounded;
            return;
        }
#endif

#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            if (m.is_compact_ms)
            {
                int r = 0;
                if (k_tiles <= 1)
                {
                    for (; r + 2 <= strip_rows; r += 2)
                        multi_scale::dispatch<8>(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1]},
                            std::array{out_buf[r], out_buf[r + 1]},
                            chunk, 0, k_blocks, false, cols);
                    for (; r < strip_rows; ++r)
                        multi_scale::dispatch<8>(packed,
                            std::array{row_ptrs[r]}, std::array{out_buf[r]},
                            chunk, 0, k_blocks, false, cols);
                }
                else
                {
                    for (; r + 2 <= strip_rows; r += 2)
                        multi_scale::dispatchOrdered<8, 2>(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1]},
                            std::array{out_buf[r], out_buf[r + 1]},
                            chunk, k_blocks, k_tiles, bpt, cols);
                    for (; r < strip_rows; ++r)
                        multi_scale::dispatchOrdered<8, 1>(packed,
                            std::array{row_ptrs[r]}, std::array{out_buf[r]},
                            chunk, k_blocks, k_tiles, bpt, cols);
                }
                return;
            }

            alignas(32) float p0[kChunkCols], p1[kChunkCols];
            for (int kt = 0; kt < k_tiles; ++kt)
            {
                const int kb_start = kt * bpt;
                const int kb_end = std::min(kb_start + bpt, k_blocks);
                const bool first = (kt == 0);
                int r = 0;
                if (m.is_nibble)
                {
                    for (; r + 2 <= strip_rows; r += 2)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        float *d1 = first ? out_buf[r + 1] : p1;
                        gemm_2row_native_chunk_avx2<false>(
                            packed, row_ptrs[r], row_ptrs[r + 1],
                            d0, d1, chunk, kb_start, kb_end, m.lut256, false, kChunkCols);
                        if (!first)
                        {
                            foldOrderedAVX2Partition<false>(out_buf[r], p0, false, kChunkCols);
                            foldOrderedAVX2Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                        }
                    }
                    for (; r < strip_rows; ++r)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        gemv_avx2_chunk_native<false>(
                            packed, row_ptrs[r], d0, chunk, kb_start, kb_end, m.lut256, false, kChunkCols);
                        if (!first)
                            foldOrderedAVX2Partition<false>(out_buf[r], p0, false, kChunkCols);
                    }
                }
                else
                {
                    for (; r + 2 <= strip_rows; r += 2)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        float *d1 = first ? out_buf[r + 1] : p1;
                        gemm_2row_non_nibble_chunk_avx2<false, false>(
                            packed, row_ptrs[r], row_ptrs[r + 1],
                            d0, d1, chunk, kb_start, kb_end, false, kChunkCols);
                        if (!first)
                        {
                            foldOrderedAVX2Partition<false>(out_buf[r], p0, false, kChunkCols);
                            foldOrderedAVX2Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                        }
                    }
                    for (; r < strip_rows; ++r)
                    {
                        float *d0 = first ? out_buf[r] : p0;
                        gemv_avx2_chunk_non_nibble<false>(
                            packed, row_ptrs[r], d0, chunk, kb_start, kb_end, false, kChunkCols);
                        if (!first)
                            foldOrderedAVX2Partition<false>(out_buf[r], p0, false, kChunkCols);
                    }
                }
            }
            (void)bounded;
            return;
        }
#endif

        // Scalar ISA: exact device_fp32_contract K-partitioned reference.
        (void)isa;
        (void)bounded;
        alignas(64) float partial[kChunkCols];
        for (int kt = 0; kt < k_tiles; ++kt)
        {
            const int kb_start = kt * bpt;
            const int kb_end = std::min(kb_start + bpt, k_blocks);
            const bool first = (kt == 0);
            for (int r = 0; r < strip_rows; ++r)
            {
                float *dst = first ? out_buf[r] : partial;
                gemv_native_quantised_scalar_chunk(packed, row_ptrs[r], dst, chunk, kb_start, kb_end, cols);
                if (!first)
                {
                    for (int c = 0; c < cols; ++c)
                        out_buf[r][c] = device_fp32_contract::add(out_buf[r][c], partial[c]);
                }
            }
        }
    }

    inline void quantizeSwiGLUChunkToQ8(
        const float *gate_vals,
        const float *up_vals,
        Q8_1Block *dst_q8,
        int cols,
        CPUProjectionNumericalPolicy policy,
        ISALevel isa,
        float swiglu_limit) noexcept
    {
        alignas(64) float swiglu_vals[kChunkCols];
        alignas(64) float clamped_gate[kChunkCols];
        alignas(64) float clamped_up[kChunkCols];
        if (swiglu_limit > 0.0f)
        {
            // Exact min/max on chunk-local copies, identical to the serial
            // swiglu_quantize_activations_to_q8_1 program; the fused strip's
            // gate/up rows stay unmodified for any later reader.
            for (int c = 0; c < cols; ++c)
            {
                clamped_gate[c] = gate_vals[c];
                clamped_up[c] = up_vals[c];
                device_swiglu_contract::clampOperands(clamped_gate[c], clamped_up[c], swiglu_limit);
            }
            gate_vals = clamped_gate;
            up_vals = clamped_up;
        }
        if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            primitives::compute_swiglu_gpu_aligned_expert_serial(gate_vals, up_vals, swiglu_vals, cols);
        else
            primitives::compute_swiglu_serial(gate_vals, up_vals, swiglu_vals, cols);

#if defined(__AVX512F__)
        if (cols == 64 && isa >= ISALevel::AVX512)
        {
            gpu_aligned_expert_q8::quantizeTwoBlocks(swiglu_vals, dst_q8[0], dst_q8[1]);
            return;
        }
#endif
        (void)isa;
        const int blocks = (cols + static_cast<int>(Q8_1Block::BLOCK_SIZE) - 1) /
                           static_cast<int>(Q8_1Block::BLOCK_SIZE);
        for (int b = 0; b < blocks; ++b)
        {
            const int off = b * static_cast<int>(Q8_1Block::BLOCK_SIZE);
            const int valid = std::min(static_cast<int>(Q8_1Block::BLOCK_SIZE), cols - off);
            gpu_aligned_expert_q8::quantizeBlock(swiglu_vals + off, dst_q8[b], valid);
        }
    }
} // namespace

bool CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn(
    std::span<const BatchedPrequantizedProjectionDesc> gate_up_descriptors,
    const Q8_1Block *unique_router_q8,
    int unique_router_rows,
    int router_q8_blocks_per_row,
    std::span<const int> router_row_indices,
    int hidden_width,
    Q8_1Block *activation_q8,
    int route_rows,
    int intermediate,
    int activation_blocks_per_row,
    std::span<const BatchedPrequantizedProjectionDesc> down_descriptors,
    std::optional<GroupedDownRouteOrder> down_route_order,
    float swiglu_limit)
{
    const size_t num_experts = down_descriptors.size();
    if (num_experts == 0u || gate_up_descriptors.size() != 2u * num_experts ||
        !unique_router_q8 || unique_router_rows <= 0 || router_q8_blocks_per_row <= 0 ||
        !activation_q8 || route_rows <= 0 || hidden_width <= 0 || intermediate <= 0 ||
        activation_blocks_per_row <= 0 ||
        router_row_indices.size() != static_cast<size_t>(route_rows))
    {
        LOG_ERROR("[CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn] invalid descriptor or buffer contract");
        return false;
    }

    int summed_rows = 0;
    for (size_t e = 0; e < num_experts; ++e)
    {
        const auto &g = gate_up_descriptors[2u * e];
        const auto &u = gate_up_descriptors[2u * e + 1u];
        const auto &d = down_descriptors[e];
        if (!g.kernel || !g.kernel->valid_ || g.bias ||
            !u.kernel || !u.kernel->valid_ || u.bias ||
            !d.kernel || !d.kernel->valid_ || d.bias ||
            g.rows <= 0 || g.rows != u.rows || g.rows != d.rows ||
            g.n != intermediate || u.n != intermediate || d.n != hidden_width ||
            g.kernel->packed_.K != hidden_width || g.kernel->packed_.N != intermediate ||
            u.kernel->packed_.K != hidden_width || u.kernel->packed_.N != intermediate ||
            d.kernel->packed_.K != intermediate || d.kernel->packed_.N != hidden_width ||
            !d.output || d.ldc < d.n ||
            !d.output_rows.matches(d.output, d.ldc, d.n, d.rows))
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn] expert " << e
                      << " violates the eager pre-quantized fused contract");
            return false;
        }
        summed_rows += d.rows;
    }
    if (summed_rows != route_rows)
    {
        LOG_ERROR("[CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn] summed expert rows ("
                  << summed_rows << ") != route_rows (" << route_rows << ")");
        return false;
    }
    for (int idx : router_row_indices)
    {
        if (idx < 0 || idx >= unique_router_rows)
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn] router_row_index out of bounds");
            return false;
        }
    }

    if (down_route_order)
        requireGroupedDownRoutePartition(down_descriptors, route_rows, *down_route_order);
    else
        requireDisjointIndexedBatchedOutputs(down_descriptors);

    const ISALevel isa = activeISALevel();
    const int workers = std::max(1, nativeQuantisedInvocationWorkerCount());
    const auto &cache = CPUExecutionGeometry::local().cache;
    const int gate_n_chunks = (intermediate + kChunkCols - 1) / kChunkCols;
    const int down_n_chunks = (hidden_width + kChunkCols - 1) / kChunkCols;
    const CPUProjectionNumericalPolicy swiglu_policy = gate_up_descriptors[0].kernel->numerical_policy_;

    // Retained thread-local task buffers avoid any hot-path heap allocation after warmup.
    thread_local std::vector<PreparedMatrixInfo> gate_info;
    thread_local std::vector<PreparedMatrixInfo> up_info;
    thread_local std::vector<PreparedMatrixInfo> down_info;
    thread_local std::vector<int> expert_begins;
    thread_local std::vector<Phase1StripTask> phase1_tasks;
    thread_local std::vector<Phase2StripTask> phase2_tasks;
    thread_local std::vector<SinglePassExpertTask> single_pass_tasks;

    gate_info.resize(num_experts);
    up_info.resize(num_experts);
    down_info.resize(num_experts);
    expert_begins.resize(num_experts);

    // When active expert strips comfortably exceed worker count (e.g. 512 experts
    // in prefill, 36-48 CPU-tier experts with multi-strip prefill rows, or ~60+
    // experts in M=8 verifier on 28 cores), fuse Gate + Up -> SwiGLU -> Q8_1 ->
    // Down into a single barrier-free per-expert pass. Each core keeps `in_rows`
    // L1d-hot across Gate/Up chunks and keeps `activation_q8` L1d-hot directly
    // into sequential Down chunks, eliminating 24x dynamic task contention and
    // the inter-phase barrier.
    size_t total_strip_tasks = 0;
    for (size_t e = 0; e < num_experts; ++e)
    {
        const int rows = down_descriptors[e].rows;
        total_strip_tasks += static_cast<size_t>((rows + kStripMaxRows - 1) / kStripMaxRows);
    }
    // Require >= 5 waves of whole-expert tasks before switching to coarse
    // single-pass whole-expert scheduling; at ~60-90 CPU-tier experts on 28
    // cores (2-3 waves), whole-expert scheduling leaves up to 25% of cores idle
    // in the final wave plus Zipf tail stragglers, whereas chunked Phase1+Phase2
    // yields 385+ / 1,540+ LPT-balanced tasks with zero extra DRAM weight reads.
    const bool use_single_pass_expert_fused =
        (total_strip_tasks >= static_cast<size_t>(std::max(2, workers * 5)));

    std::array<TileConfigCacheEntry, 16> tile_cache{};
    size_t tile_cache_count = 0;
    const int whole_expert_rows = use_single_pass_expert_fused
        ? wholeExpertStripRows(down_descriptors, workers, isa) : 0;

    if (use_single_pass_expert_fused)
    {
        single_pass_tasks.clear();
        int row_cursor = 0;
        for (size_t e = 0; e < num_experts; ++e)
        {
            expert_begins[e] = row_cursor;
            gate_info[e] = prepareMatrixInfoCached(
                gate_up_descriptors[2u * e].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            up_info[e] = prepareMatrixInfoCached(
                gate_up_descriptors[2u * e + 1u].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            down_info[e] = prepareMatrixInfoCached(
                down_descriptors[e].kernel->packed_, hidden_width, intermediate, workers, cache, tile_cache, tile_cache_count);

            const int rows = down_descriptors[e].rows;
            for (int strip_begin = 0; strip_begin < rows;)
            {
                const int strip_rows = std::min(whole_expert_rows, rows - strip_begin);
                single_pass_tasks.push_back({static_cast<int>(e), strip_begin, strip_rows});
                strip_begin += strip_rows;
            }
            row_cursor += rows;
        }

        std::stable_sort(single_pass_tasks.begin(), single_pass_tasks.end(),
            [](const SinglePassExpertTask &a, const SinglePassExpertTask &b) { return a.strip_rows > b.strip_rows; });

        const PreparedMatrixInfo *const gate_info_ptr = gate_info.data();
        const PreparedMatrixInfo *const up_info_ptr = up_info.data();
        const PreparedMatrixInfo *const down_info_ptr = down_info.data();
        const int *const expert_begins_ptr = expert_begins.data();
        const BatchedPrequantizedProjectionDesc *const down_desc_ptr = down_descriptors.data();
        const int *const row_idx_ptr = router_row_indices.data();
        const size_t n_tasks = single_pass_tasks.size();
        const SinglePassExpertTask *const tasks_ptr = single_pass_tasks.data();

        auto run_single_pass = [=]()
        {
#pragma omp for schedule(dynamic, 1)
            for (size_t t = 0; t < n_tasks; ++t)
            {
                const auto &task = tasks_ptr[t];
                const int e = task.expert_idx;
                const int sr = task.strip_rows;
                const int base_route = expert_begins_ptr[static_cast<size_t>(e)] + task.strip_begin;

                const Q8_1Block *in_rows[kStripMaxRows];
                for (int r = 0; r < sr; ++r)
                {
                    const int unique_row = row_idx_ptr[base_route + r];
                    in_rows[r] = unique_router_q8 +
                                 static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                }

                alignas(64) float gate_buf[kStripMaxRows][kChunkCols];
                alignas(64) float up_buf[kStripMaxRows][kChunkCols];
                const auto &g_info = gate_info_ptr[static_cast<size_t>(e)];
                const auto &u_info = up_info_ptr[static_cast<size_t>(e)];
                for (int chunk = 0; chunk < gate_n_chunks; ++chunk)
                {
                    const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
                    const auto purpose = down_desc_ptr[static_cast<size_t>(e)].purpose;
                    runStripChunkOrdered(g_info, in_rows, sr, gate_buf, chunk, cols, isa, purpose);
                    runStripChunkOrdered(u_info, in_rows, sr, up_buf, chunk, cols, isa, purpose);

                    const int q8_chunk_offset = chunk * 2;
                    for (int r = 0; r < sr; ++r)
                    {
                        Q8_1Block *dst_q8 = activation_q8 +
                            static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row) +
                            q8_chunk_offset;
                        quantizeSwiGLUChunkToQ8(gate_buf[r], up_buf[r], dst_q8, cols, swiglu_policy, isa, swiglu_limit);
                    }
                }

                // Down consumes the exact freshly published L1d-hot Q8_1 rows immediately.
                const auto &d_desc = down_desc_ptr[static_cast<size_t>(e)];
                const auto &d_info = down_info_ptr[static_cast<size_t>(e)];
                const Q8_1Block *const swiglu_base =
                    d_desc.input_q8 + static_cast<size_t>(task.strip_begin) * static_cast<size_t>(activation_blocks_per_row);
                const Q8_1Block *swiglu_rows[kStripMaxRows];
                for (int r = 0; r < sr; ++r)
                    swiglu_rows[r] = swiglu_base + static_cast<size_t>(r) * static_cast<size_t>(activation_blocks_per_row);

                alignas(64) float out_buf[kStripMaxRows][kChunkCols];
                for (int chunk = 0; chunk < down_n_chunks; ++chunk)
                {
                    const int cols = std::min(kChunkCols, hidden_width - chunk * kChunkCols);
                    runStripChunkOrdered(d_info, swiglu_rows, sr, out_buf, chunk, cols, isa, d_desc.purpose);
                    const int col_offset = chunk * kChunkCols;
                    for (int r = 0; r < sr; ++r)
                    {
                        float *dst = d_desc.output_rows.rowAddress(
                                         d_desc.output,
                                         d_desc.ldc,
                                         static_cast<size_t>(task.strip_begin + r)) +
                                     col_offset;
                        std::memcpy(dst, out_buf[r], static_cast<size_t>(cols) * sizeof(float));
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(run_single_pass);
    }
    else if (route_rows == static_cast<int>(num_experts) &&
             num_experts <= StandaloneMoEOneRowPlan::kMaxRoutes &&
             (hidden_width % 64) == 0 && (intermediate % 64) == 0 &&
             activation_blocks_per_row == intermediate / static_cast<int>(Q8_1Block::BLOCK_SIZE) &&
             supportsStandaloneMoEOneRowInTeam(hidden_width, intermediate, num_experts))
    {
        // M=1 EP-apportioned decode (1 row per active local expert, e.g. 2xCPU TP=2/EP=2):
        // reuse the split-K wave-balanced single-team standalone MoE engine so 1..8 local
        // experts saturate all physical cores evenly across all 18 codebooks and all ISAs.
        thread_local std::vector<float> decode_gate_scratch;
        thread_local std::vector<float> decode_up_scratch;
        thread_local std::vector<float> standalone_splitk_scratch;
        const size_t total_inter = num_experts * static_cast<size_t>(intermediate);
        if (decode_gate_scratch.size() < total_inter)
            decode_gate_scratch.resize(total_inter);
        if (decode_up_scratch.size() < total_inter)
            decode_up_scratch.resize(total_inter);
        if (standalone_splitk_scratch.size() < kStandaloneMoESplitKScratchFloats)
            standalone_splitk_scratch.resize(kStandaloneMoESplitKScratchFloats);

        std::array<BatchedPrequantizedProjectionDesc, 2 * StandaloneMoEOneRowPlan::kMaxRoutes> gu_descs{};
        std::array<BatchedPrequantizedProjectionDesc, StandaloneMoEOneRowPlan::kMaxRoutes> d_descs{};
        for (size_t e = 0; e < num_experts; ++e)
        {
            const int unique_row = router_row_indices[e];
            const Q8_1Block *in_row =
                unique_router_q8 + static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
            gu_descs[2u * e] = BatchedPrequantizedProjectionDesc{
                .kernel = gate_up_descriptors[2u * e].kernel,
                .input_q8 = in_row,
                .output = decode_gate_scratch.data() + e * static_cast<size_t>(intermediate),
                .rows = 1, .n = intermediate, .ldc = intermediate};
            gu_descs[2u * e + 1u] = BatchedPrequantizedProjectionDesc{
                .kernel = gate_up_descriptors[2u * e + 1u].kernel,
                .input_q8 = in_row,
                .output = decode_up_scratch.data() + e * static_cast<size_t>(intermediate),
                .rows = 1, .n = intermediate, .ldc = intermediate};
            const auto &src_d = down_descriptors[e];
            d_descs[e] = BatchedPrequantizedProjectionDesc{
                .kernel = src_d.kernel,
                .input_q8 = activation_q8 + e * static_cast<size_t>(activation_blocks_per_row),
                .output = src_d.output_rows.rowAddress(src_d.output, src_d.ldc, 0),
                .rows = 1, .n = hidden_width, .ldc = hidden_width};
        }

        StandaloneMoEOneRowPlan plan{};
        if (!prepareStandaloneMoEOneRowPlan(
                plan,
                std::span(gu_descs).first(2u * num_experts),
                std::span(d_descs).first(num_experts),
                hidden_width, intermediate, workers, isa,
                standalone_splitk_scratch.size(), swiglu_limit))
        {
            LOG_ERROR("[CPUNativeQuantisedGemmKernel::execute_moe_grouped_fused_ffn] M=1 standalone MoE plan failed");
            return false;
        }
        float *const splitk_ptr = standalone_splitk_scratch.data();
        const size_t splitk_cap = standalone_splitk_scratch.size();
        const std::span<Q8_1Block> act_span(
            activation_q8, num_experts * static_cast<size_t>(activation_blocks_per_row));
        bool ok = true;
        auto run_m1_standalone = [&]() {
            if (!executePreparedStandaloneMoEOneRowInTeam(plan, act_span, splitk_ptr, splitk_cap))
                ok = false;
        };
        OMP_WORKSHARE_REGION(run_m1_standalone);
        if (!ok)
            return false;
    }
    else if (route_rows <= 64 && num_experts <= 56 && intermediate <= 4096 &&
             std::all_of(down_descriptors.begin(), down_descriptors.end(),
                         [](const auto &d) { return d.rows <= 32; }))
    {
        // Balanced low-M decode/verifier path (e.g. M=2..16 MTP verifier with
        // <= 56 active experts and <= 16 rows/expert on 28 physical cores):
        // Splitting Gate and Up into independent 64-col tasks doubles Phase-1
        // parallelism (e.g. 8 experts x 5 chunks x 2 = 80 tasks instead of 40,
        // cutting worst-core load from 4 -> 3 GEMVs) and uses static worksharing
        // with zero dynamic-scheduler atomic contention across Phase 1, SwiGLU
        // quantization, and Phase 2 Down.
        thread_local std::vector<float> decode_gate_scratch;
        thread_local std::vector<float> decode_up_scratch;
        const size_t total_inter = static_cast<size_t>(route_rows) * static_cast<size_t>(intermediate);
        if (decode_gate_scratch.size() < total_inter)
            decode_gate_scratch.resize(total_inter);
        if (decode_up_scratch.size() < total_inter)
            decode_up_scratch.resize(total_inter);

        int row_cursor = 0;
        for (size_t e = 0; e < num_experts; ++e)
        {
            expert_begins[e] = row_cursor;
            gate_info[e] = prepareMatrixInfoCached(
                gate_up_descriptors[2u * e].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            up_info[e] = prepareMatrixInfoCached(
                gate_up_descriptors[2u * e + 1u].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            down_info[e] = prepareMatrixInfoCached(
                down_descriptors[e].kernel->packed_, hidden_width, intermediate, workers, cache, tile_cache, tile_cache_count);
            row_cursor += down_descriptors[e].rows;
        }

        const PreparedMatrixInfo *const gate_info_ptr = gate_info.data();
        const PreparedMatrixInfo *const up_info_ptr = up_info.data();
        const PreparedMatrixInfo *const down_info_ptr = down_info.data();
        const int *const expert_begins_ptr = expert_begins.data();
        const BatchedPrequantizedProjectionDesc *const down_desc_ptr = down_descriptors.data();
        const int *const row_idx_ptr = router_row_indices.data();
        float *const gate_scratch_ptr = decode_gate_scratch.data();
        float *const up_scratch_ptr = decode_up_scratch.data();
        const size_t n_gu_tasks = 2u * num_experts * static_cast<size_t>(gate_n_chunks);
        const size_t n_swiglu_tasks = num_experts * static_cast<size_t>(gate_n_chunks);
        const size_t n_down_tasks = num_experts * static_cast<size_t>(down_n_chunks);

        bool all_gu_fine_subchunk16 = false;
        bool all_down_fine_subchunk16 = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
        {
            if (n_gu_tasks < static_cast<size_t>(std::max(1, workers) * 3))
            {
                all_gu_fine_subchunk16 = true;
                for (size_t e = 0; e < num_experts; ++e)
                {
                    if (!supportsFineSubchunk16AVX512(gate_info[e]) || !supportsFineSubchunk16AVX512(up_info[e]))
                    {
                        all_gu_fine_subchunk16 = false;
                        break;
                    }
                }
            }
            if (n_down_tasks < static_cast<size_t>(std::max(1, workers) * 3))
            {
                all_down_fine_subchunk16 = true;
                for (size_t e = 0; e < num_experts; ++e)
                {
                    if (!supportsFineSubchunk16AVX512(down_info[e]))
                    {
                        all_down_fine_subchunk16 = false;
                        break;
                    }
                }
            }
        }
#endif
        const bool use_fine_q8_gu_subchunks = all_gu_fine_subchunk16;
        const bool use_fine_q8_down_subchunks = all_down_fine_subchunk16;
        const size_t n_gu_sub_tasks = n_gu_tasks * 4u;
        const size_t n_down_sub_tasks = n_down_tasks * 4u;
        int max_expert_rows = 0;
        for (int e = 0; e < num_experts; ++e)
            max_expert_rows = std::max(max_expert_rows, down_desc_ptr[static_cast<size_t>(e)].rows);
        // For low-M decode (all M=1 Cold/Hot up to 10 active experts, or small grouped decode
        // with <= 4 rows/expert and intermediate=320 -> 10 Q8_1 blocks), computing the thread's
        // own expert SwiGLU->Q8_1 into an L1d-hot stack buffer costs ~0.4 us and eliminates the
        // entire Phase-1b 28-core OpenMP barrier + cross-core cache-line invalidation (0-ULP!).
        const bool fuse_local_swiglu_in_phase2 =
            (route_rows <= 10 && num_experts <= 10 && max_expert_rows <= 4 && activation_blocks_per_row <= 64);

        // Sort experts descending by (rows * prepared_bytes) so heavy multi-row / Q8_0
        // shared experts are spread evenly across all workers via `schedule(static, 1)`
        // instead of stranding one thread with an entire 6-row Q8_0 shared expert!
        std::array<int, 64> expert_order{};
        for (size_t e = 0; e < num_experts; ++e)
            expert_order[e] = static_cast<int>(e);
        if (!fuse_local_swiglu_in_phase2 && num_experts > 1)
        {
            std::stable_sort(expert_order.begin(), expert_order.begin() + static_cast<std::ptrdiff_t>(num_experts),
                [&](int a, int b) {
                    const uint64_t wa = static_cast<uint64_t>(down_desc_ptr[a].rows) *
                        static_cast<uint64_t>(down_info_ptr[a].packed ? down_info_ptr[a].packed->preparedBytes() : 1u);
                    const uint64_t wb = static_cast<uint64_t>(down_desc_ptr[b].rows) *
                        static_cast<uint64_t>(down_info_ptr[b].packed ? down_info_ptr[b].packed->preparedBytes() : 1u);
                    return wa > wb;
                });
        }
        const int *const expert_order_ptr = expert_order.data();

        auto run_decode_balanced = [=]()
        {
            // Phase 1a: Independent Gate & Up GEMVs across all workers (16-col ZMM sub-chunks when
            // 64-col tasks would under-saturate the physical core team on Q8_0 decode).
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (use_fine_q8_gu_subchunks)
            {
#pragma omp for schedule(static)
                for (size_t t = 0; t < n_gu_sub_tasks; ++t)
                {
                    const int z_sub = static_cast<int>(t & 3u);
                    const size_t base_t = t >> 2u;
                    const bool is_up = (base_t & 1u) != 0u;
                    const size_t ec = base_t >> 1u;
                    const int e = expert_order_ptr[ec / static_cast<size_t>(gate_n_chunks)];
                    const int chunk = static_cast<int>(ec % static_cast<size_t>(gate_n_chunks));
                    const int col_offset = chunk * kChunkCols + z_sub * 16;
                    if (col_offset >= intermediate)
                        continue;
                    const int cols = std::min(16, intermediate - col_offset);
                    const int base_route = expert_begins_ptr[static_cast<size_t>(e)];
                    const int sr = down_desc_ptr[static_cast<size_t>(e)].rows;
                    const Q8_1Block *in_rows[32];
                    for (int r = 0; r < sr; ++r)
                    {
                        const int unique_row = row_idx_ptr[base_route + r];
                        in_rows[r] = unique_router_q8 +
                                     static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                    }
                    alignas(64) float tmp_buf[32][16];
                    const auto &info = is_up ? up_info_ptr[static_cast<size_t>(e)] : gate_info_ptr[static_cast<size_t>(e)];
                    runFineSubchunk16AVX512(info, in_rows, sr, tmp_buf, chunk, z_sub);
                    float *dst_base = is_up ? up_scratch_ptr : gate_scratch_ptr;
                    for (int r = 0; r < sr; ++r)
                    {
                        std::memcpy(
                            dst_base + static_cast<size_t>(base_route + r) * static_cast<size_t>(intermediate) + col_offset,
                            tmp_buf[r],
                            static_cast<size_t>(cols) * sizeof(float));
                    }
                }
            }
            else
#endif
            {
            auto run_gu_task = [&](size_t t) noexcept {
                const bool is_up = (t & 1u) != 0u;
                const size_t ec = t >> 1u;
                const int e = expert_order_ptr[ec / static_cast<size_t>(gate_n_chunks)];
                const int chunk = static_cast<int>(ec % static_cast<size_t>(gate_n_chunks));
                const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
                const int base_route = expert_begins_ptr[static_cast<size_t>(e)];
                const int sr = down_desc_ptr[static_cast<size_t>(e)].rows;
                const Q8_1Block *in_rows[32];
                for (int r = 0; r < sr; ++r)
                {
                    const int unique_row = row_idx_ptr[base_route + r];
                    in_rows[r] = unique_router_q8 +
                                 static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                }
                alignas(64) float tmp_buf[32][kChunkCols];
                const auto &info = is_up ? up_info_ptr[static_cast<size_t>(e)] : gate_info_ptr[static_cast<size_t>(e)];
                runStripChunkOrdered(info, in_rows, sr, tmp_buf, chunk, cols, isa, down_desc_ptr[static_cast<size_t>(e)].purpose);
                float *dst_base = is_up ? up_scratch_ptr : gate_scratch_ptr;
                const int col_offset = chunk * kChunkCols;
                for (int r = 0; r < sr; ++r)
                {
                    std::memcpy(
                        dst_base + static_cast<size_t>(base_route + r) * static_cast<size_t>(intermediate) + col_offset,
                        tmp_buf[r],
                        static_cast<size_t>(cols) * sizeof(float));
                }
            };
            if (!fuse_local_swiglu_in_phase2)
            {
#pragma omp for schedule(static, 1)
                for (size_t t = 0; t < n_gu_tasks; ++t)
                    run_gu_task(t);
            }
            else
            {
#pragma omp for schedule(static)
                for (size_t t = 0; t < n_gu_tasks; ++t)
                    run_gu_task(t);
            }
            }
            // Implicit barrier publishes all Gate/Up scratch chunks.

            // Phase 1b: Parallel SwiGLU -> Q8_1 quantization (skipped when fused
            // barrier-free into L1d-hot per-thread scratch in Phase 2!).
            if (!fuse_local_swiglu_in_phase2)
            {
#pragma omp for schedule(static)
            for (size_t t = 0; t < n_swiglu_tasks; ++t)
            {
                const int e = static_cast<int>(t / static_cast<size_t>(gate_n_chunks));
                const int chunk = static_cast<int>(t % static_cast<size_t>(gate_n_chunks));
                const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
                const int base_route = expert_begins_ptr[static_cast<size_t>(e)];
                const int sr = down_desc_ptr[static_cast<size_t>(e)].rows;
                const int col_offset = chunk * kChunkCols;
                const int q8_chunk_offset = chunk * 2;
                for (int r = 0; r < sr; ++r)
                {
                    const size_t row_off = static_cast<size_t>(base_route + r) * static_cast<size_t>(intermediate) + col_offset;
                    Q8_1Block *dst_q8 = activation_q8 +
                        static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row) +
                        q8_chunk_offset;
                    quantizeSwiGLUChunkToQ8(
                        gate_scratch_ptr + row_off, up_scratch_ptr + row_off, dst_q8, cols, swiglu_policy, isa, swiglu_limit);
                }
            }
            }
            // Implicit barrier above (if Phase 1b ran) or Phase 1a barrier publishes Gate/Up scratch.

            alignas(64) Q8_1Block local_swiglu_q8[4][64];
            int cached_local_expert = -1;
            auto ensureLocalSwiGLU = [&](int e, int sr, const Q8_1Block **swiglu_rows_out, bool publish_activation) {
                const int base_route = expert_begins_ptr[static_cast<size_t>(e)];
                if (cached_local_expert != e)
                {
                    for (int chunk = 0; chunk < gate_n_chunks; ++chunk)
                    {
                        const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
                        const int col_offset = chunk * kChunkCols;
                        const int q8_chunk_offset = chunk * 2;
                        for (int r = 0; r < sr; ++r)
                        {
                            const size_t row_off =
                                static_cast<size_t>(base_route + r) * static_cast<size_t>(intermediate) + col_offset;
                            quantizeSwiGLUChunkToQ8(
                                gate_scratch_ptr + row_off,
                                up_scratch_ptr + row_off,
                                local_swiglu_q8[r] + q8_chunk_offset,
                                cols,
                                swiglu_policy,
                                isa,
                                swiglu_limit);
                        }
                    }
                    cached_local_expert = e;
                }
                if (publish_activation)
                {
                    for (int r = 0; r < sr; ++r)
                    {
                        Q8_1Block *dst_q8 = activation_q8 +
                            static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row);
                        std::memcpy(
                            dst_q8,
                            local_swiglu_q8[r],
                            static_cast<size_t>(activation_blocks_per_row) * sizeof(Q8_1Block));
                    }
                }
                for (int r = 0; r < sr; ++r)
                    swiglu_rows_out[r] = local_swiglu_q8[r];
            };

            // Phase 2: Static zero-atomic Down directly into destination route rows.
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (use_fine_q8_down_subchunks)
            {
#pragma omp for schedule(static) nowait
                for (size_t t = 0; t < n_down_sub_tasks; ++t)
                {
                    const int z_sub = static_cast<int>(t & 3u);
                    const size_t base_t = t >> 2u;
                    const int e = static_cast<int>(base_t / static_cast<size_t>(down_n_chunks));
                    const int chunk = static_cast<int>(base_t % static_cast<size_t>(down_n_chunks));
                    const int col_offset = chunk * kChunkCols + z_sub * 16;
                    if (col_offset >= hidden_width)
                        continue;
                    const int cols = std::min(16, hidden_width - col_offset);
                    const auto &d_desc = down_desc_ptr[static_cast<size_t>(e)];
                    const auto &d_info = down_info_ptr[static_cast<size_t>(e)];
                    const int sr = d_desc.rows;
                    const Q8_1Block *swiglu_rows[32];
                    if (fuse_local_swiglu_in_phase2)
                    {
                        ensureLocalSwiGLU(e, sr, swiglu_rows, chunk == 0 && z_sub == 0);
                    }
                    else
                    {
                        for (int r = 0; r < sr; ++r)
                            swiglu_rows[r] = d_desc.input_q8 + static_cast<size_t>(r) * static_cast<size_t>(activation_blocks_per_row);
                    }
                    alignas(64) float out_buf[32][16];
                    runFineSubchunk16AVX512(d_info, swiglu_rows, sr, out_buf, chunk, z_sub);
                    for (int r = 0; r < sr; ++r)
                    {
                        float *dst = d_desc.output_rows.rowAddress(d_desc.output, d_desc.ldc, static_cast<size_t>(r)) +
                                     col_offset;
                        std::memcpy(dst, out_buf[r], static_cast<size_t>(cols) * sizeof(float));
                    }
                }
            }
            else
#endif
            {
            auto run_down_task = [&](size_t t) noexcept {
                const int e = expert_order_ptr[t / static_cast<size_t>(down_n_chunks)];
                const int chunk = static_cast<int>(t % static_cast<size_t>(down_n_chunks));
                const int cols = std::min(kChunkCols, hidden_width - chunk * kChunkCols);
                const auto &d_desc = down_desc_ptr[static_cast<size_t>(e)];
                const auto &d_info = down_info_ptr[static_cast<size_t>(e)];
                const int sr = d_desc.rows;
                const Q8_1Block *swiglu_rows[32];
                if (fuse_local_swiglu_in_phase2)
                {
                    ensureLocalSwiGLU(e, sr, swiglu_rows, chunk == 0);
                }
                else
                {
                    for (int r = 0; r < sr; ++r)
                        swiglu_rows[r] = d_desc.input_q8 + static_cast<size_t>(r) * static_cast<size_t>(activation_blocks_per_row);
                }
                alignas(64) float out_buf[32][kChunkCols];
                runStripChunkOrdered(d_info, swiglu_rows, sr, out_buf, chunk, cols, isa, d_desc.purpose);
                const int col_offset = chunk * kChunkCols;
                for (int r = 0; r < sr; ++r)
                {
                    float *dst = d_desc.output_rows.rowAddress(d_desc.output, d_desc.ldc, static_cast<size_t>(r)) +
                                 col_offset;
                    std::memcpy(dst, out_buf[r], static_cast<size_t>(cols) * sizeof(float));
                }
            };
            if (!fuse_local_swiglu_in_phase2)
            {
#pragma omp for schedule(static, 1) nowait
                for (size_t t = 0; t < n_down_tasks; ++t)
                    run_down_task(t);
            }
            else
            {
#pragma omp for schedule(static) nowait
                for (size_t t = 0; t < n_down_tasks; ++t)
                    run_down_task(t);
            }
            }
        };
        OMP_WORKSHARE_REGION(run_decode_balanced);
    }
    else
    {
        phase1_tasks.clear();
        phase2_tasks.clear();

        int row_cursor = 0;
        for (size_t e = 0; e < num_experts; ++e)
        {
            expert_begins[e] = row_cursor;
            gate_info[e] = prepareMatrixInfoCached(
                gate_up_descriptors[2u * e].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            up_info[e] = prepareMatrixInfoCached(
                gate_up_descriptors[2u * e + 1u].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            down_info[e] = prepareMatrixInfoCached(
                down_descriptors[e].kernel->packed_, hidden_width, intermediate, workers, cache, tile_cache, tile_cache_count);

            const int rows = down_descriptors[e].rows;
            for (int strip_begin = 0; strip_begin < rows; strip_begin += kStripMaxRows)
            {
                const int strip_rows = std::min(kStripMaxRows, rows - strip_begin);
                for (int c = 0; c < gate_n_chunks; ++c)
                    phase1_tasks.push_back({static_cast<int>(e), c, strip_begin, strip_rows});
                for (int c = 0; c < down_n_chunks; c += 5)
                    phase2_tasks.push_back({static_cast<int>(e), c, std::min(5, down_n_chunks - c), strip_begin, strip_rows});
            }
            row_cursor += rows;
        }

        // LPT ordering: schedule heavy strips first so dynamic worksharing finishes evenly.
        std::stable_sort(phase1_tasks.begin(), phase1_tasks.end(),
            [](const Phase1StripTask &a, const Phase1StripTask &b) { return a.strip_rows > b.strip_rows; });
        std::stable_sort(phase2_tasks.begin(), phase2_tasks.end(),
            [](const Phase2StripTask &a, const Phase2StripTask &b) { return a.strip_rows > b.strip_rows; });

        // Capture plain pointers to master thread's retained scratch vectors:
        // thread_local identifiers inside an OpenMP region resolve to each worker's
        // own empty vector rather than the master's prepared task arrays.
        const PreparedMatrixInfo *const gate_info_ptr = gate_info.data();
        const PreparedMatrixInfo *const up_info_ptr = up_info.data();
        const PreparedMatrixInfo *const down_info_ptr = down_info.data();
        const int *const expert_begins_ptr = expert_begins.data();
        const BatchedPrequantizedProjectionDesc *const down_desc_ptr = down_descriptors.data();
        const int *const row_idx_ptr = router_row_indices.data();
        const size_t n_phase1 = phase1_tasks.size();
        const size_t n_phase2 = phase2_tasks.size();
        const Phase1StripTask *const phase1_ptr = phase1_tasks.data();
        const Phase2StripTask *const phase2_ptr = phase2_tasks.data();

        auto run_fused_team = [=]()
        {
            // Phase 1: Fused Gate + Up -> SwiGLU -> Q8_1 (zero gate/up DRAM round-trip).
#pragma omp for schedule(dynamic, 1)
            for (size_t t = 0; t < n_phase1; ++t)
            {
                const auto &task = phase1_ptr[t];
                const int e = task.expert_idx;
                const int chunk = task.chunk;
                const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
                const int base_route = expert_begins_ptr[static_cast<size_t>(e)] + task.strip_begin;
                const int sr = task.strip_rows;

                const Q8_1Block *in_rows[kStripMaxRows];
                for (int r = 0; r < sr; ++r)
                {
                    const int unique_row = row_idx_ptr[base_route + r];
                    in_rows[r] = unique_router_q8 +
                                 static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                }

                alignas(64) float gate_buf[kStripMaxRows][kChunkCols];
                alignas(64) float up_buf[kStripMaxRows][kChunkCols];
                const auto purpose = down_desc_ptr[static_cast<size_t>(e)].purpose;
                runStripChunkOrdered(gate_info_ptr[static_cast<size_t>(e)], in_rows, sr, gate_buf, chunk, cols, isa, purpose);
                runStripChunkOrdered(up_info_ptr[static_cast<size_t>(e)], in_rows, sr, up_buf, chunk, cols, isa, purpose);

                const int q8_chunk_offset = chunk * 2;
                for (int r = 0; r < sr; ++r)
                {
                    Q8_1Block *dst_q8 = activation_q8 +
                        static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row) +
                        q8_chunk_offset;
                    quantizeSwiGLUChunkToQ8(gate_buf[r], up_buf[r], dst_q8, cols, swiglu_policy, isa, swiglu_limit);
                }
            }
            // Implicit OpenMP barrier at the end of Phase 1 publishes all activation_q8 rows.

            // Phase 2: Weight-stationary Down directly into destination route rows.
#pragma omp for schedule(dynamic, 1) nowait
            for (size_t t = 0; t < n_phase2; ++t)
            {
                const auto &task = phase2_ptr[t];
                const int e = task.expert_idx;
                const int sr = task.strip_rows;
                const auto &d_desc = down_desc_ptr[static_cast<size_t>(e)];
                const auto &d_info = down_info_ptr[static_cast<size_t>(e)];
                const Q8_1Block *const swiglu_base =
                    d_desc.input_q8 + static_cast<size_t>(task.strip_begin) * static_cast<size_t>(activation_blocks_per_row);

                const Q8_1Block *swiglu_rows[kStripMaxRows];
                for (int r = 0; r < sr; ++r)
                    swiglu_rows[r] = swiglu_base + static_cast<size_t>(r) * static_cast<size_t>(activation_blocks_per_row);

                alignas(64) float out_buf[kStripMaxRows][kChunkCols];
                for (int c_off = 0; c_off < task.chunk_count; ++c_off)
                {
                    const int chunk = task.chunk_begin + c_off;
                    const int cols = std::min(kChunkCols, hidden_width - chunk * kChunkCols);
                    runStripChunkOrdered(d_info, swiglu_rows, sr, out_buf, chunk, cols, isa, d_desc.purpose);
                    const int col_offset = chunk * kChunkCols;
                    for (int r = 0; r < sr; ++r)
                    {
                        float *dst = d_desc.output_rows.rowAddress(
                                         d_desc.output,
                                         d_desc.ldc,
                                         static_cast<size_t>(task.strip_begin + r)) +
                                     col_offset;
                        std::memcpy(dst, out_buf[r], static_cast<size_t>(cols) * sizeof(float));
                    }
                }
            }
        };
        OMP_WORKSHARE_REGION(run_fused_team);
    }

    if ((!omp_in_parallel() || omp_get_thread_num() == 0) &&
        PerfStatsCollector::isDomainEnabled("kernel"))
    {
        PerfStatsCollector::addCounter(
            "kernel",
            "cpu_native_quantised_grouped_moe_fused_ffn_calls",
            1.0,
            "gemm",
            "cpu",
            {{"active_experts", std::to_string(num_experts)},
             {"route_rows", std::to_string(route_rows)},
             {"unique_rows", std::to_string(unique_router_rows)},
             {"hidden_width", std::to_string(hidden_width)},
             {"intermediate", std::to_string(intermediate)},
             {"isa", isaLevelName(isa)},
             {"whole_expert_strip_rows", std::to_string(whole_expert_rows)},
             {"team_lifetime", "single_omp_fused_moe_ffn"}});
        PerfStatsCollector::addCounter(
            "kernel",
            "cpu_native_quantised_router_q8_grouped_decode_equivalent_projection_calls",
            1.0,
            "gemm",
            "cpu",
            {{"m", std::to_string(route_rows)},
             {"k", std::to_string(hidden_width)},
             {"projections", std::to_string(gate_up_descriptors.size())},
             {"path", "grouped_fused_ffn"}});
        for (size_t e = 0; e < num_experts; ++e)
        {
            const int rows = down_descriptors[e].rows;
            const std::string m_str = std::to_string(rows);
            const std::string route = (rows > 1) ? "grouped_fused_ffn" : "decode_fused_ffn";
            PerfStatsCollector::addCounter(
                "kernel",
                "cpu_native_quantised_fused_verifier_rows_projection_launch",
                PerfStatsCollector::CounterObservationBatch{.observations = 3u, .value = 3.0},
                "gemm",
                "cpu",
                {{"m", m_str},
                 {"route", route},
                 {"isa", isaLevelName(isa)}});
        }
    }
    return true;
}

struct CPUNativeQuantisedGemmKernel::GroupedVerifierMoEScratch::PreparedMetadata
{
    std::vector<PreparedMatrixInfo> gate_info;
    std::vector<PreparedMatrixInfo> up_info;
    std::vector<PreparedMatrixInfo> down_info;
    std::vector<const Q8_1Block *> expert_input_q8;
    std::vector<CPUProjectionNumericalPolicy> expert_swiglu_policy;
};

CPUNativeQuantisedGemmKernel::GroupedVerifierMoEScratch::GroupedVerifierMoEScratch() = default;
CPUNativeQuantisedGemmKernel::GroupedVerifierMoEScratch::~GroupedVerifierMoEScratch() = default;
CPUNativeQuantisedGemmKernel::GroupedVerifierMoEScratch::GroupedVerifierMoEScratch(
    GroupedVerifierMoEScratch &&) noexcept = default;
CPUNativeQuantisedGemmKernel::GroupedVerifierMoEScratch &
CPUNativeQuantisedGemmKernel::GroupedVerifierMoEScratch::operator=(
    GroupedVerifierMoEScratch &&) noexcept = default;

void CPUNativeQuantisedGemmKernel::GroupedVerifierMoEScratch::reserve(
    size_t max_experts,
    size_t max_route_rows,
    size_t intermediate)
{
    if (!metadata)
        metadata = std::make_unique<PreparedMetadata>();
    if (metadata->gate_info.size() < max_experts)
        metadata->gate_info.resize(max_experts);
    if (metadata->up_info.size() < max_experts)
        metadata->up_info.resize(max_experts);
    if (metadata->down_info.size() < max_experts)
        metadata->down_info.resize(max_experts);
    if (metadata->expert_input_q8.size() < max_experts)
        metadata->expert_input_q8.resize(max_experts);
    if (metadata->expert_swiglu_policy.size() < max_experts)
        metadata->expert_swiglu_policy.resize(max_experts);
    if (expert_begins.size() < max_experts)
        expert_begins.resize(max_experts);
    if (expert_order.size() < max_experts)
        expert_order.resize(max_experts);
    const size_t total_inter = max_route_rows * intermediate;
    if (gate_scratch.size() < total_inter)
        gate_scratch.resize(total_inter);
    if (up_scratch.size() < total_inter)
        up_scratch.resize(total_inter);
}

bool CPUNativeQuantisedGemmKernel::prepare_moe_grouped_verifier_plan(
    GroupedVerifierMoEScratch &scratch,
    std::span<const BatchedPrequantizedProjectionDesc> gate_up_descriptors,
    std::span<const BatchedPrequantizedProjectionDesc> down_descriptors,
    int hidden_width,
    int route_rows,
    int intermediate,
    int workers,
    ISALevel isa)
{
    scratch.prepared_valid = false;
    const size_t num_experts = down_descriptors.size();
    if (num_experts == 0u || gate_up_descriptors.size() != 2u * num_experts ||
        hidden_width <= 0 || route_rows <= 0 || intermediate <= 0 ||
        !scratch.metadata ||
        scratch.metadata->gate_info.size() < num_experts ||
        scratch.expert_begins.size() < num_experts ||
        scratch.expert_order.size() < num_experts)
    {
        return false;
    }

    const int eff_workers = std::max(1, workers);
    const auto &cache = CPUExecutionGeometry::local().cache;
    std::array<TileConfigCacheEntry, 16> tile_cache{};
    size_t tile_cache_count = 0;

    int row_cursor = 0;
    for (size_t e = 0; e < num_experts; ++e)
    {
        const auto &g = gate_up_descriptors[2u * e];
        const auto &u = gate_up_descriptors[2u * e + 1u];
        const auto &d = down_descriptors[e];
        if (!g.kernel || !g.kernel->valid_ || g.bias ||
            !u.kernel || !u.kernel->valid_ || u.bias ||
            !d.kernel || !d.kernel->valid_ || d.bias ||
            g.rows <= 0 || g.rows > kStripMaxRows || g.rows != u.rows || g.rows != d.rows ||
            g.n != intermediate || u.n != intermediate || d.n != hidden_width ||
            g.kernel->packed_.K != hidden_width || g.kernel->packed_.N != intermediate ||
            u.kernel->packed_.K != hidden_width || u.kernel->packed_.N != intermediate ||
            d.kernel->packed_.K != intermediate || d.kernel->packed_.N != hidden_width ||
            !d.output || d.ldc < d.n)
        {
            return false;
        }
        scratch.expert_begins[e] = row_cursor;
        scratch.expert_order[e] = static_cast<int>(e);
        scratch.metadata->gate_info[e] = prepareMatrixInfoCached(
            g.kernel->packed_, intermediate, hidden_width, eff_workers, cache, tile_cache, tile_cache_count);
        scratch.metadata->up_info[e] = prepareMatrixInfoCached(
            u.kernel->packed_, intermediate, hidden_width, eff_workers, cache, tile_cache, tile_cache_count);
        scratch.metadata->down_info[e] = prepareMatrixInfoCached(
            d.kernel->packed_, hidden_width, intermediate, eff_workers, cache, tile_cache, tile_cache_count);
        scratch.metadata->expert_input_q8[e] = g.input_q8;
        scratch.metadata->expert_swiglu_policy[e] = d.kernel->numerical_policy_;
        row_cursor += d.rows;
    }
    if (row_cursor != route_rows)
        return false;

    // LPT ordering: schedule heavier-row experts first for tight dynamic workshare balance.
    std::stable_sort(
        scratch.expert_order.begin(),
        scratch.expert_order.begin() + static_cast<std::ptrdiff_t>(num_experts),
        [&](int a, int b) {
            return down_descriptors[static_cast<size_t>(a)].rows >
                   down_descriptors[static_cast<size_t>(b)].rows;
        });

    const int gate_n_chunks = (intermediate + kChunkCols - 1) / kChunkCols;
    const int down_n_chunks = (hidden_width + kChunkCols - 1) / kChunkCols;
    const size_t fused_p1_tasks = num_experts * static_cast<size_t>(gate_n_chunks);
    const bool use_fused_phase1 =
        (fused_p1_tasks >= static_cast<size_t>(eff_workers * 4)) ||
        (scratch.gate_scratch.size() < static_cast<size_t>(route_rows) * static_cast<size_t>(intermediate)) ||
        (scratch.up_scratch.size() < static_cast<size_t>(route_rows) * static_cast<size_t>(intermediate));

    scratch.prepared_experts = num_experts;
    scratch.prepared_route_rows = route_rows;
    scratch.prepared_hidden_width = hidden_width;
    scratch.prepared_intermediate = intermediate;
    scratch.prepared_gate_n_chunks = gate_n_chunks;
    scratch.prepared_down_n_chunks = down_n_chunks;
    scratch.prepared_workers = eff_workers;
    scratch.prepared_isa = isa;
    scratch.prepared_swiglu_policy = gate_up_descriptors[0].kernel->numerical_policy_;
    scratch.prepared_use_fused_phase1 = use_fused_phase1;
    scratch.prepared_valid = true;
    return true;
}

bool CPUNativeQuantisedGemmKernel::execute_moe_grouped_verifier_in_team(
    const GroupedVerifierMoEScratch &scratch,
    const Q8_1Block *unique_router_q8,
    int router_q8_blocks_per_row,
    std::span<const int> router_row_indices,
    Q8_1Block *activation_q8,
    int activation_blocks_per_row,
    std::span<const BatchedPrequantizedProjectionDesc> down_descriptors,
    float swiglu_limit)
{
    if (!scratch.prepared_valid || !scratch.metadata || !unique_router_q8 || !activation_q8 ||
        down_descriptors.size() != scratch.prepared_experts ||
        router_row_indices.size() != static_cast<size_t>(scratch.prepared_route_rows))
    {
        return false;
    }

    const size_t num_experts = scratch.prepared_experts;
    const int hidden_width = scratch.prepared_hidden_width;
    const int intermediate = scratch.prepared_intermediate;
    const int gate_n_chunks = scratch.prepared_gate_n_chunks;
    const int down_n_chunks = scratch.prepared_down_n_chunks;
    const ISALevel isa = scratch.prepared_isa;
    const CPUProjectionNumericalPolicy swiglu_policy = scratch.prepared_swiglu_policy;
    const PreparedMatrixInfo *const gate_info_ptr = scratch.metadata->gate_info.data();
    const PreparedMatrixInfo *const up_info_ptr = scratch.metadata->up_info.data();
    const PreparedMatrixInfo *const down_info_ptr = scratch.metadata->down_info.data();
    const Q8_1Block *const *const expert_input_ptr = scratch.metadata->expert_input_q8.data();
    const CPUProjectionNumericalPolicy *const expert_swiglu_pol_ptr = scratch.metadata->expert_swiglu_policy.data();
    const int *const expert_begins_ptr = scratch.expert_begins.data();
    const int *const expert_order_ptr = scratch.expert_order.data();
    const BatchedPrequantizedProjectionDesc *const down_desc_ptr = down_descriptors.data();
    const int *const row_idx_ptr = router_row_indices.data();

    // Stage compact unique router Q8 activations into thread-private stack L1d in staggered
    // order (up to M=8 at K=2048 -> 512 blocks = 18.4 KiB) to prevent 28-core L3 HitM snoop
    // stalls immediately after quantization.
    alignas(64) Q8_1Block local_router_q8[512];
    const Q8_1Block *router_q8_ptr = unique_router_q8;
    int max_unique_row = -1;
    for (int idx : router_row_indices)
        if (idx > max_unique_row)
            max_unique_row = idx;
    const int total_router_blocks =
        (max_unique_row >= 0 && router_q8_blocks_per_row > 0)
            ? (max_unique_row + 1) * router_q8_blocks_per_row
            : 0;
    if (total_router_blocks > 0 && total_router_blocks <= 512)
    {
        const int tid = omp_get_thread_num();
        const int nt = std::max(1, omp_get_num_threads());
        const int start = (tid * total_router_blocks) / nt;
        const int tail = total_router_blocks - start;
        if (tail > 0)
            std::memcpy(local_router_q8 + start, unique_router_q8 + start,
                        static_cast<size_t>(tail) * sizeof(Q8_1Block));
        if (start > 0)
            std::memcpy(local_router_q8, unique_router_q8,
                        static_cast<size_t>(start) * sizeof(Q8_1Block));
        router_q8_ptr = local_router_q8;
    }

    if (scratch.prepared_use_fused_phase1)
    {
        // Phase 1: Fused Gate + Up -> SwiGLU -> Q8_1 directly in L1d (1 barrier total!).
        // Zero-atomic cyclic static(1) across LPT-sorted experts distributes heavy sr=3/2/1
        // experts evenly across all workers without shared-counter lock contention.
        const size_t n_tasks = num_experts * static_cast<size_t>(gate_n_chunks);
#pragma omp for schedule(static, 1)
        for (size_t t = 0; t < n_tasks; ++t)
        {
            const int ord_e = static_cast<int>(t / static_cast<size_t>(gate_n_chunks));
            const int chunk = static_cast<int>(t % static_cast<size_t>(gate_n_chunks));
            const int e = expert_order_ptr[ord_e];
            const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
            const int base_route = expert_begins_ptr[e];
            const int sr = down_desc_ptr[e].rows;
            const auto purpose = down_desc_ptr[e].purpose;
            const Q8_1Block *const in_q8_base = expert_input_ptr[e] ? expert_input_ptr[e] : router_q8_ptr;
            const auto e_swiglu_pol = expert_swiglu_pol_ptr[e];

            const Q8_1Block *in_rows[kStripMaxRows];
            for (int r = 0; r < sr; ++r)
            {
                const int unique_row = row_idx_ptr[base_route + r];
                in_rows[r] = in_q8_base +
                             static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
            }

            alignas(64) float gate_buf[kStripMaxRows][kChunkCols];
            alignas(64) float up_buf[kStripMaxRows][kChunkCols];
            runStripChunkOrdered(gate_info_ptr[e], in_rows, sr, gate_buf, chunk, cols, isa, purpose);
            runStripChunkOrdered(up_info_ptr[e], in_rows, sr, up_buf, chunk, cols, isa, purpose);

            const int q8_chunk_offset = chunk * 2;
            for (int r = 0; r < sr; ++r)
            {
                Q8_1Block *dst_q8 = activation_q8 +
                    static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row) +
                    q8_chunk_offset;
                quantizeSwiGLUChunkToQ8(gate_buf[r], up_buf[r], dst_q8, cols, e_swiglu_pol, isa, swiglu_limit);
            }
        }
    }
    else
    {
        // Low-expert verifier (e.g. M=2..3): split Gate and Up for 2x task parallelism across
        // physical cores, then quantize SwiGLU -> Q8_1 in parallel.
        float *const gate_scratch_ptr = const_cast<float *>(scratch.gate_scratch.data());
        float *const up_scratch_ptr = const_cast<float *>(scratch.up_scratch.data());
        const size_t n_gu_tasks = 2u * num_experts * static_cast<size_t>(gate_n_chunks);
        const size_t n_swiglu_tasks = num_experts * static_cast<size_t>(gate_n_chunks);

#pragma omp for schedule(static, 1)
        for (size_t t = 0; t < n_gu_tasks; ++t)
        {
            const bool is_up = (t & 1u) != 0u;
            const size_t ec = t >> 1u;
            const int ord_e = static_cast<int>(ec / static_cast<size_t>(gate_n_chunks));
            const int chunk = static_cast<int>(ec % static_cast<size_t>(gate_n_chunks));
            const int e = expert_order_ptr[ord_e];
            const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
            const int base_route = expert_begins_ptr[e];
            const int sr = down_desc_ptr[e].rows;
            const Q8_1Block *const in_q8_base = expert_input_ptr[e] ? expert_input_ptr[e] : router_q8_ptr;
            const Q8_1Block *in_rows[kStripMaxRows];
            for (int r = 0; r < sr; ++r)
            {
                const int unique_row = row_idx_ptr[base_route + r];
                in_rows[r] = in_q8_base +
                             static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
            }
            alignas(64) float tmp_buf[kStripMaxRows][kChunkCols];
            const auto &info = is_up ? up_info_ptr[e] : gate_info_ptr[e];
            runStripChunkOrdered(info, in_rows, sr, tmp_buf, chunk, cols, isa, down_desc_ptr[e].purpose);
            float *dst_base = is_up ? up_scratch_ptr : gate_scratch_ptr;
            const int col_offset = chunk * kChunkCols;
            for (int r = 0; r < sr; ++r)
            {
                std::memcpy(
                    dst_base + static_cast<size_t>(base_route + r) * static_cast<size_t>(intermediate) + col_offset,
                    tmp_buf[r],
                    static_cast<size_t>(cols) * sizeof(float));
            }
        }
        // Implicit barrier publishes gate_scratch & up_scratch.

#pragma omp for schedule(static)
        for (size_t t = 0; t < n_swiglu_tasks; ++t)
        {
            const int e = static_cast<int>(t / static_cast<size_t>(gate_n_chunks));
            const int chunk = static_cast<int>(t % static_cast<size_t>(gate_n_chunks));
            const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
            const int base_route = expert_begins_ptr[e];
            const int sr = down_desc_ptr[e].rows;
            const int col_offset = chunk * kChunkCols;
            const int q8_chunk_offset = chunk * 2;
            const auto e_swiglu_pol = expert_swiglu_pol_ptr[e];
            for (int r = 0; r < sr; ++r)
            {
                const size_t row_off = static_cast<size_t>(base_route + r) * static_cast<size_t>(intermediate) + col_offset;
                Q8_1Block *dst_q8 = activation_q8 +
                    static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row) +
                    q8_chunk_offset;
                quantizeSwiGLUChunkToQ8(
                    gate_scratch_ptr + row_off, up_scratch_ptr + row_off, dst_q8, cols, e_swiglu_pol, isa, swiglu_limit);
            }
        }
    }
    // Implicit barrier above publishes activation_q8 across all workers.

    // Phase 2: Weight-stationary Down directly into caller's destination route bank.
    // Cyclic static(1) across LPT-sorted experts distributes every multi-row expert's
    // chunks evenly across workers with zero atomic queue contention.
    const size_t total_down_chunks = num_experts * static_cast<size_t>(down_n_chunks);
    const int chunk_group = (total_down_chunks >= static_cast<size_t>(scratch.prepared_workers * 32))
                                ? 2
                                : 1;
    const int groups_per_expert = (down_n_chunks + chunk_group - 1) / chunk_group;
    const size_t n_down_tasks = num_experts * static_cast<size_t>(groups_per_expert);
#pragma omp for schedule(static, 1)
    for (size_t t = 0; t < n_down_tasks; ++t)
    {
        const int ord_e = static_cast<int>(t / static_cast<size_t>(groups_per_expert));
        const int g_idx = static_cast<int>(t % static_cast<size_t>(groups_per_expert));
        const int e = expert_order_ptr[ord_e];
        const auto &d_desc = down_desc_ptr[e];
        const auto &d_info = down_info_ptr[e];
        const int sr = d_desc.rows;
        const Q8_1Block *swiglu_rows[kStripMaxRows];
        for (int r = 0; r < sr; ++r)
            swiglu_rows[r] = d_desc.input_q8 + static_cast<size_t>(r) * static_cast<size_t>(activation_blocks_per_row);

        alignas(64) float out_buf[kStripMaxRows][kChunkCols];
        const int c_begin = g_idx * chunk_group;
        const int c_end = std::min(c_begin + chunk_group, down_n_chunks);
        for (int chunk = c_begin; chunk < c_end; ++chunk)
        {
            const int cols = std::min(kChunkCols, hidden_width - chunk * kChunkCols);
            runStripChunkOrdered(d_info, swiglu_rows, sr, out_buf, chunk, cols, isa, d_desc.purpose);
            const int col_offset = chunk * kChunkCols;
            for (int r = 0; r < sr; ++r)
            {
                float *dst = d_desc.output_rows.rowAddress(d_desc.output, d_desc.ldc, static_cast<size_t>(r)) +
                             col_offset;
                std::memcpy(dst, out_buf[r], static_cast<size_t>(cols) * sizeof(float));
            }
        }
    }
    return true;
}

void CPUNativeQuantisedGemmKernel::project_multi_row_chunk_ordered(
    const CPUNativeQuantisedPackedWeights &packed,
    const Q8_1Block *const *row_ptrs,
    int live_rows,
    float (*out_buf)[64],
    int chunk,
    int cols,
    int k_tiles,
    int bpt,
    ISALevel isa) noexcept
{
    if (live_rows <= 0 || cols <= 0)
        return;
    PreparedMatrixInfo info{};
    info.packed = &packed;
    info.k_blocks = packed.blocks_per_row;
    info.k_tiles = std::max(1, k_tiles);
    info.k_blocks_per_tile = std::max(1, bpt);
    info.is_nibble = packed.usesNibbleLUT();
    info.is_signed_int8 = packed.usesSignedInt8SingleScale() && !packed.is_asymmetric;
    info.is_compact_ms = packed.usesCompactMultiScale();
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (nativeNEONISA(isa))
    {
        info.neon_view = CPUNativeNEONMoEChunk::admit(packed);
        info.neon_dot = neon_execution::instruction(ISAPath::AUTO);
        info.k_tiles = CPUNativeNEONMoEChunk::partitions(info.neon_view.get());
        info.k_blocks_per_tile = (info.k_blocks + info.k_tiles - 1) / info.k_tiles;
    }
#endif
    const bool needs_lut = info.is_nibble && nibbleDecodeKind(packed.codebook_id) == NibbleDecodeKind::LUT;
    (void)needs_lut;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (needs_lut)
        info.lut512 = build_decode_lut(packed.codebook_id);
#endif
#if defined(__AVX2__)
    if (needs_lut)
        info.lut256 = build_decode_lut_avx2_for_codebook(packed.codebook_id);
#endif
    runStripChunkOrdered(info, row_ptrs, live_rows, out_buf, chunk, cols, isa, ProjectionRowsPurpose::Decode);
}

void CPUNativeQuantisedGemmKernel::project_multi_row_chunk_krange(
    const CPUNativeQuantisedPackedWeights &packed,
    const Q8_1Block *const *row_ptrs,
    int live_rows,
    float (*out_buf)[64],
    int chunk,
    int cols,
    int kb_start,
    int kb_end,
    ISALevel isa) noexcept
{
    if (live_rows <= 0 || cols <= 0)
        return;
    if (kb_start >= kb_end)
    {
        for (int r = 0; r < live_rows; ++r)
            std::memset(out_buf[r], 0, static_cast<size_t>(cols) * sizeof(float));
        return;
    }
    const bool is_nibble = packed.usesNibbleLUT();
    const bool is_signed_int8 = packed.usesSignedInt8SingleScale() && !packed.is_asymmetric;
    const bool is_compact_ms = packed.usesCompactMultiScale();
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512 && !is_compact_ms)
    {
        int r = 0;
        if (is_signed_int8)
        {
            for (; r + 6 <= live_rows; r += 6)
                gemm_6row_unsigned_int8_2z(packed, row_ptrs + r, out_buf + r, chunk, kb_end, 1, kb_end - kb_start, kb_start);
            if (live_rows - r == 5)
            {
                const Q8_1Block *pad6[6] = {
                    row_ptrs[r + 0], row_ptrs[r + 1], row_ptrs[r + 2],
                    row_ptrs[r + 3], row_ptrs[r + 4], row_ptrs[r + 4]};
                alignas(64) float tmp6[6][64];
                gemm_6row_unsigned_int8_2z(packed, pad6, tmp6, chunk, kb_end, 1, kb_end - kb_start, kb_start);
                for (int rr = 0; rr < 5; ++rr)
                    std::memcpy(out_buf[r + rr], tmp6[rr], sizeof(tmp6[rr]));
                r += 5;
            }
            else if (live_rows - r == 3)
            {
                gemm_3row_unsigned_int8_4z(packed, row_ptrs + r, out_buf + r, chunk, kb_end, 1, kb_end - kb_start, kb_start);
                r += 3;
            }
        }
        if (is_nibble)
        {
            const __m512i lut512 = (nibbleDecodeKind(packed.codebook_id) == NibbleDecodeKind::LUT)
                ? build_decode_lut(packed.codebook_id) : _mm512_setzero_si512();
            for (; r + 4 <= live_rows; r += 4)
                gemm_4row_native_1z_chunk<false>(
                    packed, row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3],
                    out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3],
                    chunk, kb_start, kb_end, lut512, false, cols);
            if (r + 3 <= live_rows)
            {
                gemm_3row_native_2z_chunk<false>(
                    packed, row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2],
                    out_buf[r], out_buf[r + 1], out_buf[r + 2],
                    chunk, kb_start, kb_end, lut512, false, cols);
                r += 3;
            }
            if (r + 2 <= live_rows)
            {
                gemm_2row_native_chunk<false>(
                    packed, row_ptrs[r], row_ptrs[r + 1],
                    out_buf[r], out_buf[r + 1],
                    chunk, kb_start, kb_end, lut512, false, cols);
                r += 2;
            }
            for (; r < live_rows; ++r)
                gemv_native_quantised_avx512_chunk_native<false>(
                    packed, row_ptrs[r], out_buf[r], chunk, kb_start, kb_end, lut512, false, cols);
        }
        else
        {
            for (; r + 4 <= live_rows; r += 4)
                gemm_4row_non_nibble_2z_chunk<false, false>(
                    packed, row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3],
                    out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3],
                    chunk, kb_start, kb_end, false, cols);
            if (r + 2 <= live_rows)
            {
                gemm_2row_non_nibble_chunk<false, false>(
                    packed, row_ptrs[r], row_ptrs[r + 1],
                    out_buf[r], out_buf[r + 1],
                    chunk, kb_start, kb_end, false, cols);
                r += 2;
            }
            for (; r < live_rows; ++r)
                gemv_native_quantised_avx512_chunk_non_nibble<false>(
                    packed, row_ptrs[r], out_buf[r], chunk, kb_start, kb_end, false, cols);
        }
        return;
    }
#endif
#if defined(__AVX2__)
    if (isa >= ISALevel::AVX2 && !is_compact_ms)
    {
        int r = 0;
        if (is_nibble)
        {
            const __m256i lut256 = (nibbleDecodeKind(packed.codebook_id) == NibbleDecodeKind::LUT)
                ? build_decode_lut_avx2_for_codebook(packed.codebook_id) : _mm256_setzero_si256();
            for (; r + 2 <= live_rows; r += 2)
                gemm_2row_native_chunk_avx2<false>(
                    packed, row_ptrs[r], row_ptrs[r + 1],
                    out_buf[r], out_buf[r + 1],
                    chunk, kb_start, kb_end, lut256, false, cols);
            for (; r < live_rows; ++r)
                gemv_avx2_chunk_native<false>(
                    packed, row_ptrs[r], out_buf[r], chunk, kb_start, kb_end, lut256, false, cols);
        }
        else
        {
            for (; r + 2 <= live_rows; r += 2)
                gemm_2row_non_nibble_chunk_avx2<false, false>(
                    packed, row_ptrs[r], row_ptrs[r + 1],
                    out_buf[r], out_buf[r + 1],
                    chunk, kb_start, kb_end, false, cols);
            for (; r < live_rows; ++r)
                gemv_avx2_chunk_non_nibble<false>(
                    packed, row_ptrs[r], out_buf[r], chunk, kb_start, kb_end, false, cols);
        }
        return;
    }
#endif
    (void)is_nibble;
    (void)is_signed_int8;
    (void)is_compact_ms;
    (void)isa;
    for (int r = 0; r < live_rows; ++r)
        gemv_native_quantised_scalar_chunk(packed, row_ptrs[r], out_buf[r], chunk, kb_start, kb_end, cols);
}

} // namespace llaminar2::cpu::native_quantised

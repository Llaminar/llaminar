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
#include "CPUNativeQuantisedCodebookPanelsAVX512.h"
#include "CPUNativeQuantisedCodebookPanelsAVX2.h"
#include "CPUNativeQuantisedCodebookPanelsAMX.h"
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
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace llaminar2::cpu::native_quantised
{
namespace
{
    inline void cpuSpinPause() noexcept
    {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }

    constexpr int kStripMaxRows = 64;
    constexpr int kChunkCols = 64;

    /** @brief How the grouped expert FFN shares its work among the team. Every schedule gives the same bits. */
    enum class GroupedExpertSchedule : std::uint8_t
    {
        HotColumns,      ///< Prefill with hot experts: these split by columns over all rows, cold ones run whole.
        StandaloneRows,  ///< One row per expert: the split-K plan of the standalone one-row engine.
        WholeExperts,    ///< One task runs Gate, Up, SwiGLU and Down of one expert strip.
        BalancedColumns, ///< Gate and Up are separate column tasks, for few or small experts.
        FusedColumns,    ///< One task runs Gate, Up and SwiGLU of 64 columns. Down follows.
    };

    /** @return Stable name for counters. */
    constexpr const char *groupedExpertScheduleName(GroupedExpertSchedule schedule) noexcept
    {
        switch (schedule)
        {
        case GroupedExpertSchedule::HotColumns: return "hot_columns";
        case GroupedExpertSchedule::StandaloneRows: return "standalone_rows";
        case GroupedExpertSchedule::WholeExperts: return "whole_experts";
        case GroupedExpertSchedule::BalancedColumns: return "balanced_columns";
        case GroupedExpertSchedule::FusedColumns: return "fused_columns";
        }
        return "invalid";
    }

    /**
     * @brief Choose the schedule that keeps the team busy with the fewest hand-overs between cores.
     * @param strips Whole-expert tasks, at most kStripMaxRows routes each.
     * @param experts Active experts.
     * @param routes Route rows of all experts.
     * @param largest Rows of the largest expert.
     * @param intermediate Output columns of Gate and Up.
     * @param workers Team width.
     * @param oneRowEach Every expert has exactly one row and the standalone engine admits the shape.
     * @details Hot prefill experts are recognized before this choice. Whole experts need at least five waves of tasks. With 60
     * to 90 experts on 28 cores (two or three waves) they leave up to a quarter of the cores idle in the last wave, while
     * column tasks still balance.
     *
     * Balanced columns get enough tasks out of few small experts, but they hand every Gate and Up value to another core.
     * Wide experts fill the team with fused columns alone, from four tasks per worker on.
     */
    constexpr GroupedExpertSchedule chooseGroupedExpertSchedule(std::size_t strips, std::size_t experts, int routes,
        int largest, int intermediate, int workers, bool oneRowEach) noexcept
    {
        if (strips >= static_cast<std::size_t>(std::max(2, workers * 5))) return GroupedExpertSchedule::WholeExperts;
        if (oneRowEach) return GroupedExpertSchedule::StandaloneRows;
        constexpr int wideExpert = 1024;
        const auto fusedTasks = experts * static_cast<std::size_t>((intermediate + kChunkCols - 1) / kChunkCols);
        const bool filled = intermediate >= wideExpert && fusedTasks >= 4u * static_cast<std::size_t>(workers);
        return routes <= 64 && largest <= 32 && experts <= 56 && intermediate <= 4096 && !filled
            ? GroupedExpertSchedule::BalancedColumns : GroupedExpertSchedule::FusedColumns;
    }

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

    struct PrefillRowAuxViews
    {
        const int16_t *const *low_sum_ptrs = nullptr;
        const float *const *scale_ptrs = nullptr;
        const uint8_t *const *u8_ptrs = nullptr;
    };

    struct Phase1StripTask
    {
        int expert_idx;
        int chunk;
        int strip_begin;
        int strip_rows;
        int hot_band_idx = -1;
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

    struct HybridPhase2Task
    {
        int expert_idx;
        int chunk_begin;
        int chunk_count;
        int strip_begin;
        int strip_rows;
        uint64_t cost;
        bool is_whole_expert;
        int hot_band_idx = -1;
    };

    struct alignas(64) AlignedChunkRow
    {
        float v[kChunkCols];
    };
    static_assert(sizeof(AlignedChunkRow) == kChunkCols * sizeof(float));
    static_assert(alignof(AlignedChunkRow) == 64);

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
     * @brief Single-pass ordered AVX-512 small-row Q8_0 kernel (R = 2 or 4 rows) with zero stack part_buf.
     */
    template <CPUProjectionNumericalPolicy Policy, int R>
    __attribute__((noinline)) void gemm_small_rows_unsigned_int8_2z_impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *rows,
        float (*out_buf)[64],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt) noexcept
    {
        static_assert(R == 2 || R == 4);
        const uint8_t *const base = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
        const int parts = std::max(1, k_tiles);
        const __m512i sign_bit = _mm512_set1_epi8(-128);

        for (int zbase = 0; zbase < 4; zbase += 2)
        {
            const int col0 = zbase * 16;
            const int col1 = (zbase + 1) * 16;
            __m512 tot0[R], tot1[R];
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                tot0[r] = _mm512_setzero_ps();
                tot1[r] = _mm512_setzero_ps();
            }
            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? 0 : std::min(kt * bpt, k_blocks);
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                __m512 fp0[R], fp1[R];
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    fp0[r] = _mm512_setzero_ps();
                    fp1[r] = _mm512_setzero_ps();
                }
                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                    __m512i i0[R], i1[R];
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        i0[r] = _mm512_setzero_si512();
                        i1[r] = _mm512_setzero_si512();
                    }
                    for (int g = 0; g < 8; ++g)
                    {
                        __m512i abc[R];
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            int32_t w;
                            std::memcpy(&w, rows[r][kb].qs + g * 4, 4);
                            abc[r] = _mm512_set1_epi32(w);
                        }
                        const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + static_cast<size_t>(zbase) * 64u;
                        const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp), sign_bit);
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                            i0[r] = _mm512_dpbusd_epi32(i0[r], b0, abc[r]);
                        const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                            i1[r] = _mm512_dpbusd_epi32(i1[r], b1, abc[r]);
                    }
                    const uint16_t *const sc_ptr =
                        reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + zbase * 16;
                    const __m512 sc0 = loadScales512(packed, sc_ptr);
                    const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const Q8_1Block &ar = rows[r][kb];
                        const __m512i ub = _mm512_set1_epi32(static_cast<int32_t>(ar.sum_qs) * 128);
                        const float dr = nativeQuantisedFP16ScaleToFP32(ar.d);
                        fp0[r] = accumulateSingleScaleBlockAVX512(fp0[r], _mm512_sub_epi32(i0[r], ub), sc0, dr, Policy);
                        fp1[r] = accumulateSingleScaleBlockAVX512(fp1[r], _mm512_sub_epi32(i1[r], ub), sc1, dr, Policy);
                    }
                }
                if (kt == 0)
                {
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        tot0[r] = fp0[r];
                        tot1[r] = fp1[r];
                    }
                }
                else
                {
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        {
                            tot0[r] = addOrderedAVX512(tot0[r], fp0[r]);
                            tot1[r] = addOrderedAVX512(tot1[r], fp1[r]);
                        }
                        else
                        {
                            tot0[r] = _mm512_add_ps(tot0[r], fp0[r]);
                            tot1[r] = _mm512_add_ps(tot1[r], fp1[r]);
                        }
                    }
                }
            }
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                _mm512_storeu_ps(out_buf[r] + col0, tot0[r]);
                _mm512_storeu_ps(out_buf[r] + col1, tot1[r]);
            }
        }
    }

    inline void computeQ8ChunkSumW128AVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int kb_start,
        int kb_end,
        int32_t (*sum_w)[64]) noexcept
    {
        const uint8_t *const base = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
        const __m512i ones = _mm512_set1_epi8(1);
        for (int kb = kb_start; kb < kb_end; ++kb)
        {
            const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
            __m512i s0 = _mm512_setzero_si512(), s1 = _mm512_setzero_si512();
            __m512i s2 = _mm512_setzero_si512(), s3 = _mm512_setzero_si512();
            for (int g = 0; g < 8; ++g)
            {
                const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u;
                s0 = _mm512_dpbusd_epi32(s0, ones, _mm512_load_si512(gp + 0));
                s1 = _mm512_dpbusd_epi32(s1, ones, _mm512_load_si512(gp + 64));
                s2 = _mm512_dpbusd_epi32(s2, ones, _mm512_load_si512(gp + 128));
                s3 = _mm512_dpbusd_epi32(s3, ones, _mm512_load_si512(gp + 192));
            }
            const int idx = kb - kb_start;
            _mm512_store_si512(sum_w[idx] + 0, _mm512_slli_epi32(s0, 7));
            _mm512_store_si512(sum_w[idx] + 16, _mm512_slli_epi32(s1, 7));
            _mm512_store_si512(sum_w[idx] + 32, _mm512_slli_epi32(s2, 7));
            _mm512_store_si512(sum_w[idx] + 48, _mm512_slli_epi32(s3, 7));
        }
    }

    // Flipped-operand indexed-row AVX-512 Q8_0 kernel (R=1..6 x 2 ZMM, 0 ZMM spills):
    // consumes pre-flipped unsigned activations (a ^ 0x80), precomputed FP32 scales, and
    // per-chunk sum_w_128 offsets to eliminate weight vpxord and per-block FP16/NaN branches.
    template <CPUProjectionNumericalPolicy Policy, int R>
    inline void consumeQ8IndexedU8L1TileAVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        const uint8_t *const *u8_ptrs,
        const float *const *scale_ptrs,
        const int32_t (*sum_w)[64],
        int sum_w_kb0,
        float (*dst_buf)[64],
        int chunk,
        int zbase,
        int kb0,
        int kb1,
        PanelAccumMode mode) noexcept
    {
        static_assert(R >= 1 && R <= 6);
        const uint8_t *const base = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
        const size_t z_byte_off = static_cast<size_t>(zbase) * 64u;
        const int col0 = zbase * 16;
        const int col1 = (zbase + 1) * 16;

        const uint8_t *up[R];
        const float *sp[R];
        __m512 fp0[R], fp1[R];
        const bool load_init = (mode == PanelAccumMode::Accumulate);
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r)
        {
            up[r] = u8_ptrs[r];
            sp[r] = scale_ptrs[r];
            fp0[r] = load_init ? _mm512_loadu_ps(dst_buf[r] + col0) : _mm512_setzero_ps();
            fp1[r] = load_init ? _mm512_loadu_ps(dst_buf[r] + col1) : _mm512_setzero_ps();
        }
        for (int kb = kb0; kb < kb1; ++kb)
        {
            const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
            __m512i i0[R], i1[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                i0[r] = _mm512_setzero_si512();
                i1[r] = _mm512_setzero_si512();
            }
            for (int g = 0; g < 8; ++g)
            {
                const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + z_byte_off;
                const __m512i b0 = _mm512_load_si512(gp + 0);
                const __m512i b1 = _mm512_load_si512(gp + 64);
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    int32_t w;
                    std::memcpy(&w, up[r] + static_cast<size_t>(kb) * 32u + static_cast<size_t>(g) * 4u, 4);
                    const __m512i a_bc = _mm512_set1_epi32(w);
                    i0[r] = _mm512_dpbusd_epi32(i0[r], a_bc, b0);
                    i1[r] = _mm512_dpbusd_epi32(i1[r], a_bc, b1);
                }
            }
            const uint16_t *const sc_ptr =
                reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + col0;
            const __m512 sc0 = loadScales512(packed, sc_ptr);
            const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
            const __m512i sw0 = _mm512_load_si512(sum_w[kb - sum_w_kb0] + col0);
            const __m512i sw1 = _mm512_load_si512(sum_w[kb - sum_w_kb0] + col1);
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                const float dr = sp[r][kb];
                fp0[r] = accumulateSingleScaleBlockAVX512(fp0[r], _mm512_sub_epi32(i0[r], sw0), sc0, dr, Policy);
                fp1[r] = accumulateSingleScaleBlockAVX512(fp1[r], _mm512_sub_epi32(i1[r], sw1), sc1, dr, Policy);
            }
        }
        if (mode == PanelAccumMode::FoldOrdered)
        {
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                const __m512 prev0 = _mm512_loadu_ps(dst_buf[r] + col0);
                const __m512 prev1 = _mm512_loadu_ps(dst_buf[r] + col1);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    _mm512_storeu_ps(dst_buf[r] + col0, addOrderedAVX512(prev0, fp0[r]));
                    _mm512_storeu_ps(dst_buf[r] + col1, addOrderedAVX512(prev1, fp1[r]));
                }
                else
                {
                    _mm512_storeu_ps(dst_buf[r] + col0, _mm512_add_ps(prev0, fp0[r]));
                    _mm512_storeu_ps(dst_buf[r] + col1, _mm512_add_ps(prev1, fp1[r]));
                }
            }
        }
        else
        {
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                _mm512_storeu_ps(dst_buf[r] + col0, fp0[r]);
                _mm512_storeu_ps(dst_buf[r] + col1, fp1[r]);
            }
        }
    }

    template <CPUProjectionNumericalPolicy Policy>
    __attribute__((noinline)) void runQ8StripChunkU8SpanAVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        const uint8_t *const *sub_u8,
        const float *const *sub_scales,
        const int32_t (*precomp_sw)[64],
        int sr,
        int chunk,
        int kb_start,
        int kb_end,
        float (*dst)[64],
        bool fold_direct) noexcept
    {
        constexpr int kKbBlock = 64;
        alignas(64) int32_t local_sum_w[kKbBlock][64];
        for (int kb0 = kb_start; kb0 < kb_end; kb0 += kKbBlock)
        {
            const int kb1 = std::min(kb0 + kKbBlock, kb_end);
            const int32_t (*sw_ptr)[64] = precomp_sw;
            int sw_kb0 = 0;
            if (!sw_ptr)
            {
                computeQ8ChunkSumW128AVX512(packed, chunk, kb0, kb1, local_sum_w);
                sw_ptr = local_sum_w;
                sw_kb0 = kb0;
            }
            const PanelAccumMode mode = fold_direct
                ? PanelAccumMode::FoldOrdered
                : ((kb0 == kb_start) ? PanelAccumMode::Write : PanelAccumMode::Accumulate);
            for (int zbase = 0; zbase < 4; zbase += 2)
            {
                int r = 0;
                for (; r + 6 <= sr; r += 6)
                    consumeQ8IndexedU8L1TileAVX512<Policy, 6>(
                        packed, sub_u8 + r, sub_scales + r, sw_ptr, sw_kb0, dst + r, chunk, zbase, kb0, kb1, mode);
                const int rem = sr - r;
                if (rem == 5)
                    consumeQ8IndexedU8L1TileAVX512<Policy, 5>(
                        packed, sub_u8 + r, sub_scales + r, sw_ptr, sw_kb0, dst + r, chunk, zbase, kb0, kb1, mode);
                else if (rem == 4)
                    consumeQ8IndexedU8L1TileAVX512<Policy, 4>(
                        packed, sub_u8 + r, sub_scales + r, sw_ptr, sw_kb0, dst + r, chunk, zbase, kb0, kb1, mode);
                else if (rem == 3)
                    consumeQ8IndexedU8L1TileAVX512<Policy, 3>(
                        packed, sub_u8 + r, sub_scales + r, sw_ptr, sw_kb0, dst + r, chunk, zbase, kb0, kb1, mode);
                else if (rem == 2)
                    consumeQ8IndexedU8L1TileAVX512<Policy, 2>(
                        packed, sub_u8 + r, sub_scales + r, sw_ptr, sw_kb0, dst + r, chunk, zbase, kb0, kb1, mode);
                else if (rem == 1)
                    consumeQ8IndexedU8L1TileAVX512<Policy, 1>(
                        packed, sub_u8 + r, sub_scales + r, sw_ptr, sw_kb0, dst + r, chunk, zbase, kb0, kb1, mode);
            }
        }
    }

    /**
     * @brief L2/L1d-blocked arbitrary-row AVX-512 Q8_0 indexed-row strip kernel (6-row x 2-ZMM + 5/4/3/2/1 tails).
     *
     * Hoists row pointers outside the K loop and streams up to 64 K blocks (69.6 KiB, L2-resident)
     * in a single register pass per half-chunk with zero intermediate tile reload/store roundtrips
     * for all K <= 2048, while preserving exact ascending K-partition FP32 reduction order.
     */
    template <CPUProjectionNumericalPolicy Policy, int R>
    inline void consumeQ8IndexedL1TileAVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        float (*dst_buf)[64],
        int chunk,
        int zbase,
        int kb0,
        int kb1,
        PanelAccumMode mode) noexcept
    {
        static_assert(R >= 1 && R <= 6);
        const uint8_t *const base = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
        const size_t z_byte_off = static_cast<size_t>(zbase) * 64u;
        const int col0 = zbase * 16;
        const int col1 = (zbase + 1) * 16;

        const Q8_1Block *rp[R];
        __m512 fp0[R], fp1[R];
        const bool load_init = (mode == PanelAccumMode::Accumulate);
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r)
        {
            rp[r] = row_ptrs[r];
            fp0[r] = load_init ? _mm512_loadu_ps(dst_buf[r] + col0) : _mm512_setzero_ps();
            fp1[r] = load_init ? _mm512_loadu_ps(dst_buf[r] + col1) : _mm512_setzero_ps();
        }
        const __m512i sign_bit = _mm512_set1_epi8(-128);
        for (int kb = kb0; kb < kb1; ++kb)
        {
            const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
            __m512i i0[R], i1[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                i0[r] = _mm512_setzero_si512();
                i1[r] = _mm512_setzero_si512();
            }
            for (int g = 0; g < 8; ++g)
            {
                const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + z_byte_off;
                const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp), sign_bit);
                const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    int32_t w;
                    std::memcpy(&w, rp[r][kb].qs + g * 4, 4);
                    const __m512i a_bc = _mm512_set1_epi32(w);
                    i0[r] = _mm512_dpbusd_epi32(i0[r], b0, a_bc);
                    i1[r] = _mm512_dpbusd_epi32(i1[r], b1, a_bc);
                }
            }
            const uint16_t *const sc_ptr =
                reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + col0;
            const __m512 sc0 = loadScales512(packed, sc_ptr);
            const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                const Q8_1Block &ar = rp[r][kb];
                const __m512i ub = _mm512_set1_epi32(static_cast<int32_t>(ar.sum_qs) * 128);
                const float dr = nativeQuantisedFP16ScaleToFP32(ar.d);
                fp0[r] = accumulateSingleScaleBlockAVX512(fp0[r], _mm512_sub_epi32(i0[r], ub), sc0, dr, Policy);
                fp1[r] = accumulateSingleScaleBlockAVX512(fp1[r], _mm512_sub_epi32(i1[r], ub), sc1, dr, Policy);
            }
        }
        if (mode == PanelAccumMode::FoldOrdered)
        {
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                const __m512 prev0 = _mm512_loadu_ps(dst_buf[r] + col0);
                const __m512 prev1 = _mm512_loadu_ps(dst_buf[r] + col1);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    _mm512_storeu_ps(dst_buf[r] + col0, addOrderedAVX512(prev0, fp0[r]));
                    _mm512_storeu_ps(dst_buf[r] + col1, addOrderedAVX512(prev1, fp1[r]));
                }
                else
                {
                    _mm512_storeu_ps(dst_buf[r] + col0, _mm512_add_ps(prev0, fp0[r]));
                    _mm512_storeu_ps(dst_buf[r] + col1, _mm512_add_ps(prev1, fp1[r]));
                }
            }
        }
        else
        {
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                _mm512_storeu_ps(dst_buf[r] + col0, fp0[r]);
                _mm512_storeu_ps(dst_buf[r] + col1, fp1[r]);
            }
        }
    }

    template <CPUProjectionNumericalPolicy Policy>
    __attribute__((noinline)) void runQ8StripChunkSpanAVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *sub_rows,
        int sr,
        int chunk,
        int kb_start,
        int kb_end,
        float (*dst)[64],
        bool fold_direct) noexcept
    {
        constexpr int kKbBlock = 64;
        for (int zbase = 0; zbase < 4; zbase += 2)
        {
            for (int kb0 = kb_start; kb0 < kb_end; kb0 += kKbBlock)
            {
                const int kb1 = std::min(kb0 + kKbBlock, kb_end);
                const PanelAccumMode mode = fold_direct
                    ? PanelAccumMode::FoldOrdered
                    : ((kb0 == kb_start) ? PanelAccumMode::Write : PanelAccumMode::Accumulate);
                int r = 0;
                for (; r + 6 <= sr; r += 6)
                    consumeQ8IndexedL1TileAVX512<Policy, 6>(packed, sub_rows + r, dst + r, chunk, zbase, kb0, kb1, mode);
                const int rem = sr - r;
                if (rem == 5)
                    consumeQ8IndexedL1TileAVX512<Policy, 5>(packed, sub_rows + r, dst + r, chunk, zbase, kb0, kb1, mode);
                else if (rem == 4)
                    consumeQ8IndexedL1TileAVX512<Policy, 4>(packed, sub_rows + r, dst + r, chunk, zbase, kb0, kb1, mode);
                else if (rem == 3)
                    consumeQ8IndexedL1TileAVX512<Policy, 3>(packed, sub_rows + r, dst + r, chunk, zbase, kb0, kb1, mode);
                else if (rem == 2)
                    consumeQ8IndexedL1TileAVX512<Policy, 2>(packed, sub_rows + r, dst + r, chunk, zbase, kb0, kb1, mode);
                else if (rem == 1)
                    consumeQ8IndexedL1TileAVX512<Policy, 1>(packed, sub_rows + r, dst + r, chunk, zbase, kb0, kb1, mode);
            }
        }
    }

    template <CPUProjectionNumericalPolicy Policy>
    __attribute__((noinline)) void runQ8StripChunkL1AVX512Impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        const uint8_t *const *u8_ptrs,
        const float *const *scale_ptrs,
        int strip_rows,
        float (*out_buf)[64],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt) noexcept
    {
        // Sub-strips of 48 rows (8 x 6-row tiles, 12 KiB full-chunk) and 64-block L2-hot
        // K slices execute K <= 2048 in one register pass with zero tile reload/store
        // roundtrips while keeping code footprint L1i-resident.
        constexpr int kSubMaxRows = 48;
        constexpr int kKbBlock = 64;
        const int parts = std::max(1, k_tiles);
        const bool use_u8 = (u8_ptrs != nullptr && scale_ptrs != nullptr);

        alignas(64) int32_t sum_w_full[kKbBlock][64];
        const int32_t (*precomp_sw)[64] = nullptr;
        if (use_u8 && k_blocks <= kKbBlock)
        {
            computeQ8ChunkSumW128AVX512(packed, chunk, 0, k_blocks, sum_w_full);
            precomp_sw = sum_w_full;
        }

        alignas(64) float part_buf[kSubMaxRows][64];
        for (int sub = 0; sub < strip_rows; sub += kSubMaxRows)
        {
            const int sr = std::min(kSubMaxRows, strip_rows - sub);
            const Q8_1Block *const *sub_rows = row_ptrs + sub;
            const uint8_t *const *sub_u8 = use_u8 ? (u8_ptrs + sub) : nullptr;
            const float *const *sub_scales = use_u8 ? (scale_ptrs + sub) : nullptr;
            float (*sub_out)[64] = out_buf + sub;
            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? 0 : std::min(kt * bpt, k_blocks);
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                if (kb_start >= kb_end)
                {
                    if (kt == 0)
                    {
                        for (int r = 0; r < sr; ++r)
                            std::memset(sub_out[r], 0, kChunkCols * sizeof(float));
                    }
                    else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        const __m512 z = _mm512_setzero_ps();
                        for (int r = 0; r < sr; ++r)
                        {
                            for (int c = 0; c < 64; c += 16)
                                _mm512_storeu_ps(sub_out[r] + c, addOrderedAVX512(_mm512_loadu_ps(sub_out[r] + c), z));
                        }
                    }
                    continue;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= kKbBlock);
                if (kt == 0 || can_fold_direct)
                {
                    if (use_u8)
                        runQ8StripChunkU8SpanAVX512<Policy>(
                            packed, sub_u8, sub_scales, precomp_sw, sr, chunk, kb_start, kb_end, sub_out, can_fold_direct);
                    else
                        runQ8StripChunkSpanAVX512<Policy>(packed, sub_rows, sr, chunk, kb_start, kb_end, sub_out, can_fold_direct);
                }
                else
                {
                    if (use_u8)
                        runQ8StripChunkU8SpanAVX512<Policy>(
                            packed, sub_u8, sub_scales, precomp_sw, sr, chunk, kb_start, kb_end, part_buf, false);
                    else
                        runQ8StripChunkSpanAVX512<Policy>(packed, sub_rows, sr, chunk, kb_start, kb_end, part_buf, false);
                    for (int r = 0; r < sr; ++r)
                    {
                        for (int c = 0; c < 64; c += 16)
                        {
                            const __m512 a = _mm512_loadu_ps(sub_out[r] + c);
                            const __m512 b = _mm512_load_ps(part_buf[r] + c);
                            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                _mm512_storeu_ps(sub_out[r] + c, addOrderedAVX512(a, b));
                            else
                                _mm512_storeu_ps(sub_out[r] + c, _mm512_add_ps(a, b));
                        }
                    }
                }
            }
        }
    }

        // Dedicated contiguous 32-column half-chunk AVX-512 Q8_0 kernel (6-row x 2-ZMM, 0 spills)
        // for single-expert SharedExpertFFN prefill: zero row_ptrs indirection, exact 2.0-wave
        // Gate/Up balance over narrow N=256 (8 half-chunks x 7 bands = 56 tasks on 28 cores).
        template <CPUProjectionNumericalPolicy Policy, int R>
        inline void consumeQ8ContiguousHalfTileAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *a_rows,
            size_t kb_stride,
            float (*tile)[32],
            int chunk,
            int zbase,
            int kb0,
            int kb1,
            PanelAccumMode mode) noexcept
        {
            static_assert(R >= 1 && R <= 6);
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t z_byte_off = static_cast<size_t>(zbase) * 64u;
            const int sc_off = zbase * 16;

            const Q8_1Block *rp[R];
            __m512 fp0[R], fp1[R];
            const bool load_init = (mode == PanelAccumMode::Accumulate);
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                rp[r] = a_rows + static_cast<size_t>(r) * kb_stride;
                fp0[r] = load_init ? _mm512_load_ps(tile[r] + 0) : _mm512_setzero_ps();
                fp1[r] = load_init ? _mm512_load_ps(tile[r] + 16) : _mm512_setzero_ps();
            }
            const __m512i sign_bit = _mm512_set1_epi8(-128);
            for (int kb = kb0; kb < kb1; ++kb)
            {
                const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                __m512i i0[R], i1[R];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    i0[r] = _mm512_setzero_si512();
                    i1[r] = _mm512_setzero_si512();
                }
                for (int g = 0; g < 8; ++g)
                {
                    const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + z_byte_off;
                    const __m512i b0 = _mm512_xor_si512(_mm512_load_si512(gp), sign_bit);
                    const __m512i b1 = _mm512_xor_si512(_mm512_load_si512(gp + 64), sign_bit);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t w;
                        std::memcpy(&w, rp[r][kb].qs + g * 4, 4);
                        const __m512i a_bc = _mm512_set1_epi32(w);
                        i0[r] = _mm512_dpbusd_epi32(i0[r], b0, a_bc);
                        i1[r] = _mm512_dpbusd_epi32(i1[r], b1, a_bc);
                    }
                }
                const uint16_t *const sc_ptr =
                    reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + sc_off;
                const __m512 sc0 = loadScales512(packed, sc_ptr);
                const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const Q8_1Block &ar = rp[r][kb];
                    const __m512i ub = _mm512_set1_epi32(static_cast<int32_t>(ar.sum_qs) * 128);
                    const float dr = nativeQuantisedFP16ScaleToFP32(ar.d);
                    fp0[r] = accumulateSingleScaleBlockAVX512(fp0[r], _mm512_sub_epi32(i0[r], ub), sc0, dr, Policy);
                    fp1[r] = accumulateSingleScaleBlockAVX512(fp1[r], _mm512_sub_epi32(i1[r], ub), sc1, dr, Policy);
                }
            }
            if (mode == PanelAccumMode::FoldOrdered)
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const __m512 p0 = _mm512_load_ps(tile[r] + 0);
                    const __m512 p1 = _mm512_load_ps(tile[r] + 16);
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        _mm512_store_ps(tile[r] + 0, addOrderedAVX512(p0, fp0[r]));
                        _mm512_store_ps(tile[r] + 16, addOrderedAVX512(p1, fp1[r]));
                    }
                    else
                    {
                        _mm512_store_ps(tile[r] + 0, _mm512_add_ps(p0, fp0[r]));
                        _mm512_store_ps(tile[r] + 16, _mm512_add_ps(p1, fp1[r]));
                    }
                }
            }
            else
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    _mm512_store_ps(tile[r] + 0, fp0[r]);
                    _mm512_store_ps(tile[r] + 16, fp1[r]);
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        __attribute__((noinline)) void runQ8ContiguousHalfChunkSubstripAVX512Impl(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *a_rows,
            size_t kb_stride,
            int sr,
            float (*out_tile)[32],
            int chunk,
            int zbase,
            int k_blocks,
            int k_tiles,
            int bpt) noexcept
        {
            constexpr int kKbBlock = 64;
            const int parts = std::max(1, k_tiles);
            alignas(64) float part_tile[48][32];
            auto run_span = [&](int kb_start, int kb_end, float (*dst)[32], bool fold_direct) noexcept {
                for (int kb0 = kb_start; kb0 < kb_end; kb0 += kKbBlock)
                {
                    const int kb1 = std::min(kb0 + kKbBlock, kb_end);
                    const PanelAccumMode mode = fold_direct
                        ? PanelAccumMode::FoldOrdered
                        : ((kb0 == kb_start) ? PanelAccumMode::Write : PanelAccumMode::Accumulate);
                    int r = 0;
                    for (; r + 6 <= sr; r += 6)
                        consumeQ8ContiguousHalfTileAVX512<Policy, 6>(
                            packed, a_rows + static_cast<size_t>(r) * kb_stride, kb_stride, dst + r, chunk, zbase, kb0, kb1, mode);
                    const int rem = sr - r;
                    if (rem == 5)
                        consumeQ8ContiguousHalfTileAVX512<Policy, 5>(
                            packed, a_rows + static_cast<size_t>(r) * kb_stride, kb_stride, dst + r, chunk, zbase, kb0, kb1, mode);
                    else if (rem == 4)
                        consumeQ8ContiguousHalfTileAVX512<Policy, 4>(
                            packed, a_rows + static_cast<size_t>(r) * kb_stride, kb_stride, dst + r, chunk, zbase, kb0, kb1, mode);
                    else if (rem == 3)
                        consumeQ8ContiguousHalfTileAVX512<Policy, 3>(
                            packed, a_rows + static_cast<size_t>(r) * kb_stride, kb_stride, dst + r, chunk, zbase, kb0, kb1, mode);
                    else if (rem == 2)
                        consumeQ8ContiguousHalfTileAVX512<Policy, 2>(
                            packed, a_rows + static_cast<size_t>(r) * kb_stride, kb_stride, dst + r, chunk, zbase, kb0, kb1, mode);
                    else if (rem == 1)
                        consumeQ8ContiguousHalfTileAVX512<Policy, 1>(
                            packed, a_rows + static_cast<size_t>(r) * kb_stride, kb_stride, dst + r, chunk, zbase, kb0, kb1, mode);
                }
            };
            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? 0 : std::min(kt * bpt, k_blocks);
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                if (kb_start >= kb_end)
                {
                    if (kt == 0)
                    {
                        for (int r = 0; r < sr; ++r)
                            std::memset(out_tile[r], 0, 32u * sizeof(float));
                    }
                    else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        const __m512 z = _mm512_setzero_ps();
                        for (int r = 0; r < sr; ++r)
                        {
                            _mm512_store_ps(out_tile[r] + 0, addOrderedAVX512(_mm512_load_ps(out_tile[r] + 0), z));
                            _mm512_store_ps(out_tile[r] + 16, addOrderedAVX512(_mm512_load_ps(out_tile[r] + 16), z));
                        }
                    }
                    continue;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= kKbBlock);
                if (kt == 0 || can_fold_direct)
                {
                    run_span(kb_start, kb_end, out_tile, can_fold_direct);
                }
                else
                {
                    run_span(kb_start, kb_end, part_tile, false);
                    for (int r = 0; r < sr; ++r)
                    {
                        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        {
                            _mm512_store_ps(out_tile[r] + 0, addOrderedAVX512(_mm512_load_ps(out_tile[r] + 0), _mm512_load_ps(part_tile[r] + 0)));
                            _mm512_store_ps(out_tile[r] + 16, addOrderedAVX512(_mm512_load_ps(out_tile[r] + 16), _mm512_load_ps(part_tile[r] + 16)));
                        }
                        else
                        {
                            _mm512_store_ps(out_tile[r] + 0, _mm512_add_ps(_mm512_load_ps(out_tile[r] + 0), _mm512_load_ps(part_tile[r] + 0)));
                            _mm512_store_ps(out_tile[r] + 16, _mm512_add_ps(_mm512_load_ps(out_tile[r] + 16), _mm512_load_ps(part_tile[r] + 16)));
                        }
                    }
                }
            }
        }

        inline void runQ8ContiguousHalfChunkSubstripAVX512(
            const PreparedMatrixInfo &m,
            const Q8_1Block *a_rows,
            size_t kb_stride,
            int sr,
            float (*out_tile)[32],
            int chunk,
            int zbase) noexcept
        {
            const auto &packed = *m.packed;
            if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                runQ8ContiguousHalfChunkSubstripAVX512Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                    packed, a_rows, kb_stride, sr, out_tile, chunk, zbase, m.k_blocks, m.k_tiles, m.k_blocks_per_tile);
            else
                runQ8ContiguousHalfChunkSubstripAVX512Impl<CPUProjectionNumericalPolicy::BackendNative>(
                    packed, a_rows, kb_stride, sr, out_tile, chunk, zbase, m.k_blocks, m.k_tiles, m.k_blocks_per_tile);
        }

        // Contiguous full-chunk 64-column flipped-operand AVX-512 Q8_0 kernel (R=1..6 x 2 ZMM,
        // 0 ZMM spills) for single-expert SharedExpertFFN prefill: zero vpxord, zero per-block
        // FP16/NaN branches, and 64-col full-chunk ownership (enabling inlined 64-col SwiGLU->Q8).
        template <CPUProjectionNumericalPolicy Policy, int R>
        inline void consumeQ8ContiguousFullU8TileAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const uint8_t *a_u8_rows,
            const float *dr_rows,
            size_t kb_stride,
            const int32_t (*sum_w)[64],
            int sum_w_kb0,
            float (*tile)[64],
            int chunk,
            int zh,
            int kb0,
            int kb1,
            PanelAccumMode mode) noexcept
        {
            static_assert(R >= 1 && R <= 6);
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t z_byte_off = static_cast<size_t>(zh) * 128u;
            const int col_off = zh * 32;

            const uint8_t *ap[R];
            const float *dp[R];
            __m512 fp0[R], fp1[R];
            const bool load_init = (mode == PanelAccumMode::Accumulate);
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                ap[r] = a_u8_rows + static_cast<size_t>(r) * kb_stride * 32u;
                dp[r] = dr_rows + static_cast<size_t>(r) * kb_stride;
                fp0[r] = load_init ? _mm512_load_ps(tile[r] + col_off + 0) : _mm512_setzero_ps();
                fp1[r] = load_init ? _mm512_load_ps(tile[r] + col_off + 16) : _mm512_setzero_ps();
            }
            for (int kb = kb0; kb < kb1; ++kb)
            {
                const uint8_t *const unit = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                __m512i i0[R], i1[R];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    i0[r] = _mm512_setzero_si512();
                    i1[r] = _mm512_setzero_si512();
                }
                for (int g = 0; g < 8; ++g)
                {
                    const uint8_t *const gp = unit + static_cast<size_t>(g) * 256u + z_byte_off;
                    const __m512i b0 = _mm512_load_si512(gp + 0);
                    const __m512i b1 = _mm512_load_si512(gp + 64);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t w;
                        std::memcpy(&w, ap[r] + static_cast<size_t>(kb) * 32u + static_cast<size_t>(g) * 4u, 4);
                        const __m512i a_bc = _mm512_set1_epi32(w);
                        i0[r] = _mm512_dpbusd_epi32(i0[r], a_bc, b0);
                        i1[r] = _mm512_dpbusd_epi32(i1[r], a_bc, b1);
                    }
                }
                const uint16_t *const sc_ptr =
                    reinterpret_cast<const uint16_t *>(unit + packed.data_stride) + col_off;
                const __m512 sc0 = loadScales512(packed, sc_ptr + 0);
                const __m512 sc1 = loadScales512(packed, sc_ptr + 16);
                const __m512i sw0 = _mm512_load_si512(sum_w[kb - sum_w_kb0] + col_off + 0);
                const __m512i sw1 = _mm512_load_si512(sum_w[kb - sum_w_kb0] + col_off + 16);
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const float dr = dp[r][kb];
                    fp0[r] = accumulateSingleScaleBlockAVX512(fp0[r], _mm512_sub_epi32(i0[r], sw0), sc0, dr, Policy);
                    fp1[r] = accumulateSingleScaleBlockAVX512(fp1[r], _mm512_sub_epi32(i1[r], sw1), sc1, dr, Policy);
                }
            }
            if (mode == PanelAccumMode::FoldOrdered)
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const __m512 p0 = _mm512_load_ps(tile[r] + col_off + 0);
                    const __m512 p1 = _mm512_load_ps(tile[r] + col_off + 16);
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        _mm512_store_ps(tile[r] + col_off + 0, addOrderedAVX512(p0, fp0[r]));
                        _mm512_store_ps(tile[r] + col_off + 16, addOrderedAVX512(p1, fp1[r]));
                    }
                    else
                    {
                        _mm512_store_ps(tile[r] + col_off + 0, _mm512_add_ps(p0, fp0[r]));
                        _mm512_store_ps(tile[r] + col_off + 16, _mm512_add_ps(p1, fp1[r]));
                    }
                }
            }
            else
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    _mm512_store_ps(tile[r] + col_off + 0, fp0[r]);
                    _mm512_store_ps(tile[r] + col_off + 16, fp1[r]);
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy>
        __attribute__((noinline)) void runQ8ContiguousFullChunkU8SubstripAVX512Impl(
            const CPUNativeQuantisedPackedWeights &packed,
            const uint8_t *a_u8_rows,
            const float *dr_rows,
            size_t kb_stride,
            const int32_t (*precomp_sw)[64],
            int sr,
            float (*out_tile)[64],
            int chunk,
            int num_halves,
            int k_blocks,
            int k_tiles,
            int bpt) noexcept
        {
            constexpr int kKbBlock = 64;
            const int parts = std::max(1, k_tiles);
            alignas(64) float part_tile[48][64];
            alignas(64) int32_t local_sum_w[kKbBlock][64];
            auto run_span = [&](int kb_start, int kb_end, float (*dst)[64], bool fold_direct) noexcept {
                for (int kb0 = kb_start; kb0 < kb_end; kb0 += kKbBlock)
                {
                    const int kb1 = std::min(kb0 + kKbBlock, kb_end);
                    const int32_t (*sw_ptr)[64] = precomp_sw;
                    int sw_kb0 = 0;
                    if (!sw_ptr)
                    {
                        computeQ8ChunkSumW128AVX512(packed, chunk, kb0, kb1, local_sum_w);
                        sw_ptr = local_sum_w;
                        sw_kb0 = kb0;
                    }
                    const PanelAccumMode mode = fold_direct
                        ? PanelAccumMode::FoldOrdered
                        : ((kb0 == kb_start) ? PanelAccumMode::Write : PanelAccumMode::Accumulate);
                    for (int zh = 0; zh < num_halves; ++zh)
                    {
                        int r = 0;
                        for (; r + 6 <= sr; r += 6)
                            consumeQ8ContiguousFullU8TileAVX512<Policy, 6>(
                                packed, a_u8_rows + static_cast<size_t>(r) * kb_stride * 32u,
                                dr_rows + static_cast<size_t>(r) * kb_stride,
                                kb_stride, sw_ptr, sw_kb0, dst + r, chunk, zh, kb0, kb1, mode);
                        const int rem = sr - r;
                        if (rem == 5)
                            consumeQ8ContiguousFullU8TileAVX512<Policy, 5>(
                                packed, a_u8_rows + static_cast<size_t>(r) * kb_stride * 32u,
                                dr_rows + static_cast<size_t>(r) * kb_stride,
                                kb_stride, sw_ptr, sw_kb0, dst + r, chunk, zh, kb0, kb1, mode);
                        else if (rem == 4)
                            consumeQ8ContiguousFullU8TileAVX512<Policy, 4>(
                                packed, a_u8_rows + static_cast<size_t>(r) * kb_stride * 32u,
                                dr_rows + static_cast<size_t>(r) * kb_stride,
                                kb_stride, sw_ptr, sw_kb0, dst + r, chunk, zh, kb0, kb1, mode);
                        else if (rem == 3)
                            consumeQ8ContiguousFullU8TileAVX512<Policy, 3>(
                                packed, a_u8_rows + static_cast<size_t>(r) * kb_stride * 32u,
                                dr_rows + static_cast<size_t>(r) * kb_stride,
                                kb_stride, sw_ptr, sw_kb0, dst + r, chunk, zh, kb0, kb1, mode);
                        else if (rem == 2)
                            consumeQ8ContiguousFullU8TileAVX512<Policy, 2>(
                                packed, a_u8_rows + static_cast<size_t>(r) * kb_stride * 32u,
                                dr_rows + static_cast<size_t>(r) * kb_stride,
                                kb_stride, sw_ptr, sw_kb0, dst + r, chunk, zh, kb0, kb1, mode);
                        else if (rem == 1)
                            consumeQ8ContiguousFullU8TileAVX512<Policy, 1>(
                                packed, a_u8_rows + static_cast<size_t>(r) * kb_stride * 32u,
                                dr_rows + static_cast<size_t>(r) * kb_stride,
                                kb_stride, sw_ptr, sw_kb0, dst + r, chunk, zh, kb0, kb1, mode);
                    }
                }
            };
            const int live_cols = num_halves * 32;
            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? 0 : std::min(kt * bpt, k_blocks);
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                if (kb_start >= kb_end)
                {
                    if (kt == 0)
                    {
                        for (int r = 0; r < sr; ++r)
                            std::memset(out_tile[r], 0, static_cast<size_t>(live_cols) * sizeof(float));
                    }
                    else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        const __m512 z = _mm512_setzero_ps();
                        for (int r = 0; r < sr; ++r)
                        {
                            for (int c = 0; c < live_cols; c += 16)
                                _mm512_store_ps(out_tile[r] + c, addOrderedAVX512(_mm512_load_ps(out_tile[r] + c), z));
                        }
                    }
                    continue;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= kKbBlock);
                if (kt == 0 || can_fold_direct)
                {
                    run_span(kb_start, kb_end, out_tile, can_fold_direct);
                }
                else
                {
                    run_span(kb_start, kb_end, part_tile, false);
                    for (int r = 0; r < sr; ++r)
                    {
                        for (int c = 0; c < live_cols; c += 16)
                        {
                            const __m512 a = _mm512_load_ps(out_tile[r] + c);
                            const __m512 b = _mm512_load_ps(part_tile[r] + c);
                            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                _mm512_store_ps(out_tile[r] + c, addOrderedAVX512(a, b));
                            else
                                _mm512_store_ps(out_tile[r] + c, _mm512_add_ps(a, b));
                        }
                    }
                }
            }
        }

        inline void runQ8ContiguousFullChunkU8SubstripAVX512(
            const PreparedMatrixInfo &m,
            const uint8_t *a_u8_rows,
            const float *dr_rows,
            size_t kb_stride,
            const int32_t (*precomp_sw)[64],
            int sr,
            float (*out_tile)[64],
            int chunk,
            int num_halves) noexcept
        {
            const auto &packed = *m.packed;
            if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                runQ8ContiguousFullChunkU8SubstripAVX512Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                    packed, a_u8_rows, dr_rows, kb_stride, precomp_sw, sr, out_tile, chunk, num_halves,
                    m.k_blocks, m.k_tiles, m.k_blocks_per_tile);
            else
                runQ8ContiguousFullChunkU8SubstripAVX512Impl<CPUProjectionNumericalPolicy::BackendNative>(
                    packed, a_u8_rows, dr_rows, kb_stride, precomp_sw, sr, out_tile, chunk, num_halves,
                    m.k_blocks, m.k_tiles, m.k_blocks_per_tile);
        }

        inline void runQ8StripChunkL1AVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[64],
            int chunk,
            int k_blocks,
            int k_tiles,
            int bpt,
            const uint8_t *const *u8_ptrs = nullptr,
            const float *const *scale_ptrs = nullptr) noexcept
        {
            if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                runQ8StripChunkL1AVX512Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                    packed, row_ptrs, u8_ptrs, scale_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt);
            else
                runQ8StripChunkL1AVX512Impl<CPUProjectionNumericalPolicy::BackendNative>(
                    packed, row_ptrs, u8_ptrs, scale_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt);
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

#if LLAMINAR_COMPILED_WITH_AMX
    struct ThreadAMXPrepackScratch
    {
        std::vector<int8_t> a_q8;
        std::vector<float> sa;
        std::vector<float> sf;
        std::vector<float> ssa;
        std::vector<int32_t> s0;
        std::vector<int32_t> s1;

        codebook_panels_amx::PrepackedAMXInputView pack(
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_ptrs,
            const float *const *scale_ptrs,
            int rows,
            int k_blocks,
            bool need_low,
            bool need_sum = true) noexcept
        {
            const int nt = (rows + 15) >> 4;
            const size_t nblk = static_cast<size_t>(nt) * static_cast<size_t>(k_blocks);
            if (a_q8.size() < nblk * 512u) a_q8.resize(nblk * 512u);
            if (sa.size() < nblk * 16u) sa.resize(nblk * 16u);
            if (need_sum)
            {
                if (sf.size() < nblk * 16u) sf.resize(nblk * 16u);
                if (ssa.size() < nblk * 16u) ssa.resize(nblk * 16u);
            }
            if (need_low)
            {
                if (s0.size() < nblk * 16u) s0.resize(nblk * 16u);
                if (s1.size() < nblk * 16u) s1.resize(nblk * 16u);
            }
            codebook_panels_amx::packAMXIndexedRows(
                row_ptrs, low_ptrs, scale_ptrs, rows, k_blocks,
                a_q8.data(), sa.data(),
                need_sum ? sf.data() : nullptr, need_sum ? ssa.data() : nullptr,
                need_low ? s0.data() : nullptr, need_low ? s1.data() : nullptr);
            return codebook_panels_amx::PrepackedAMXInputView{
                a_q8.data(), sa.data(),
                need_sum ? sf.data() : nullptr, need_sum ? ssa.data() : nullptr,
                need_low ? s0.data() : nullptr, need_low ? s1.data() : nullptr,
                rows, k_blocks, 0};
        }
    };
#endif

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
        [[maybe_unused]] ProjectionRowsPurpose purpose,
        [[maybe_unused]] PrefillRowAuxViews aux = {},
        [[maybe_unused]] const codebook_panels_amx::PrepackedAMXInputView *prepacked_a = nullptr) noexcept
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

#if LLAMINAR_COMPILED_WITH_AMX
        // Runtime cache-adaptive 0-ULP AMX-INT8 (TMUL) panel across all 23 NativeQuantised
        // codebooks (including zero-copy Q8_Direct, Q2_0, MXFP4) for both Prefill and MTP.
        if (codebook_panels_amx::canUseCodebookPanelAMX(packed, isa) &&
            strip_rows >= codebook_panels_amx::codebookPanelMinRowsAMX(packed))
        {
            codebook_panels_amx::runCodebookStripChunkPanelAMX(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt,
                aux.low_sum_ptrs, aux.scale_ptrs, cols, prepacked_a);
            (void)bounded;
            return;
        }
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        // Unified zero-spill AVX-512 L1d panel across all 18 non-Q8 codebooks
        // (Q4_K/Q5_K/Q6_K, IQ4_XS/IQ4_NL/Q4_0/Q4_1/Q5_0/Q5_1, IQ3_S/IQ3_XXS/Q3_K,
        // IQ2_S/IQ2_XS/IQ2_XXS/Q2_K, IQ1_S/IQ1_M) for both Prefill and MTP verifier.
        if (isa >= ISALevel::AVX512 && codebook_panels::supportsCodebookPanelAVX512(packed))
        {
            if (strip_rows >= codebook_panels::codebookPanelMinPrefillRowsAVX512(packed))
            {
                codebook_panels::runCodebookStripChunkPanelAVX512(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt,
                    aux.low_sum_ptrs, aux.scale_ptrs);
                (void)bounded;
                return;
            }
        }
#endif

#if defined(__AVX2__)
        // Unified zero-spill 4x16 AVX2 L1d panel across all 23 NativeQuantised codebooks
        // (including zero-copy Q8_0/Q8_1/Q8_K) for both prefill and grouped MTP verifier
        // (M >= 3): reads weights 1.0x from DRAM instead of ceil(M/4) or ceil(M/2) passes.
        // Strictly gated to ISALevel::AVX2 so AVX-512 hosts never fall into 256-bit AVX2.
        if (isa == ISALevel::AVX2 &&
            codebook_panels_avx2::supportsCodebookPanelAVX2(packed) &&
            strip_rows >= codebook_panels_avx2::codebookPanelMinRowsAVX2(packed))
        {
            codebook_panels_avx2::runCodebookStripChunkPanelAVX2(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt,
                aux.low_sum_ptrs, aux.scale_ptrs);
            (void)bounded;
            return;
        }
#endif

#if defined(__AVX2__)
        // Decode-once L1d panel prefill for AVX2-only hosts on multi-bitplane codebooks
        // (Q5_K, Q5_0, IQ3_S) where decode amortization beats register-tiled loops by ~2x.
        // Plain nibble formats (IQ4_XS, Q4_K) stay on direct nibbleSingleScaleRowsAVX2
        // (320-377 GMAC/s on Zen 2 vs 190-280 GMAC/s for L1d panel store/reload).
        if (purpose == ProjectionRowsPurpose::Prefill && strip_rows >= 4 &&
            isa == ISALevel::AVX2)
        {
            const auto panel_fmt = x86_panel::formatFor(packed.encoding, packed.codebook_id);
            const bool avx2_panel_wins =
                (panel_fmt != x86_panel::Format::None) &&
                (panel_fmt != x86_panel::Format::IQ4XS) &&
                (panel_fmt != x86_panel::Format::Q4K);
            if (avx2_panel_wins)
            {
                const int lanes = 8;
                const int strip_w = 8;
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
                if (strip_rows >= 6)
                {
                    runQ8StripChunkL1AVX512(
                        packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, aux.u8_ptrs, aux.scale_ptrs);
                    (void)bounded;
                    return;
                }
                for (; row_offset + 6 <= strip_rows; row_offset += 6)
                    gemm_6row_unsigned_int8_2z(
                        packed, row_ptrs + row_offset, out_buf + row_offset, chunk, k_blocks, k_tiles, bpt);
                const int rem = strip_rows - row_offset;
                if (rem == 5)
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
                else if (rem == 4)
                {
                    if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        gemm_small_rows_unsigned_int8_2z_impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, 4>(
                            packed, row_ptrs + row_offset, out_buf + row_offset, chunk, k_blocks, k_tiles, bpt);
                    else
                        gemm_small_rows_unsigned_int8_2z_impl<CPUProjectionNumericalPolicy::BackendNative, 4>(
                            packed, row_ptrs + row_offset, out_buf + row_offset, chunk, k_blocks, k_tiles, bpt);
                    row_offset += 4;
                }
                else if (rem == 3)
                {
                    gemm_3row_unsigned_int8_4z(
                        packed, row_ptrs + row_offset, out_buf + row_offset, chunk, k_blocks, k_tiles, bpt);
                    row_offset += 3;
                }
                else if (rem == 2)
                {
                    if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        gemm_small_rows_unsigned_int8_2z_impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, 2>(
                            packed, row_ptrs + row_offset, out_buf + row_offset, chunk, k_blocks, k_tiles, bpt);
                    else
                        gemm_small_rows_unsigned_int8_2z_impl<CPUProjectionNumericalPolicy::BackendNative, 2>(
                            packed, row_ptrs + row_offset, out_buf + row_offset, chunk, k_blocks, k_tiles, bpt);
                    row_offset += 2;
                }
                else if (rem == 1)
                {
                    runSingleRowChunkOrderedAVX512(m, row_ptrs[row_offset], out_buf[row_offset], chunk, cols);
                    row_offset += 1;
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
                if (strip_rows >= 3 && packed.codebook_id >= 9 && packed.codebook_id <= 17)
                {
                    multi_scale::avx2_compact::projectCompactMultiScaleStripChunkOrderedAVX2(
                        packed, row_ptrs, strip_rows, out_buf, chunk, 0, k_blocks, k_tiles, bpt);
                    (void)bounded;
                    return;
                }
                const bool is_q5k = (packed.codebook_id == native_quantised_formats::Q5_K.codebook_id);
                if (is_q5k && strip_rows >= 3)
                {
                    projectQ5KStripChunkOrderedAVX2(
                        packed, row_ptrs, strip_rows, out_buf, chunk, 0, k_blocks, k_tiles, bpt);
                    (void)bounded;
                    return;
                }
                int r = 0;
                if (k_tiles <= 1)
                {
                    if (is_q5k)
                    {
                        for (; r + 4 <= strip_rows; r += 4)
                            multi_scale::avx2_compact::dispatchAVX2(packed,
                                std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                                std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                                chunk, 0, k_blocks, false, cols);
                        if (r + 3 <= strip_rows)
                        {
                            multi_scale::avx2_compact::dispatchAVX2(packed,
                                std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                                std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                                chunk, 0, k_blocks, false, cols);
                            r += 3;
                        }
                    }
                    for (; r + 2 <= strip_rows; r += 2)
                        multi_scale::avx2_compact::dispatchAVX2(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1]},
                            std::array{out_buf[r], out_buf[r + 1]},
                            chunk, 0, k_blocks, false, cols);
                    for (; r < strip_rows; ++r)
                        multi_scale::avx2_compact::dispatchAVX2(packed,
                            std::array{row_ptrs[r]}, std::array{out_buf[r]},
                            chunk, 0, k_blocks, false, cols);
                }
                else
                {
                    if (is_q5k)
                    {
                        for (; r + 4 <= strip_rows; r += 4)
                            multi_scale::avx2_compact::dispatchOrderedAVX2<4>(packed,
                                std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                                std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                                chunk, k_blocks, k_tiles, bpt, cols);
                        if (r + 3 <= strip_rows)
                        {
                            multi_scale::avx2_compact::dispatchOrderedAVX2<3>(packed,
                                std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                                std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                                chunk, k_blocks, k_tiles, bpt, cols);
                            r += 3;
                        }
                    }
                    for (; r + 2 <= strip_rows; r += 2)
                        multi_scale::avx2_compact::dispatchOrderedAVX2<2>(packed,
                            std::array{row_ptrs[r], row_ptrs[r + 1]},
                            std::array{out_buf[r], out_buf[r + 1]},
                            chunk, k_blocks, k_tiles, bpt, cols);
                    for (; r < strip_rows; ++r)
                        multi_scale::avx2_compact::dispatchOrderedAVX2<1>(packed,
                            std::array{row_ptrs[r]}, std::array{out_buf[r]},
                            chunk, k_blocks, k_tiles, bpt, cols);
                }
                return;
            }

            // Direct superblock-outer Q4_K / IQ4_XS and single-pass plain nibble (Q4_0, Q4_1, IQ4_NL,
            // MXFP4, Q2_0) multi-row paths: handle M=1..4 in one DRAM pass with in-register ordered folds.
            if (m.is_nibble && packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT)
            {
                int r = 0;
                if (k_tiles <= 1)
                {
                    for (; r + 4 <= strip_rows; r += 4)
                        projectPlainNibbleAVX2<4>(
                            packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                            std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                            chunk, 0, k_blocks, false, m.lut256);
                    if (r + 3 <= strip_rows)
                    {
                        projectPlainNibbleAVX2<3>(
                            packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                            std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                            chunk, 0, k_blocks, false, m.lut256);
                        r += 3;
                    }
                    if (r + 2 <= strip_rows)
                    {
                        projectPlainNibbleAVX2<2>(
                            packed, std::array{row_ptrs[r], row_ptrs[r + 1]},
                            std::array{out_buf[r], out_buf[r + 1]},
                            chunk, 0, k_blocks, false, m.lut256);
                        r += 2;
                    }
                    for (; r < strip_rows; ++r)
                        projectPlainNibbleAVX2<1>(
                            packed, std::array{row_ptrs[r]}, std::array{out_buf[r]},
                            chunk, 0, k_blocks, false, m.lut256);
                }
                else
                {
                    constexpr auto Ord = multi_scale::Reduction::OrderedPartitions;
                    for (; r + 4 <= strip_rows; r += 4)
                        projectPlainNibbleAVX2<4, Ord>(
                            packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                            std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                            chunk, 0, k_blocks, false, m.lut256, k_tiles, bpt);
                    if (r + 3 <= strip_rows)
                    {
                        projectPlainNibbleAVX2<3, Ord>(
                            packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                            std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                            chunk, 0, k_blocks, false, m.lut256, k_tiles, bpt);
                        r += 3;
                    }
                    if (r + 2 <= strip_rows)
                    {
                        projectPlainNibbleAVX2<2, Ord>(
                            packed, std::array{row_ptrs[r], row_ptrs[r + 1]},
                            std::array{out_buf[r], out_buf[r + 1]},
                            chunk, 0, k_blocks, false, m.lut256, k_tiles, bpt);
                        r += 2;
                    }
                    for (; r < strip_rows; ++r)
                        projectPlainNibbleAVX2<1, Ord>(
                            packed, std::array{row_ptrs[r]}, std::array{out_buf[r]},
                            chunk, 0, k_blocks, false, m.lut256, k_tiles, bpt);
                }
                (void)bounded;
                return;
            }
            if (!m.is_nibble && strip_rows >= 3 && packed.usesQ6KNativeDualScale())
            {
                projectQ6KStripChunkOrderedAVX2(packed, row_ptrs, strip_rows, out_buf, chunk, 0, k_blocks, k_tiles, bpt);
                (void)bounded;
                return;
            }
            if (!m.is_nibble && strip_rows >= 2 &&
                packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale)
            {
                projectQ5StripChunkOrderedAVX2(packed, row_ptrs, strip_rows, out_buf, chunk, 0, k_blocks, k_tiles, bpt);
                (void)bounded;
                return;
            }
            if (m.is_nibble &&
                ((packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                  packed.codebook_id == native_quantised_formats::Q4_K.codebook_id && packed.is_asymmetric) ||
                 (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale &&
                  packed.codebook_id == native_quantised_formats::IQ4_XS.codebook_id && !packed.is_asymmetric)))
            {
                const auto dispatch_coded = [&]<int CB>() {
                    int r = 0;
                    if (k_tiles <= 1)
                    {
                        for (; r + 4 <= strip_rows; r += 4)
                            multi_scale::x86::nibbleSingleScaleRowsAVX2<CB, 4>(
                                packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                                std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                                chunk, 0, k_blocks, false, m.lut256);
                        if (r + 3 <= strip_rows)
                        {
                            multi_scale::x86::nibbleSingleScaleRowsAVX2<CB, 3>(
                                packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                                std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                                chunk, 0, k_blocks, false, m.lut256);
                            r += 3;
                        }
                        if (r + 2 <= strip_rows)
                        {
                            multi_scale::x86::nibbleSingleScaleRowsAVX2<CB, 2>(
                                packed, std::array{row_ptrs[r], row_ptrs[r + 1]},
                                std::array{out_buf[r], out_buf[r + 1]},
                                chunk, 0, k_blocks, false, m.lut256);
                            r += 2;
                        }
                        for (; r < strip_rows; ++r)
                            multi_scale::x86::nibbleSingleScaleRowsAVX2<CB, 1>(
                                packed, std::array{row_ptrs[r]}, std::array{out_buf[r]},
                                chunk, 0, k_blocks, false, m.lut256);
                    }
                    else
                    {
                        constexpr auto Ord = multi_scale::Reduction::OrderedPartitions;
                        for (; r + 4 <= strip_rows; r += 4)
                            multi_scale::x86::nibbleSingleScaleRowsAVX2<CB, 4, Ord>(
                                packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                                std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                                chunk, 0, k_blocks, false, m.lut256, k_tiles, bpt);
                        if (r + 3 <= strip_rows)
                        {
                            multi_scale::x86::nibbleSingleScaleRowsAVX2<CB, 3, Ord>(
                                packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                                std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                                chunk, 0, k_blocks, false, m.lut256, k_tiles, bpt);
                            r += 3;
                        }
                        if (r + 2 <= strip_rows)
                        {
                            multi_scale::x86::nibbleSingleScaleRowsAVX2<CB, 2, Ord>(
                                packed, std::array{row_ptrs[r], row_ptrs[r + 1]},
                                std::array{out_buf[r], out_buf[r + 1]},
                                chunk, 0, k_blocks, false, m.lut256, k_tiles, bpt);
                            r += 2;
                        }
                        for (; r < strip_rows; ++r)
                            multi_scale::x86::nibbleSingleScaleRowsAVX2<CB, 1, Ord>(
                                packed, std::array{row_ptrs[r]}, std::array{out_buf[r]},
                                chunk, 0, k_blocks, false, m.lut256, k_tiles, bpt);
                    }
                };
                if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded)
                    dispatch_coded.template operator()<5>();
                else
                    dispatch_coded.template operator()<4>();
                (void)bounded;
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
                    const bool is_q8_0_direct =
                        !packed.is_asymmetric &&
                        packed.usesSignedInt8SingleScale();
                    if (is_q8_0_direct)
                    {
                        alignas(32) float p2[kChunkCols], p3[kChunkCols];
                        for (; r + 4 <= strip_rows; r += 4)
                        {
                            float *d0 = first ? out_buf[r] : p0;
                            float *d1 = first ? out_buf[r + 1] : p1;
                            float *d2 = first ? out_buf[r + 2] : p2;
                            float *d3 = first ? out_buf[r + 3] : p3;
                            projectSignedQ8AVX2<4>(
                                packed,
                                std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                                std::array{d0, d1, d2, d3},
                                chunk, kb_start, kb_end, false);
                            if (!first)
                            {
                                foldOrderedAVX2Partition<false>(out_buf[r], p0, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 2], p2, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 3], p3, false, kChunkCols);
                            }
                        }
                        if (r + 3 <= strip_rows)
                        {
                            float *d0 = first ? out_buf[r] : p0;
                            float *d1 = first ? out_buf[r + 1] : p1;
                            float *d2 = first ? out_buf[r + 2] : p2;
                            projectSignedQ8AVX2<3>(
                                packed,
                                std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                                std::array{d0, d1, d2},
                                chunk, kb_start, kb_end, false);
                            if (!first)
                            {
                                foldOrderedAVX2Partition<false>(out_buf[r], p0, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 2], p2, false, kChunkCols);
                            }
                            r += 3;
                        }
                    }
                    else if (packed.usesQ6KNativeDualScale())
                    {
                        alignas(32) float p2[kChunkCols], p3[kChunkCols];
                        for (; r + 4 <= strip_rows; r += 4)
                        {
                            float *d0 = first ? out_buf[r] : p0;
                            float *d1 = first ? out_buf[r + 1] : p1;
                            float *d2 = first ? out_buf[r + 2] : p2;
                            float *d3 = first ? out_buf[r + 3] : p3;
                            gemmQ6KNativeFourRowsAVX2Chunk(
                                packed, row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3],
                                d0, d1, d2, d3, chunk, kb_start, kb_end, false);
                            if (!first)
                            {
                                foldOrderedAVX2Partition<false>(out_buf[r], p0, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 2], p2, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 3], p3, false, kChunkCols);
                            }
                        }
                        if (r + 3 <= strip_rows)
                        {
                            float *d0 = first ? out_buf[r] : p0;
                            float *d1 = first ? out_buf[r + 1] : p1;
                            float *d2 = first ? out_buf[r + 2] : p2;
                            gemmQ6KNativeThreeRowsAVX2Chunk(
                                packed, row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2],
                                d0, d1, d2, chunk, kb_start, kb_end, false);
                            if (!first)
                            {
                                foldOrderedAVX2Partition<false>(out_buf[r], p0, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 1], p1, false, kChunkCols);
                                foldOrderedAVX2Partition<false>(out_buf[r + 2], p2, false, kChunkCols);
                            }
                            r += 3;
                        }
                    }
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

    /**
     * @brief Compute one 64-column chunk across an arbitrary row count (including >64-row hot experts).
     *
     * On AVX-512 prefill for Q4_K, Q5_K, Q6_K, and Q8_0, processes all @p rows in one
     * panel/L1d pass so weights are unpacked/loaded exactly 1.0x across the full expert band.
     * Falls back to 64-row strips through runStripChunkOrdered for all other codebooks/ISAs.
     */
    inline void runStripChunkOrderedArbitraryRows(
        const PreparedMatrixInfo &m,
        const Q8_1Block *const *row_ptrs,
        int rows,
        float (*out_buf)[kChunkCols],
        int chunk,
        int cols,
        ISALevel isa,
        ProjectionRowsPurpose purpose,
        PrefillRowAuxViews aux = {},
        [[maybe_unused]] const codebook_panels_amx::PrepackedAMXInputView *prepacked_a = nullptr) noexcept
    {
#if LLAMINAR_COMPILED_WITH_AMX
        if (m.packed && codebook_panels_amx::canUseCodebookPanelAMX(*m.packed, isa) &&
            rows >= codebook_panels_amx::codebookPanelMinRowsAMX(*m.packed))
        {
            codebook_panels_amx::runCodebookStripChunkPanelAMX(
                *m.packed, row_ptrs, rows, out_buf, chunk, m.k_blocks, m.k_tiles, m.k_blocks_per_tile,
                aux.low_sum_ptrs, aux.scale_ptrs, cols, prepacked_a);
            return;
        }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (purpose == ProjectionRowsPurpose::Prefill && isa >= ISALevel::AVX512 && rows > kStripMaxRows)
        {
            const auto &packed = *m.packed;
            if (codebook_panels::supportsCodebookPanelAVX512(packed))
            {
                codebook_panels::runCodebookStripChunkPanelAVX512(
                    packed, row_ptrs, rows, out_buf, chunk, m.k_blocks, m.k_tiles, m.k_blocks_per_tile,
                    aux.low_sum_ptrs, aux.scale_ptrs);
                return;
            }
            if (m.is_signed_int8)
            {
                runQ8StripChunkL1AVX512(
                    packed, row_ptrs, rows, out_buf, chunk, m.k_blocks, m.k_tiles, m.k_blocks_per_tile,
                    aux.u8_ptrs, aux.scale_ptrs);
                return;
            }
        }
#endif
#if defined(__AVX2__)
        if (purpose == ProjectionRowsPurpose::Prefill && isa == ISALevel::AVX2 && rows > kStripMaxRows)
        {
            const auto &packed = *m.packed;
            if (codebook_panels_avx2::supportsCodebookPanelAVX2(packed))
            {
                codebook_panels_avx2::runCodebookStripChunkPanelAVX2(
                    packed, row_ptrs, rows, out_buf, chunk, m.k_blocks, m.k_tiles, m.k_blocks_per_tile,
                    aux.low_sum_ptrs, aux.scale_ptrs);
                return;
            }
        }
#endif
        for (int off = 0; off < rows; off += kStripMaxRows)
        {
            const int sr = std::min(kStripMaxRows, rows - off);
            const PrefillRowAuxViews slice_aux{
                .low_sum_ptrs = aux.low_sum_ptrs ? (aux.low_sum_ptrs + off) : nullptr,
                .scale_ptrs = aux.scale_ptrs ? (aux.scale_ptrs + off) : nullptr,
                .u8_ptrs = aux.u8_ptrs ? (aux.u8_ptrs + off) : nullptr,
            };
            runStripChunkOrdered(
                m, row_ptrs + off, sr, out_buf + off, chunk, cols, isa, purpose, slice_aux);
        }
    }

    inline void quantizeSwiGLUChunkToQ8(
        const float *gate_vals,
        const float *up_vals,
        Q8_1Block *dst_q8,
        int cols,
        CPUProjectionNumericalPolicy policy,
        ISALevel isa,
        float swiglu_limit,
        [[maybe_unused]] int16_t *dst_low_sums = nullptr,
        [[maybe_unused]] float *dst_scales = nullptr,
        [[maybe_unused]] uint8_t *dst_u8 = nullptr) noexcept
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
            if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            {
                // Inlined zero-vzeroupper AVX-512 two-block Q8_1 quantizer (exact match to
                // cpu::gpu_aligned_expert_q8::quantizeTwoBlocks), publishing low_sums / FP32
                // scales / u8 (^0x80) directly from live registers without reloading qs.
                const __m512 v0 = _mm512_loadu_ps(swiglu_vals + 0);
                const __m512 v1 = _mm512_loadu_ps(swiglu_vals + 16);
                const __m512 v2 = _mm512_loadu_ps(swiglu_vals + 32);
                const __m512 v3 = _mm512_loadu_ps(swiglu_vals + 48);

                const float max0 = _mm512_reduce_max_ps(
                    _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1)));
                const float max1 = _mm512_reduce_max_ps(
                    _mm512_max_ps(_mm512_abs_ps(v2), _mm512_abs_ps(v3)));

                uint32_t mb0 = 0, mb1 = 0;
                std::memcpy(&mb0, &max0, sizeof(mb0));
                std::memcpy(&mb1, &max1, sizeof(mb1));
                const float raw0 = ((mb0 & 0x7fffffffu) != 0u)
                    ? (max0 * MoEProjectionNumericalContract::q8_scale_multiplier)
                    : 1.0f;
                const float raw1 = ((mb1 & 0x7fffffffu) != 0u)
                    ? (max1 * MoEProjectionNumericalContract::q8_scale_multiplier)
                    : 1.0f;

                const __m128 raw_pair = _mm_set_ps(1.0f, 1.0f, raw1, raw0);
                const __m128 clamped_pair = _mm_min_ps(
                    _mm_max_ps(raw_pair, _mm_set1_ps(0x1p-24f)),
                    _mm_set1_ps(65504.0f));
                const uint32_t d_packed = static_cast<uint32_t>(_mm_cvtsi128_si32(
                    _mm_cvtps_ph(clamped_pair, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                const uint16_t d0 = static_cast<uint16_t>(d_packed & 0xffffu);
                const uint16_t d1 = static_cast<uint16_t>(d_packed >> 16u);

                const __m512 vmin = _mm512_set1_ps(-127.0f);
                const __m512 vmax = _mm512_set1_ps(127.0f);
                const __m512 vinv0 = _mm512_set1_ps(cpu::prepared_half_reciprocal::reciprocal(d0));
                const __m512 vinv1 = _mm512_set1_ps(cpu::prepared_half_reciprocal::reciprocal(d1));

                const __m512i q0 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                    _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v0, vinv0))),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                const __m512i q1 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                    _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v1, vinv0))),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                const __m512i q2 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                    _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v2, vinv1))),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                const __m512i q3 = _mm512_cvttps_epi32(_mm512_roundscale_ps(
                    _mm512_max_ps(vmin, _mm512_min_ps(vmax, _mm512_mul_ps(v3, vinv1))),
                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

                const __m128i b0 = _mm512_cvtepi32_epi8(q0);
                const __m128i b1 = _mm512_cvtepi32_epi8(q1);
                const __m128i b2 = _mm512_cvtepi32_epi8(q2);
                const __m128i b3 = _mm512_cvtepi32_epi8(q3);

                dst_q8[0].d = d0;
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_q8[0].qs), b0);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_q8[0].qs + 16), b1);

                dst_q8[1].d = d1;
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_q8[1].qs), b2);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_q8[1].qs + 16), b3);

                if (dst_low_sums)
                {
                    const int low0 = _mm512_reduce_add_epi32(q0);
                    const int hi0 = _mm512_reduce_add_epi32(q1);
                    const int low1 = _mm512_reduce_add_epi32(q2);
                    const int hi1 = _mm512_reduce_add_epi32(q3);
                    dst_q8[0].sum_qs = static_cast<int16_t>(low0 + hi0);
                    dst_q8[1].sum_qs = static_cast<int16_t>(low1 + hi1);
                    dst_low_sums[0] = static_cast<int16_t>(low0);
                    dst_low_sums[1] = static_cast<int16_t>(low1);
                }
                else
                {
                    dst_q8[0].sum_qs = static_cast<int16_t>(_mm512_reduce_add_epi32(_mm512_add_epi32(q0, q1)));
                    dst_q8[1].sum_qs = static_cast<int16_t>(_mm512_reduce_add_epi32(_mm512_add_epi32(q2, q3)));
                }
                if (dst_scales)
                {
                    const __m128 dr_pair = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_packed)));
                    dst_scales[0] = _mm_cvtss_f32(dr_pair);
                    dst_scales[1] = _mm_cvtss_f32(_mm_shuffle_ps(dr_pair, dr_pair, 1));
                }
                if (dst_u8)
                {
                    const __m128i sign8 = _mm_set1_epi8(static_cast<char>(-128));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_u8 + 0), _mm_xor_si128(b0, sign8));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_u8 + 16), _mm_xor_si128(b1, sign8));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_u8 + 32), _mm_xor_si128(b2, sign8));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_u8 + 48), _mm_xor_si128(b3, sign8));
                }
                return;
            }
            simd::quantize_two_blocks_avx512(swiglu_vals, dst_q8[0], dst_q8[1]);
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
            if (dst_low_sums)
            {
                dst_low_sums[0] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(dst_q8[0]));
                dst_low_sums[1] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(dst_q8[1]));
            }
#endif
            if (dst_scales)
            {
                dst_scales[0] = nativeQuantisedFP16ScaleToFP32(dst_q8[0].d);
                dst_scales[1] = nativeQuantisedFP16ScaleToFP32(dst_q8[1].d);
            }
            if (dst_u8)
            {
                const __m256i sign8_256 = _mm256_set1_epi8(static_cast<char>(-128));
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(dst_u8 + 0),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst_q8[0].qs)), sign8_256));
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(dst_u8 + 32),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst_q8[1].qs)), sign8_256));
            }
            return;
        }
#endif
#if defined(__AVX2__)
        if (cols == 64 && isa == ISALevel::AVX2)
        {
            if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            {
                // Exact in-register AVX2 two-block Q8_1 quantizer (0-ULP match to
                // cpu::gpu_aligned_expert_q8::quantizeBlock), publishing low_sums / FP32
                // scales / u8 (^0x80) directly from live registers without reloading qs.
                const __m256 sign_mask = _mm256_set1_ps(-0.0f);
                const __m256 v0 = _mm256_loadu_ps(swiglu_vals + 0);
                const __m256 v1 = _mm256_loadu_ps(swiglu_vals + 8);
                const __m256 v2 = _mm256_loadu_ps(swiglu_vals + 16);
                const __m256 v3 = _mm256_loadu_ps(swiglu_vals + 24);
                const __m256 v4 = _mm256_loadu_ps(swiglu_vals + 32);
                const __m256 v5 = _mm256_loadu_ps(swiglu_vals + 40);
                const __m256 v6 = _mm256_loadu_ps(swiglu_vals + 48);
                const __m256 v7 = _mm256_loadu_ps(swiglu_vals + 56);

                auto hmax_abs = [&](__m256 a, __m256 b, __m256 c, __m256 d) noexcept -> float {
                    const __m256 m = _mm256_max_ps(
                        _mm256_max_ps(_mm256_andnot_ps(sign_mask, a), _mm256_andnot_ps(sign_mask, b)),
                        _mm256_max_ps(_mm256_andnot_ps(sign_mask, c), _mm256_andnot_ps(sign_mask, d)));
                    __m128 r = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
                    r = _mm_max_ps(r, _mm_movehl_ps(r, r));
                    r = _mm_max_ss(r, _mm_shuffle_ps(r, r, 0x55));
                    return _mm_cvtss_f32(r);
                };
                const float max0 = hmax_abs(v0, v1, v2, v3);
                const float max1 = hmax_abs(v4, v5, v6, v7);

                uint32_t mb0 = 0, mb1 = 0;
                std::memcpy(&mb0, &max0, sizeof(mb0));
                std::memcpy(&mb1, &max1, sizeof(mb1));
                const float raw0 = ((mb0 & 0x7fffffffu) != 0u)
                    ? (max0 * MoEProjectionNumericalContract::q8_scale_multiplier)
                    : 1.0f;
                const float raw1 = ((mb1 & 0x7fffffffu) != 0u)
                    ? (max1 * MoEProjectionNumericalContract::q8_scale_multiplier)
                    : 1.0f;

                const __m128 raw_pair = _mm_set_ps(1.0f, 1.0f, raw1, raw0);
                const __m128 clamped_pair = _mm_min_ps(
                    _mm_max_ps(raw_pair, _mm_set1_ps(0x1p-24f)),
                    _mm_set1_ps(65504.0f));
                const uint32_t d_packed = static_cast<uint32_t>(_mm_cvtsi128_si32(
                    _mm_cvtps_ph(clamped_pair, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                const uint16_t d0 = static_cast<uint16_t>(d_packed & 0xffffu);
                const uint16_t d1 = static_cast<uint16_t>(d_packed >> 16u);

                const __m256 vmin = _mm256_set1_ps(-127.0f);
                const __m256 vmax = _mm256_set1_ps(127.0f);
                const __m256 vinv0 = _mm256_set1_ps(cpu::prepared_half_reciprocal::reciprocal(d0));
                const __m256 vinv1 = _mm256_set1_ps(cpu::prepared_half_reciprocal::reciprocal(d1));
                const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

                auto qvec = [&](__m256 v, __m256 vinv) noexcept -> __m256i {
                    return _mm256_cvttps_epi32(_mm256_round_ps(
                        _mm256_max_ps(vmin, _mm256_min_ps(vmax, _mm256_mul_ps(v, vinv))),
                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                };
                auto hsum8 = [](__m256i x) noexcept -> int {
                    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
                    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
                    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(0, 0, 0, 1)));
                    return _mm_cvtsi128_si32(s);
                };

                const __m256i q0 = qvec(v0, vinv0), q1 = qvec(v1, vinv0), q2 = qvec(v2, vinv0), q3 = qvec(v3, vinv0);
                const __m256i p0 = _mm256_permutevar8x32_epi32(
                    _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3)), perm);
                dst_q8[0].d = d0;
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_q8[0].qs), p0);

                const __m256i q4 = qvec(v4, vinv1), q5 = qvec(v5, vinv1), q6 = qvec(v6, vinv1), q7 = qvec(v7, vinv1);
                const __m256i p1 = _mm256_permutevar8x32_epi32(
                    _mm256_packs_epi16(_mm256_packs_epi32(q4, q5), _mm256_packs_epi32(q6, q7)), perm);
                dst_q8[1].d = d1;
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_q8[1].qs), p1);

                const __m256i lo_v0 = _mm256_add_epi32(q0, q1);
                const __m256i hi_v0 = _mm256_add_epi32(q2, q3);
                const __m256i lo_v1 = _mm256_add_epi32(q4, q5);
                const __m256i hi_v1 = _mm256_add_epi32(q6, q7);
                if (dst_low_sums)
                {
                    const int low0 = hsum8(lo_v0);
                    const int hi0 = hsum8(hi_v0);
                    const int low1 = hsum8(lo_v1);
                    const int hi1 = hsum8(hi_v1);
                    dst_q8[0].sum_qs = static_cast<int16_t>(low0 + hi0);
                    dst_q8[1].sum_qs = static_cast<int16_t>(low1 + hi1);
                    dst_low_sums[0] = static_cast<int16_t>(low0);
                    dst_low_sums[1] = static_cast<int16_t>(low1);
                }
                else
                {
                    dst_q8[0].sum_qs = static_cast<int16_t>(hsum8(_mm256_add_epi32(lo_v0, hi_v0)));
                    dst_q8[1].sum_qs = static_cast<int16_t>(hsum8(_mm256_add_epi32(lo_v1, hi_v1)));
                }
                if (dst_scales)
                {
                    const __m128 dr_pair = _mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(d_packed)));
                    dst_scales[0] = _mm_cvtss_f32(dr_pair);
                    dst_scales[1] = _mm_cvtss_f32(_mm_shuffle_ps(dr_pair, dr_pair, 1));
                }
                if (dst_u8)
                {
                    const __m256i sign8 = _mm256_set1_epi8(static_cast<char>(-128));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_u8 + 0), _mm256_xor_si256(p0, sign8));
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_u8 + 32), _mm256_xor_si256(p1, sign8));
                }
                return;
            }
            quantizeTwoActivationBlocks(swiglu_vals, dst_q8[0], dst_q8[1], policy);
            if (dst_low_sums)
            {
                dst_low_sums[0] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(dst_q8[0]));
                dst_low_sums[1] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(dst_q8[1]));
            }
            if (dst_scales)
            {
                dst_scales[0] = nativeQuantisedFP16ScaleToFP32(dst_q8[0].d);
                dst_scales[1] = nativeQuantisedFP16ScaleToFP32(dst_q8[1].d);
            }
            if (dst_u8)
            {
                const __m256i sign8 = _mm256_set1_epi8(static_cast<char>(-128));
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(dst_u8 + 0),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst_q8[0].qs)), sign8));
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(dst_u8 + 32),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst_q8[1].qs)), sign8));
            }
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
            quantizeActivationBlock(swiglu_vals + off, dst_q8[b], valid, policy);
#if defined(__AVX2__)
            if (dst_low_sums)
                dst_low_sums[b] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(dst_q8[b]));
#endif
            if (dst_scales)
                dst_scales[b] = nativeQuantisedFP16ScaleToFP32(dst_q8[b].d);
            if (dst_u8)
            {
                uint8_t *dst_blk = dst_u8 + static_cast<size_t>(b) * 32u;
                for (int i = 0; i < 32; ++i)
                    dst_blk[i] = static_cast<uint8_t>(static_cast<uint8_t>(dst_q8[b].qs[i]) ^ 0x80u);
            }
        }
    }

#if defined(__AVX2__)
    inline bool matrixNeedsPrefillScaleAuxX86(const PreparedMatrixInfo &info, ISALevel isa) noexcept
    {
        if (!info.packed)
            return false;
#if LLAMINAR_COMPILED_WITH_AMX
        if (codebook_panels_amx::canUseCodebookPanelAMX(*info.packed, isa))
            return true;
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
            return info.is_signed_int8 || codebook_panels::supportsCodebookPanelAVX512(*info.packed);
#endif
        if (isa >= ISALevel::AVX2)
            return codebook_panels_avx2::supportsCodebookPanelAVX2(*info.packed);
        return false;
    }

    inline bool matrixNeedsPrefillLowSumAuxX86(const PreparedMatrixInfo &info, ISALevel isa) noexcept
    {
        if (!info.packed)
            return false;
#if LLAMINAR_COMPILED_WITH_AMX
        if (codebook_panels_amx::canUseCodebookPanelAMX(*info.packed, isa))
            return codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*info.packed);
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
            return codebook_panels::codebookPanelNeedsLowHalfSumAVX512(*info.packed);
#endif
        if (isa >= ISALevel::AVX2)
            return codebook_panels_avx2::codebookPanelNeedsLowHalfSumAVX2(*info.packed);
        return false;
    }

    inline bool matrixNeedsPrefillU8AuxX86(const PreparedMatrixInfo &info, ISALevel isa) noexcept
    {
        if (!info.packed || !info.is_signed_int8)
            return false;
#if LLAMINAR_COMPILED_WITH_AMX
        if (codebook_panels_amx::canUseCodebookPanelAMX(*info.packed, isa))
            return false;
#endif
        return isa >= ISALevel::AVX512;
    }

    inline void populateRouterAuxRowX86(
        const Q8_1Block *src,
        int k_blocks,
        int16_t *dst_low,
        float *dst_scale,
        uint8_t *dst_u8) noexcept
    {
        const __m256i sign8 = _mm256_set1_epi8(static_cast<char>(-128));
        for (int kb = 0; kb < k_blocks; ++kb)
        {
            const Q8_1Block &blk = src[kb];
            if (dst_low)
                dst_low[kb] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(blk));
            if (dst_scale)
                dst_scale[kb] = nativeQuantisedFP16ScaleToFP32(blk.d);
            if (dst_u8)
            {
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i *>(dst_u8 + static_cast<size_t>(kb) * 32u),
                    _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk.qs)), sign8));
            }
        }
    }
#endif

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    inline bool matrixNeedsPrefillScaleAux(const PreparedMatrixInfo &info) noexcept
    {
        return matrixNeedsPrefillScaleAuxX86(info, ISALevel::AVX512);
    }

    inline bool matrixNeedsPrefillLowSumAux(const PreparedMatrixInfo &info) noexcept
    {
        return matrixNeedsPrefillLowSumAuxX86(info, ISALevel::AVX512);
    }

    inline void populateRouterAuxRowAVX512(
        const Q8_1Block *src,
        int k_blocks,
        int16_t *dst_low,
        float *dst_scale,
        uint8_t *dst_u8) noexcept
    {
        populateRouterAuxRowX86(src, k_blocks, dst_low, dst_scale, dst_u8);
    }

    __attribute__((noinline)) void runSharedQ8GateUpBandU8AVX512(
        const PreparedMatrixInfo &g_info,
        const PreparedMatrixInfo &u_info,
        const uint8_t *router_u8,
        const float *router_scales,
        size_t router_kb_stride,
        Q8_1Block *activation_q8,
        uint8_t *act_u8,
        float *act_scales,
        size_t act_kb_stride,
        int rb,
        int br,
        int chunk,
        int cols,
        CPUProjectionNumericalPolicy swiglu_policy,
        ISALevel isa,
        float swiglu_limit) noexcept
    {
        constexpr int kSub = 48;
        constexpr int kKbBlock = 64;
        const int num_halves = (cols > 32) ? 2 : 1;
        alignas(64) int32_t g_sw[kKbBlock][64];
        alignas(64) int32_t u_sw[kKbBlock][64];
        const int32_t (*g_precomp)[64] = nullptr;
        const int32_t (*u_precomp)[64] = nullptr;
        if (g_info.k_blocks <= kKbBlock)
        {
            computeQ8ChunkSumW128AVX512(*g_info.packed, chunk, 0, g_info.k_blocks, g_sw);
            g_precomp = g_sw;
        }
        if (u_info.k_blocks <= kKbBlock)
        {
            computeQ8ChunkSumW128AVX512(*u_info.packed, chunk, 0, u_info.k_blocks, u_sw);
            u_precomp = u_sw;
        }
        alignas(64) float g_tile[kSub][64];
        alignas(64) float u_tile[kSub][64];
        const int q8_chunk_offset = chunk * 2;
        for (int sub = 0; sub < br; sub += kSub)
        {
            const int sr = std::min(kSub, br - sub);
            const size_t row_off = static_cast<size_t>(rb + sub);
            const uint8_t *const a_u8_sub = router_u8 + row_off * router_kb_stride * 32u;
            const float *const dr_sub = router_scales + row_off * router_kb_stride;
            runQ8ContiguousFullChunkU8SubstripAVX512(
                g_info, a_u8_sub, dr_sub, router_kb_stride, g_precomp, sr, g_tile, chunk, num_halves);
            runQ8ContiguousFullChunkU8SubstripAVX512(
                u_info, a_u8_sub, dr_sub, router_kb_stride, u_precomp, sr, u_tile, chunk, num_halves);
            for (int r = 0; r < sr; ++r)
            {
                const size_t act_off =
                    static_cast<size_t>(rb + sub + r) * act_kb_stride + static_cast<size_t>(q8_chunk_offset);
                quantizeSwiGLUChunkToQ8(
                    g_tile[r], u_tile[r], activation_q8 + act_off, cols, swiglu_policy, isa, swiglu_limit,
                    nullptr, act_scales + act_off, act_u8 + act_off * 32u);
            }
        }
    }

    __attribute__((noinline)) void runSharedQ8DownBandU8AVX512(
        const PreparedMatrixInfo &d_info,
        const CPUNativeQuantisedGemmKernel::BatchedPrequantizedProjectionDesc &d_desc,
        const uint8_t *act_u8,
        const float *act_scales,
        size_t act_kb_stride,
        int rb,
        int br,
        int chunk,
        int cols) noexcept
    {
        constexpr int kSub = 48;
        constexpr int kKbBlock = 64;
        const int num_halves = (cols > 32) ? 2 : 1;
        alignas(64) int32_t d_sw[kKbBlock][64];
        const int32_t (*d_precomp)[64] = nullptr;
        if (d_info.k_blocks <= kKbBlock)
        {
            computeQ8ChunkSumW128AVX512(*d_info.packed, chunk, 0, d_info.k_blocks, d_sw);
            d_precomp = d_sw;
        }
        alignas(64) float o_tile[kSub][64];
        const int col_off = chunk * 64;
        for (int sub = 0; sub < br; sub += kSub)
        {
            const int sr = std::min(kSub, br - sub);
            const size_t row_off = static_cast<size_t>(rb + sub);
            const uint8_t *const a_u8_sub = act_u8 + row_off * act_kb_stride * 32u;
            const float *const dr_sub = act_scales + row_off * act_kb_stride;
            runQ8ContiguousFullChunkU8SubstripAVX512(
                d_info, a_u8_sub, dr_sub, act_kb_stride, d_precomp, sr, o_tile, chunk, num_halves);
            if (cols == 64)
            {
                for (int r = 0; r < sr; ++r)
                {
                    float *dst = d_desc.output_rows.rowAddress(
                        d_desc.output, d_desc.ldc, static_cast<size_t>(rb + sub + r)) + col_off;
                    _mm512_storeu_ps(dst + 0, _mm512_load_ps(o_tile[r] + 0));
                    _mm512_storeu_ps(dst + 16, _mm512_load_ps(o_tile[r] + 16));
                    _mm512_storeu_ps(dst + 32, _mm512_load_ps(o_tile[r] + 32));
                    _mm512_storeu_ps(dst + 48, _mm512_load_ps(o_tile[r] + 48));
                }
            }
            else
            {
                for (int r = 0; r < sr; ++r)
                {
                    float *dst = d_desc.output_rows.rowAddress(
                        d_desc.output, d_desc.ldc, static_cast<size_t>(rb + sub + r)) + col_off;
                    std::memcpy(dst, o_tile[r], static_cast<size_t>(cols) * sizeof(float));
                }
            }
        }
    }
#endif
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
    thread_local std::vector<HybridPhase2Task> hybrid_phase2_tasks;
#if defined(__AVX2__)
    thread_local std::vector<int16_t> router_low_half_sums;
    thread_local std::vector<int16_t> act_low_half_sums;
    thread_local std::vector<float> router_scales_buf;
    thread_local std::vector<float> act_scales_buf;
    thread_local std::vector<uint8_t> router_u8_buf;
    thread_local std::vector<uint8_t> act_u8_buf;
#endif
    const bool can_use_team_aux = !omp_in_parallel();

    gate_info.resize(num_experts);
    up_info.resize(num_experts);
    down_info.resize(num_experts);
    expert_begins.resize(num_experts);

    constexpr int kHotExpertRowThreshold = 48;
    const bool all_prefill_purpose = std::all_of(
        down_descriptors.begin(), down_descriptors.end(),
        [](const auto &d) { return d.purpose == ProjectionRowsPurpose::Prefill; });
    size_t hot_expert_count = 0;
    int max_hot_rows = 0;
    size_t total_strip_tasks = 0;
    for (size_t e = 0; e < num_experts; ++e)
    {
        const int rows = down_descriptors[e].rows;
        total_strip_tasks += static_cast<size_t>((rows + kStripMaxRows - 1) / kStripMaxRows);
        if (rows > kHotExpertRowThreshold)
        {
            ++hot_expert_count;
            max_hot_rows = std::max(max_hot_rows, rows);
        }
    }

    // Hybrid Zipf hot/cold single-OMP prefill schedule:
    // - Hot experts (rows > 48) split by output chunk across ALL their rows so weights
    //   are loaded/unpacked 1.0x instead of 14x from DRAM (with row-band splitting only
    //   when hot_experts * chunks under-saturates workers, e.g. SharedExpertFFN num_experts=1).
    // - Cold/medium experts (rows <= 48) run whole-expert single-pass in the same post-barrier
    //   nowait loop as Hot Down (LPT-sorted together so tiny experts fill every trailing gap).
    const bool use_hybrid_zipf_prefill =
        all_prefill_purpose && workers > 1 && route_rows > 64 && hot_expert_count > 0;

    const bool one_row_per_expert = route_rows == static_cast<int>(num_experts) &&
        num_experts <= StandaloneMoEOneRowPlan::kMaxRoutes &&
        (hidden_width % 64) == 0 && (intermediate % 64) == 0 &&
        activation_blocks_per_row == intermediate / static_cast<int>(Q8_1Block::BLOCK_SIZE) &&
        supportsStandaloneMoEOneRowInTeam(hidden_width, intermediate, num_experts);
    int largest_expert_rows = 0;
    for (const auto &d : down_descriptors)
        largest_expert_rows = std::max(largest_expert_rows, d.rows);
    const auto schedule = use_hybrid_zipf_prefill
        ? GroupedExpertSchedule::HotColumns
        : chooseGroupedExpertSchedule(total_strip_tasks, num_experts, route_rows, largest_expert_rows,
              intermediate, workers, one_row_per_expert);

    std::array<TileConfigCacheEntry, 16> tile_cache{};
    size_t tile_cache_count = 0;
    const int whole_expert_rows = schedule == GroupedExpertSchedule::WholeExperts
        ? wholeExpertStripRows(down_descriptors, workers, isa) : 0;

    if (schedule == GroupedExpertSchedule::HotColumns)
    {
        // Fast path for single-expert contiguous Q8_0 prefill (e.g. SharedExpertFFN: M=437,
        // intermediate=256, hidden=2048): 32-col half-chunks achieve exact 2.0-wave Gate/Up
        // saturation (8 half-chunks x 7 bands = 56 tasks on 28 cores) using the zero-spill
        // 6-row contiguous AVX-512 kernel with zero row_ptrs indirection and zero output memcpy.
        bool handled_single_q8_shared = false;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (num_experts == 1u && isa >= ISALevel::AVX512 &&
            down_descriptors[0].input_q8 == activation_q8)
        {
            gate_info[0] = prepareMatrixInfoCached(
                gate_up_descriptors[0].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            up_info[0] = prepareMatrixInfoCached(
                gate_up_descriptors[1].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            down_info[0] = prepareMatrixInfoCached(
                down_descriptors[0].kernel->packed_, hidden_width, intermediate, workers, cache, tile_cache, tile_cache_count);
            const bool all_q8_shared =
                matrixNeedsPrefillU8AuxX86(gate_info[0], isa) &&
                matrixNeedsPrefillU8AuxX86(up_info[0], isa) &&
                matrixNeedsPrefillU8AuxX86(down_info[0], isa);
            const bool all_native_panel_shared =
                !all_q8_shared && can_use_team_aux &&
                matrixNeedsPrefillScaleAuxX86(gate_info[0], isa) &&
                matrixNeedsPrefillScaleAuxX86(up_info[0], isa) &&
                matrixNeedsPrefillScaleAuxX86(down_info[0], isa);
            if (all_q8_shared || all_native_panel_shared)
            {
                bool identity_rows = true;
                for (int r = 0; r < route_rows; ++r)
                {
                    if (router_row_indices[static_cast<size_t>(r)] != r)
                    {
                        identity_rows = false;
                        break;
                    }
                }
                if (identity_rows && all_native_panel_shared)
                {
                    const int gate_fc = (intermediate + 63) / 64;
                    const int down_fc = (hidden_width + 63) / 64;
                    if (activation_blocks_per_row >= (intermediate + 31) / 32 &&
                        down_info[0].k_blocks == (intermediate + 31) / 32)
                    {
                        const PreparedMatrixInfo g_info = gate_info[0];
                        const PreparedMatrixInfo u_info = up_info[0];
                        const PreparedMatrixInfo d_info = down_info[0];
                        const BatchedPrequantizedProjectionDesc d_desc = down_descriptors[0];

                        const bool need_r_low =
                            matrixNeedsPrefillLowSumAuxX86(g_info, isa) ||
                            matrixNeedsPrefillLowSumAuxX86(u_info, isa);
                        const bool need_a_low = matrixNeedsPrefillLowSumAuxX86(d_info, isa);
                        const bool need_r_u8 =
                            matrixNeedsPrefillU8AuxX86(g_info, isa) ||
                            matrixNeedsPrefillU8AuxX86(u_info, isa);
                        const bool need_a_u8 = matrixNeedsPrefillU8AuxX86(d_info, isa);

                        const size_t r_need = static_cast<size_t>(route_rows) * static_cast<size_t>(router_q8_blocks_per_row);
                        const size_t a_need = static_cast<size_t>(route_rows) * static_cast<size_t>(activation_blocks_per_row);
                        if (router_scales_buf.size() < r_need) router_scales_buf.resize(r_need);
                        if (act_scales_buf.size() < a_need) act_scales_buf.resize(a_need);
                        if (need_r_low && router_low_half_sums.size() < r_need) router_low_half_sums.resize(r_need);
                        if (need_a_low && act_low_half_sums.size() < a_need) act_low_half_sums.resize(a_need);
                        if (need_r_u8 && router_u8_buf.size() < r_need * 32u) router_u8_buf.resize(r_need * 32u);
                        if (need_a_u8 && act_u8_buf.size() < a_need * 32u) act_u8_buf.resize(a_need * 32u);

                        float *const r_scales_ptr = router_scales_buf.data();
                        float *const a_scales_ptr = act_scales_buf.data();
                        int16_t *const r_low_ptr = need_r_low ? router_low_half_sums.data() : nullptr;
                        int16_t *const a_low_ptr = need_a_low ? act_low_half_sums.data() : nullptr;
                        uint8_t *const r_u8_ptr = need_r_u8 ? router_u8_buf.data() : nullptr;
                        uint8_t *const a_u8_ptr = need_a_u8 ? act_u8_buf.data() : nullptr;

                        int gu_bands = (gate_fc >= workers * 2)
                            ? 1
                            : std::clamp((workers * 2 + gate_fc - 1) / gate_fc, 1, std::max(1, route_rows / 24));
                        int dn_bands = (down_fc >= workers * 2)
                            ? 1
                            : std::clamp((workers * 2 + down_fc - 1) / down_fc, 1, std::max(1, route_rows / 48));

#if LLAMINAR_COMPILED_WITH_AMX
                        const bool use_amx_g = g_info.packed &&
                            codebook_panels_amx::canUseCodebookPanelAMX(*g_info.packed, isa) &&
                            g_info.k_blocks == router_q8_blocks_per_row;
                        const bool use_amx_u = u_info.packed &&
                            codebook_panels_amx::canUseCodebookPanelAMX(*u_info.packed, isa) &&
                            u_info.k_blocks == router_q8_blocks_per_row;
                        const bool use_amx_d = d_info.packed &&
                            codebook_panels_amx::canUseCodebookPanelAMX(*d_info.packed, isa);
                        const bool use_amx_gu = use_amx_g && use_amx_u &&
                            route_rows >= std::max(
                                codebook_panels_amx::codebookPanelMinRowsAMX(*g_info.packed),
                                codebook_panels_amx::codebookPanelMinRowsAMX(*u_info.packed));
                        const bool use_amx_dn = use_amx_d &&
                            route_rows >= codebook_panels_amx::codebookPanelMinRowsAMX(*d_info.packed);
                        const int amx_num_tiles = (route_rows + 15) >> 4;
                        if (use_amx_gu)
                            gu_bands = std::min(gu_bands, std::max(1, amx_num_tiles));
                        if (use_amx_dn)
                            dn_bands = std::min(dn_bands, std::max(1, amx_num_tiles));

                        int8_t *r_amx_a_ptr = nullptr;
                        float *r_amx_sa_ptr = nullptr;
                        float *r_amx_sf_ptr = nullptr;
                        float *r_amx_ssa_ptr = nullptr;
                        int32_t *r_amx_s0_ptr = nullptr;
                        int32_t *r_amx_s1_ptr = nullptr;
                        if (use_amx_gu)
                        {
                            thread_local std::vector<int8_t> sp_r_amx_a;
                            thread_local std::vector<float> sp_r_amx_sa;
                            thread_local std::vector<float> sp_r_amx_sf;
                            thread_local std::vector<float> sp_r_amx_ssa;
                            thread_local std::vector<int32_t> sp_r_amx_s0;
                            thread_local std::vector<int32_t> sp_r_amx_s1;
                            const bool need_r_sum =
                                codebook_panels_amx::codebookPanelNeedsSumAMX(*g_info.packed) ||
                                codebook_panels_amx::codebookPanelNeedsSumAMX(*u_info.packed);
                            const size_t r_tblocks =
                                static_cast<size_t>(amx_num_tiles) * static_cast<size_t>(router_q8_blocks_per_row);
                            if (sp_r_amx_a.size() < r_tblocks * 512u) sp_r_amx_a.resize(r_tblocks * 512u);
                            if (sp_r_amx_sa.size() < r_tblocks * 16u) sp_r_amx_sa.resize(r_tblocks * 16u);
                            r_amx_a_ptr = sp_r_amx_a.data();
                            r_amx_sa_ptr = sp_r_amx_sa.data();
                            if (need_r_sum)
                            {
                                if (sp_r_amx_sf.size() < r_tblocks * 16u) sp_r_amx_sf.resize(r_tblocks * 16u);
                                if (sp_r_amx_ssa.size() < r_tblocks * 16u) sp_r_amx_ssa.resize(r_tblocks * 16u);
                                r_amx_sf_ptr = sp_r_amx_sf.data();
                                r_amx_ssa_ptr = sp_r_amx_ssa.data();
                            }
                            if (need_r_low)
                            {
                                if (sp_r_amx_s0.size() < r_tblocks * 16u) sp_r_amx_s0.resize(r_tblocks * 16u);
                                if (sp_r_amx_s1.size() < r_tblocks * 16u) sp_r_amx_s1.resize(r_tblocks * 16u);
                                r_amx_s0_ptr = sp_r_amx_s0.data();
                                r_amx_s1_ptr = sp_r_amx_s1.data();
                            }
                        }

                        int8_t *a_amx_a_ptr = nullptr;
                        float *a_amx_sa_ptr = nullptr;
                        float *a_amx_sf_ptr = nullptr;
                        float *a_amx_ssa_ptr = nullptr;
                        int32_t *a_amx_s0_ptr = nullptr;
                        int32_t *a_amx_s1_ptr = nullptr;
                        if (use_amx_dn)
                        {
                            thread_local std::vector<int8_t> sp_a_amx_a;
                            thread_local std::vector<float> sp_a_amx_sa;
                            thread_local std::vector<float> sp_a_amx_sf;
                            thread_local std::vector<float> sp_a_amx_ssa;
                            thread_local std::vector<int32_t> sp_a_amx_s0;
                            thread_local std::vector<int32_t> sp_a_amx_s1;
                            const bool need_a_sum =
                                codebook_panels_amx::codebookPanelNeedsSumAMX(*d_info.packed);
                            const size_t a_tblocks =
                                static_cast<size_t>(amx_num_tiles) * static_cast<size_t>(d_info.k_blocks);
                            if (sp_a_amx_a.size() < a_tblocks * 512u) sp_a_amx_a.resize(a_tblocks * 512u);
                            if (sp_a_amx_sa.size() < a_tblocks * 16u) sp_a_amx_sa.resize(a_tblocks * 16u);
                            a_amx_a_ptr = sp_a_amx_a.data();
                            a_amx_sa_ptr = sp_a_amx_sa.data();
                            if (need_a_sum)
                            {
                                if (sp_a_amx_sf.size() < a_tblocks * 16u) sp_a_amx_sf.resize(a_tblocks * 16u);
                                if (sp_a_amx_ssa.size() < a_tblocks * 16u) sp_a_amx_ssa.resize(a_tblocks * 16u);
                                a_amx_sf_ptr = sp_a_amx_sf.data();
                                a_amx_ssa_ptr = sp_a_amx_ssa.data();
                            }
                            if (need_a_low)
                            {
                                if (sp_a_amx_s0.size() < a_tblocks * 16u) sp_a_amx_s0.resize(a_tblocks * 16u);
                                if (sp_a_amx_s1.size() < a_tblocks * 16u) sp_a_amx_s1.resize(a_tblocks * 16u);
                                a_amx_s0_ptr = sp_a_amx_s0.data();
                                a_amx_s1_ptr = sp_a_amx_s1.data();
                            }
                        }
                        const int gu_base_tiles = amx_num_tiles / gu_bands;
                        const int gu_rem_tiles = amx_num_tiles % gu_bands;
                        const int dn_base_tiles = amx_num_tiles / dn_bands;
                        const int dn_rem_tiles = amx_num_tiles % dn_bands;
#else
                        const bool use_amx_gu = false;
                        const bool use_amx_dn = false;
                        const int amx_num_tiles = 0;
                        const int gu_base_tiles = 0;
                        const int gu_rem_tiles = 0;
                        const int dn_base_tiles = 0;
                        const int dn_rem_tiles = 0;
                        (void)amx_num_tiles;
                        (void)gu_base_tiles;
                        (void)gu_rem_tiles;
                        (void)dn_base_tiles;
                        (void)dn_rem_tiles;
#endif
                        const int total_gu_tasks = gate_fc * gu_bands;
                        const int total_dn_tasks = down_fc * dn_bands;
                        const int gu_base = route_rows / gu_bands;
                        const int gu_rem = route_rows % gu_bands;
                        const int dn_base = route_rows / dn_bands;
                        const int dn_rem = route_rows % dn_bands;

                        auto run_shared_panel = [=]()
                        {
                            codebook_panels_amx::AMXWorkerRegionGuard amx_worker_guard;
                            thread_local std::vector<const Q8_1Block *> sp_rows;
                            thread_local std::vector<const int16_t *> sp_lows;
                            thread_local std::vector<const float *> sp_scales;
                            thread_local std::vector<const uint8_t *> sp_u8s;
                            thread_local std::vector<AlignedChunkRow> sp_gate;
                            thread_local std::vector<AlignedChunkRow> sp_up;
                            thread_local std::vector<AlignedChunkRow> sp_out;

#pragma omp for schedule(static)
                            for (int row = 0; row < route_rows; ++row)
                            {
                                const size_t blk_off = static_cast<size_t>(row) * static_cast<size_t>(router_q8_blocks_per_row);
                                populateRouterAuxRowAVX512(
                                    unique_router_q8 + blk_off, router_q8_blocks_per_row,
                                    r_low_ptr ? (r_low_ptr + blk_off) : nullptr,
                                    r_scales_ptr + blk_off,
                                    r_u8_ptr ? (r_u8_ptr + blk_off * 32u) : nullptr);
                            }

#if LLAMINAR_COMPILED_WITH_AMX
                            if (use_amx_gu && r_amx_a_ptr)
                            {
#pragma omp for schedule(static)
                                for (int t = 0; t < amx_num_tiles; ++t)
                                {
                                    const int r0 = t * 16;
                                    const int tr = std::min(16, route_rows - r0);
                                    const size_t src_off = static_cast<size_t>(r0) * static_cast<size_t>(router_q8_blocks_per_row);
                                    const size_t dst_blk = static_cast<size_t>(t) * static_cast<size_t>(router_q8_blocks_per_row);
                                    codebook_panels_amx::packAMXContiguousTile(
                                        unique_router_q8 + src_off,
                                        r_low_ptr ? (r_low_ptr + src_off) : nullptr,
                                        r_scales_ptr + src_off,
                                        tr, router_q8_blocks_per_row, static_cast<size_t>(router_q8_blocks_per_row),
                                        r_amx_a_ptr + dst_blk * 512u,
                                        r_amx_sa_ptr + dst_blk * 16u,
                                        r_amx_sf_ptr ? (r_amx_sf_ptr + dst_blk * 16u) : nullptr,
                                        r_amx_ssa_ptr ? (r_amx_ssa_ptr + dst_blk * 16u) : nullptr,
                                        r_amx_s0_ptr ? (r_amx_s0_ptr + dst_blk * 16u) : nullptr,
                                        r_amx_s1_ptr ? (r_amx_s1_ptr + dst_blk * 16u) : nullptr);
                                }
                            }
#endif

#pragma omp for schedule(dynamic, 1)
                            for (int t = 0; t < total_gu_tasks; ++t)
                            {
                                const int chunk = t % gate_fc;
                                const int b = t / gate_fc;
                                int rb = 0;
                                int br = 0;
                                int band_tile_begin = 0;
                                if (use_amx_gu)
                                {
                                    band_tile_begin = b * gu_base_tiles + std::min(b, gu_rem_tiles);
                                    const int band_tiles = gu_base_tiles + (b < gu_rem_tiles ? 1 : 0);
                                    rb = band_tile_begin * 16;
                                    br = std::min(route_rows - rb, band_tiles * 16);
                                }
                                else
                                {
                                    rb = b * gu_base + std::min(b, gu_rem);
                                    br = gu_base + (b < gu_rem ? 1 : 0);
                                }
                                if (br <= 0)
                                    continue;
                                const int cols = std::min(64, intermediate - chunk * 64);
                                if (sp_rows.size() < static_cast<size_t>(br)) sp_rows.resize(static_cast<size_t>(br));
                                if (r_low_ptr && sp_lows.size() < static_cast<size_t>(br)) sp_lows.resize(static_cast<size_t>(br));
                                if (sp_scales.size() < static_cast<size_t>(br)) sp_scales.resize(static_cast<size_t>(br));
                                if (r_u8_ptr && sp_u8s.size() < static_cast<size_t>(br)) sp_u8s.resize(static_cast<size_t>(br));
                                if (sp_gate.size() < static_cast<size_t>(br)) sp_gate.resize(static_cast<size_t>(br));
                                if (sp_up.size() < static_cast<size_t>(br)) sp_up.resize(static_cast<size_t>(br));
                                for (int r = 0; r < br; ++r)
                                {
                                    const size_t blk_off = static_cast<size_t>(rb + r) * static_cast<size_t>(router_q8_blocks_per_row);
                                    sp_rows[static_cast<size_t>(r)] = unique_router_q8 + blk_off;
                                    if (r_low_ptr) sp_lows[static_cast<size_t>(r)] = r_low_ptr + blk_off;
                                    sp_scales[static_cast<size_t>(r)] = r_scales_ptr + blk_off;
                                    if (r_u8_ptr) sp_u8s[static_cast<size_t>(r)] = r_u8_ptr + blk_off * 32u;
                                }
                                const PrefillRowAuxViews gu_aux{
                                    r_low_ptr ? sp_lows.data() : nullptr,
                                    sp_scales.data(),
                                    r_u8_ptr ? sp_u8s.data() : nullptr,
                                };
                                auto *g_buf = reinterpret_cast<float (*)[kChunkCols]>(sp_gate.data());
                                auto *u_buf = reinterpret_cast<float (*)[kChunkCols]>(sp_up.data());
#if LLAMINAR_COMPILED_WITH_AMX
                                if (use_amx_gu && r_amx_a_ptr &&
                                    br >= codebook_panels_amx::codebookPanelMinRowsAMX(*g_info.packed) &&
                                    br >= codebook_panels_amx::codebookPanelMinRowsAMX(*u_info.packed))
                                {
                                    const codebook_panels_amx::PrepackedAMXInputView gu_pre{
                                        r_amx_a_ptr, r_amx_sa_ptr, r_amx_sf_ptr, r_amx_ssa_ptr,
                                        r_amx_s0_ptr, r_amx_s1_ptr, br, router_q8_blocks_per_row, band_tile_begin
                                    };
                                    codebook_panels_amx::runCodebookStripChunkPanelAMX(
                                        *g_info.packed, sp_rows.data(), br, g_buf, chunk,
                                        g_info.k_blocks, g_info.k_tiles, g_info.k_blocks_per_tile,
                                        gu_aux.low_sum_ptrs, gu_aux.scale_ptrs, cols, &gu_pre);
                                    codebook_panels_amx::runCodebookStripChunkPanelAMX(
                                        *u_info.packed, sp_rows.data(), br, u_buf, chunk,
                                        u_info.k_blocks, u_info.k_tiles, u_info.k_blocks_per_tile,
                                        gu_aux.low_sum_ptrs, gu_aux.scale_ptrs, cols, &gu_pre);
                                }
                                else
#endif
                                {
                                    runStripChunkOrderedArbitraryRows(g_info, sp_rows.data(), br, g_buf, chunk, cols, isa, d_desc.purpose, gu_aux);
                                    runStripChunkOrderedArbitraryRows(u_info, sp_rows.data(), br, u_buf, chunk, cols, isa, d_desc.purpose, gu_aux);
                                }
                                const int q8_chunk_offset = chunk * 2;
                                for (int r = 0; r < br; ++r)
                                {
                                    const size_t act_off =
                                        static_cast<size_t>(rb + r) * static_cast<size_t>(activation_blocks_per_row) +
                                        static_cast<size_t>(q8_chunk_offset);
                                    quantizeSwiGLUChunkToQ8(
                                        g_buf[r], u_buf[r], activation_q8 + act_off, cols, swiglu_policy, isa, swiglu_limit,
                                        a_low_ptr ? (a_low_ptr + act_off) : nullptr,
                                        a_scales_ptr + act_off,
                                        a_u8_ptr ? (a_u8_ptr + act_off * 32u) : nullptr);
                                }
                            }

#if LLAMINAR_COMPILED_WITH_AMX
                            if (use_amx_dn && a_amx_a_ptr)
                            {
#pragma omp for schedule(static)
                                for (int t = 0; t < amx_num_tiles; ++t)
                                {
                                    const int r0 = t * 16;
                                    const int tr = std::min(16, route_rows - r0);
                                    const size_t src_off = static_cast<size_t>(r0) * static_cast<size_t>(activation_blocks_per_row);
                                    const size_t dst_blk = static_cast<size_t>(t) * static_cast<size_t>(d_info.k_blocks);
                                    codebook_panels_amx::packAMXContiguousTile(
                                        activation_q8 + src_off,
                                        a_low_ptr ? (a_low_ptr + src_off) : nullptr,
                                        a_scales_ptr + src_off,
                                        tr, d_info.k_blocks, static_cast<size_t>(activation_blocks_per_row),
                                        a_amx_a_ptr + dst_blk * 512u,
                                        a_amx_sa_ptr + dst_blk * 16u,
                                        a_amx_sf_ptr ? (a_amx_sf_ptr + dst_blk * 16u) : nullptr,
                                        a_amx_ssa_ptr ? (a_amx_ssa_ptr + dst_blk * 16u) : nullptr,
                                        a_amx_s0_ptr ? (a_amx_s0_ptr + dst_blk * 16u) : nullptr,
                                        a_amx_s1_ptr ? (a_amx_s1_ptr + dst_blk * 16u) : nullptr);
                                }
                            }
#endif

#pragma omp for schedule(dynamic, 1) nowait
                            for (int t = 0; t < total_dn_tasks; ++t)
                            {
                                const int chunk = t % down_fc;
                                const int b = t / down_fc;
                                int rb = 0;
                                int br = 0;
                                int band_tile_begin = 0;
                                if (use_amx_dn)
                                {
                                    band_tile_begin = b * dn_base_tiles + std::min(b, dn_rem_tiles);
                                    const int band_tiles = dn_base_tiles + (b < dn_rem_tiles ? 1 : 0);
                                    rb = band_tile_begin * 16;
                                    br = std::min(route_rows - rb, band_tiles * 16);
                                }
                                else
                                {
                                    rb = b * dn_base + std::min(b, dn_rem);
                                    br = dn_base + (b < dn_rem ? 1 : 0);
                                }
                                if (br <= 0)
                                    continue;
                                const int cols = std::min(64, hidden_width - chunk * 64);
                                if (sp_rows.size() < static_cast<size_t>(br)) sp_rows.resize(static_cast<size_t>(br));
                                if (a_low_ptr && sp_lows.size() < static_cast<size_t>(br)) sp_lows.resize(static_cast<size_t>(br));
                                if (sp_scales.size() < static_cast<size_t>(br)) sp_scales.resize(static_cast<size_t>(br));
                                if (a_u8_ptr && sp_u8s.size() < static_cast<size_t>(br)) sp_u8s.resize(static_cast<size_t>(br));
                                if (sp_out.size() < static_cast<size_t>(br)) sp_out.resize(static_cast<size_t>(br));
                                for (int r = 0; r < br; ++r)
                                {
                                    const size_t act_blk = static_cast<size_t>(rb + r) * static_cast<size_t>(activation_blocks_per_row);
                                    sp_rows[static_cast<size_t>(r)] = activation_q8 + act_blk;
                                    if (a_low_ptr) sp_lows[static_cast<size_t>(r)] = a_low_ptr + act_blk;
                                    sp_scales[static_cast<size_t>(r)] = a_scales_ptr + act_blk;
                                    if (a_u8_ptr) sp_u8s[static_cast<size_t>(r)] = a_u8_ptr + act_blk * 32u;
                                }
                                const PrefillRowAuxViews dn_aux{
                                    a_low_ptr ? sp_lows.data() : nullptr,
                                    sp_scales.data(),
                                    a_u8_ptr ? sp_u8s.data() : nullptr,
                                };
                                auto *o_buf = reinterpret_cast<float (*)[kChunkCols]>(sp_out.data());
#if LLAMINAR_COMPILED_WITH_AMX
                                if (use_amx_dn && a_amx_a_ptr &&
                                    br >= codebook_panels_amx::codebookPanelMinRowsAMX(*d_info.packed))
                                {
                                    const codebook_panels_amx::PrepackedAMXInputView dn_pre{
                                        a_amx_a_ptr, a_amx_sa_ptr, a_amx_sf_ptr, a_amx_ssa_ptr,
                                        a_amx_s0_ptr, a_amx_s1_ptr, br, d_info.k_blocks, band_tile_begin
                                    };
                                    codebook_panels_amx::runCodebookStripChunkPanelAMX(
                                        *d_info.packed, sp_rows.data(), br, o_buf, chunk,
                                        d_info.k_blocks, d_info.k_tiles, d_info.k_blocks_per_tile,
                                        dn_aux.low_sum_ptrs, dn_aux.scale_ptrs, cols, &dn_pre);
                                }
                                else
#endif
                                {
                                    runStripChunkOrderedArbitraryRows(d_info, sp_rows.data(), br, o_buf, chunk, cols, isa, d_desc.purpose, dn_aux);
                                }
                                const int col_off = chunk * 64;
                                for (int r = 0; r < br; ++r)
                                {
                                    float *dst = d_desc.output_rows.rowAddress(
                                        d_desc.output, d_desc.ldc, static_cast<size_t>(rb + r)) + col_off;
                                    std::memcpy(dst, o_buf[r], static_cast<size_t>(cols) * sizeof(float));
                                }
                            }
                        };
                        OMP_WORKSHARE_REGION(run_shared_panel);
                        handled_single_q8_shared = true;
                    }
                }
                else if (identity_rows && all_q8_shared)
                {
                    const int gate_hc = (intermediate + 31) / 32;
                    const int down_hc = (hidden_width + 31) / 32;
                    if (activation_blocks_per_row >= gate_hc && down_info[0].k_blocks == gate_hc)
                    {
                    const PreparedMatrixInfo g_info = gate_info[0];
                    const PreparedMatrixInfo u_info = up_info[0];
                    const PreparedMatrixInfo d_info = down_info[0];
                    const BatchedPrequantizedProjectionDesc d_desc = down_descriptors[0];
                    if (can_use_team_aux)
                    {
                        const size_t r_need = static_cast<size_t>(route_rows) * static_cast<size_t>(router_q8_blocks_per_row);
                        const size_t a_need = static_cast<size_t>(route_rows) * static_cast<size_t>(activation_blocks_per_row);
                        if (router_scales_buf.size() < r_need)
                            router_scales_buf.resize(r_need);
                        if (router_u8_buf.size() < r_need * 32u)
                            router_u8_buf.resize(r_need * 32u);
                        if (act_scales_buf.size() < a_need)
                            act_scales_buf.resize(a_need);
                        if (act_u8_buf.size() < a_need * 32u)
                            act_u8_buf.resize(a_need * 32u);

                        float *const r_scales_ptr = router_scales_buf.data();
                        uint8_t *const r_u8_ptr = router_u8_buf.data();
                        float *const a_scales_ptr = act_scales_buf.data();
                        uint8_t *const a_u8_ptr = act_u8_buf.data();

                        const int gate_fc = (intermediate + 63) / 64;
                        const int down_fc = (hidden_width + 63) / 64;
                        const int gu_bands = (gate_fc >= workers * 2)
                            ? 1
                            : std::clamp((workers * 2 + gate_fc - 1) / gate_fc, 1, std::max(1, route_rows / 24));
                        const int dn_bands = (down_fc >= workers * 4)
                            ? 1
                            : std::clamp((workers * 4 + down_fc - 1) / down_fc, 1, std::max(1, route_rows / 48));
                        const int total_gu_tasks = gate_fc * gu_bands;
                        const int total_dn_tasks = down_fc * dn_bands;
                        const int gu_base = route_rows / gu_bands;
                        const int gu_rem = route_rows % gu_bands;
                        const int dn_base = route_rows / dn_bands;
                        const int dn_rem = route_rows % dn_bands;

                        auto run_shared_q8_u8 = [=]()
                        {
#pragma omp for schedule(static)
                            for (int row = 0; row < route_rows; ++row)
                            {
                                const size_t blk_off = static_cast<size_t>(row) * static_cast<size_t>(router_q8_blocks_per_row);
                                populateRouterAuxRowAVX512(
                                    unique_router_q8 + blk_off, router_q8_blocks_per_row,
                                    nullptr, r_scales_ptr + blk_off, r_u8_ptr + blk_off * 32u);
                            }
                            // Implicit barrier publishes router_u8 + router_scales across all workers.

#pragma omp for schedule(dynamic, 1)
                            for (int t = 0; t < total_gu_tasks; ++t)
                            {
                                const int chunk = t % gate_fc;
                                const int b = t / gate_fc;
                                const int rb = b * gu_base + std::min(b, gu_rem);
                                const int br = gu_base + (b < gu_rem ? 1 : 0);
                                if (br <= 0)
                                    continue;
                                const int cols = std::min(64, intermediate - chunk * 64);
                                runSharedQ8GateUpBandU8AVX512(
                                    g_info, u_info, r_u8_ptr, r_scales_ptr,
                                    static_cast<size_t>(router_q8_blocks_per_row),
                                    activation_q8, a_u8_ptr, a_scales_ptr,
                                    static_cast<size_t>(activation_blocks_per_row),
                                    rb, br, chunk, cols, swiglu_policy, isa, swiglu_limit);
                            }
                            // Implicit barrier publishes activation_q8 + act_u8 + act_scales across all workers.

#pragma omp for schedule(dynamic, 1) nowait
                            for (int t = 0; t < total_dn_tasks; ++t)
                            {
                                const int chunk = t % down_fc;
                                const int b = t / down_fc;
                                const int rb = b * dn_base + std::min(b, dn_rem);
                                const int br = dn_base + (b < dn_rem ? 1 : 0);
                                if (br <= 0)
                                    continue;
                                const int cols = std::min(64, hidden_width - chunk * 64);
                                runSharedQ8DownBandU8AVX512(
                                    d_info, d_desc, a_u8_ptr, a_scales_ptr,
                                    static_cast<size_t>(activation_blocks_per_row),
                                    rb, br, chunk, cols);
                            }
                        };
                        OMP_WORKSHARE_REGION(run_shared_q8_u8);
                        handled_single_q8_shared = true;
                    }
                    else
                    {
                    const int gu_bands = (gate_hc >= workers * 2)
                        ? 1
                        : std::clamp((workers * 2 + gate_hc - 1) / gate_hc, 1, std::max(1, route_rows / 24));
                    const int dn_bands = (down_hc >= workers * 5)
                        ? 1
                        : std::clamp((workers * 5 + down_hc - 1) / down_hc, 1, std::max(1, route_rows / 60));
                    const int total_gu_tasks = gate_hc * gu_bands;
                    const int total_dn_tasks = down_hc * dn_bands;
                    const int gu_base = route_rows / gu_bands;
                    const int gu_rem = route_rows % gu_bands;
                    const int dn_base = route_rows / dn_bands;
                    const int dn_rem = route_rows % dn_bands;

                    auto run_shared_q8 = [=]()
                    {
                        constexpr int kSub = 48;
                        alignas(64) float g_tile[kSub][32];
                        alignas(64) float u_tile[kSub][32];
#pragma omp for schedule(dynamic, 1)
                        for (int t = 0; t < total_gu_tasks; ++t)
                        {
                            const int hc = t % gate_hc;
                            const int b = t / gate_hc;
                            const int rb = b * gu_base + std::min(b, gu_rem);
                            const int br = gu_base + (b < gu_rem ? 1 : 0);
                            if (br <= 0)
                                continue;
                            const int chunk = hc >> 1;
                            const int zbase = (hc & 1) << 1;
                            const int cols = std::min(32, intermediate - hc * 32);
                            for (int sub = 0; sub < br; sub += kSub)
                            {
                                const int sr = std::min(kSub, br - sub);
                                const Q8_1Block *const a_sub =
                                    unique_router_q8 + static_cast<size_t>(rb + sub) * static_cast<size_t>(router_q8_blocks_per_row);
                                runQ8ContiguousHalfChunkSubstripAVX512(
                                    g_info, a_sub, static_cast<size_t>(router_q8_blocks_per_row), sr, g_tile, chunk, zbase);
                                runQ8ContiguousHalfChunkSubstripAVX512(
                                    u_info, a_sub, static_cast<size_t>(router_q8_blocks_per_row), sr, u_tile, chunk, zbase);
                                for (int r = 0; r < sr; ++r)
                                {
                                    Q8_1Block *dst_q8 = activation_q8 +
                                        static_cast<size_t>(rb + sub + r) * static_cast<size_t>(activation_blocks_per_row) +
                                        static_cast<size_t>(hc);
                                    quantizeSwiGLUChunkToQ8(g_tile[r], u_tile[r], dst_q8, cols, swiglu_policy, isa, swiglu_limit);
                                }
                            }
                        }
                        // Implicit barrier publishes activation_q8 across all workers.

                        alignas(64) float o_tile[kSub][32];
#pragma omp for schedule(dynamic, 1) nowait
                        for (int t = 0; t < total_dn_tasks; ++t)
                        {
                            const int hc = t % down_hc;
                            const int b = t / down_hc;
                            const int rb = b * dn_base + std::min(b, dn_rem);
                            const int br = dn_base + (b < dn_rem ? 1 : 0);
                            if (br <= 0)
                                continue;
                            const int chunk = hc >> 1;
                            const int zbase = (hc & 1) << 1;
                            const int col_off = hc * 32;
                            const int cols = std::min(32, hidden_width - col_off);
                            for (int sub = 0; sub < br; sub += kSub)
                            {
                                const int sr = std::min(kSub, br - sub);
                                const Q8_1Block *const a_sub =
                                    activation_q8 + static_cast<size_t>(rb + sub) * static_cast<size_t>(activation_blocks_per_row);
                                runQ8ContiguousHalfChunkSubstripAVX512(
                                    d_info, a_sub, static_cast<size_t>(activation_blocks_per_row), sr, o_tile, chunk, zbase);
                                if (cols == 32)
                                {
                                    for (int r = 0; r < sr; ++r)
                                    {
                                        float *dst = d_desc.output_rows.rowAddress(
                                            d_desc.output, d_desc.ldc, static_cast<size_t>(rb + sub + r)) + col_off;
                                        _mm512_storeu_ps(dst + 0, _mm512_load_ps(o_tile[r] + 0));
                                        _mm512_storeu_ps(dst + 16, _mm512_load_ps(o_tile[r] + 16));
                                    }
                                }
                                else
                                {
                                    for (int r = 0; r < sr; ++r)
                                    {
                                        float *dst = d_desc.output_rows.rowAddress(
                                            d_desc.output, d_desc.ldc, static_cast<size_t>(rb + sub + r)) + col_off;
                                        std::memcpy(dst, o_tile[r], static_cast<size_t>(cols) * sizeof(float));
                                    }
                                }
                            }
                        }
                    };
                    OMP_WORKSHARE_REGION(run_shared_q8);
                    handled_single_q8_shared = true;
                    }
                    }
                }
            }
        }
#endif
#if defined(__AVX2__)
        if (!handled_single_q8_shared && num_experts == 1u && isa == ISALevel::AVX2 &&
            can_use_team_aux && down_descriptors[0].input_q8 == activation_q8)
        {
            gate_info[0] = prepareMatrixInfoCached(
                gate_up_descriptors[0].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            up_info[0] = prepareMatrixInfoCached(
                gate_up_descriptors[1].kernel->packed_, intermediate, hidden_width, workers, cache, tile_cache, tile_cache_count);
            down_info[0] = prepareMatrixInfoCached(
                down_descriptors[0].kernel->packed_, hidden_width, intermediate, workers, cache, tile_cache, tile_cache_count);
            const bool all_native_panel_shared =
                matrixNeedsPrefillScaleAuxX86(gate_info[0], isa) &&
                matrixNeedsPrefillScaleAuxX86(up_info[0], isa) &&
                matrixNeedsPrefillScaleAuxX86(down_info[0], isa);
            bool identity_rows = all_native_panel_shared;
            for (int r = 0; r < route_rows && identity_rows; ++r)
            {
                if (router_row_indices[static_cast<size_t>(r)] != r)
                    identity_rows = false;
            }
            const int gate_fc = (intermediate + 63) / 64;
            const int down_fc = (hidden_width + 63) / 64;
            if (identity_rows &&
                activation_blocks_per_row >= (intermediate + 31) / 32 &&
                down_info[0].k_blocks == (intermediate + 31) / 32)
            {
                const PreparedMatrixInfo g_info = gate_info[0];
                const PreparedMatrixInfo u_info = up_info[0];
                const PreparedMatrixInfo d_info = down_info[0];
                const BatchedPrequantizedProjectionDesc d_desc = down_descriptors[0];

                const bool need_r_low =
                    matrixNeedsPrefillLowSumAuxX86(g_info, isa) || matrixNeedsPrefillLowSumAuxX86(u_info, isa);
                const bool need_a_low = matrixNeedsPrefillLowSumAuxX86(d_info, isa);
                const size_t r_need = static_cast<size_t>(route_rows) * static_cast<size_t>(router_q8_blocks_per_row);
                const size_t a_need = static_cast<size_t>(route_rows) * static_cast<size_t>(activation_blocks_per_row);
                if (router_scales_buf.size() < r_need) router_scales_buf.resize(r_need);
                if (act_scales_buf.size() < a_need) act_scales_buf.resize(a_need);
                if (need_r_low && router_low_half_sums.size() < r_need) router_low_half_sums.resize(r_need);
                if (need_a_low && act_low_half_sums.size() < a_need) act_low_half_sums.resize(a_need);

                float *const r_scales_ptr = router_scales_buf.data();
                float *const a_scales_ptr = act_scales_buf.data();
                int16_t *const r_low_ptr = need_r_low ? router_low_half_sums.data() : nullptr;
                int16_t *const a_low_ptr = need_a_low ? act_low_half_sums.data() : nullptr;

                const int gu_bands = (gate_fc >= workers * 2)
                    ? 1
                    : std::clamp((workers * 2 + gate_fc - 1) / gate_fc, 1, std::max(1, route_rows / 24));
                const int dn_bands = (down_fc >= workers * 2)
                    ? 1
                    : std::clamp((workers * 2 + down_fc - 1) / down_fc, 1, std::max(1, route_rows / 32));
                const int total_gu_tasks = gate_fc * gu_bands;
                const int total_dn_tasks = down_fc * dn_bands;
                const int gu_base = route_rows / gu_bands;
                const int gu_rem = route_rows % gu_bands;
                const int dn_base = route_rows / dn_bands;
                const int dn_rem = route_rows % dn_bands;

                auto run_shared_panel_avx2 = [=]()
                {
                    thread_local std::vector<const Q8_1Block *> sp_rows;
                    thread_local std::vector<const int16_t *> sp_lows;
                    thread_local std::vector<const float *> sp_scales;
                    thread_local std::vector<AlignedChunkRow> sp_gate;
                    thread_local std::vector<AlignedChunkRow> sp_up;
                    thread_local std::vector<AlignedChunkRow> sp_out;

#pragma omp for schedule(static)
                    for (int row = 0; row < route_rows; ++row)
                    {
                        const size_t blk_off = static_cast<size_t>(row) * static_cast<size_t>(router_q8_blocks_per_row);
                        populateRouterAuxRowX86(
                            unique_router_q8 + blk_off, router_q8_blocks_per_row,
                            r_low_ptr ? (r_low_ptr + blk_off) : nullptr,
                            r_scales_ptr + blk_off, nullptr);
                    }

#pragma omp for schedule(dynamic, 1)
                    for (int t = 0; t < total_gu_tasks; ++t)
                    {
                        const int chunk = t % gate_fc;
                        const int b = t / gate_fc;
                        const int rb = b * gu_base + std::min(b, gu_rem);
                        const int br = gu_base + (b < gu_rem ? 1 : 0);
                        if (br <= 0)
                            continue;
                        const int cols = std::min(64, intermediate - chunk * 64);
                        if (sp_rows.size() < static_cast<size_t>(br)) sp_rows.resize(static_cast<size_t>(br));
                        if (r_low_ptr && sp_lows.size() < static_cast<size_t>(br)) sp_lows.resize(static_cast<size_t>(br));
                        if (sp_scales.size() < static_cast<size_t>(br)) sp_scales.resize(static_cast<size_t>(br));
                        if (sp_gate.size() < static_cast<size_t>(br)) sp_gate.resize(static_cast<size_t>(br));
                        if (sp_up.size() < static_cast<size_t>(br)) sp_up.resize(static_cast<size_t>(br));
                        for (int r = 0; r < br; ++r)
                        {
                            const size_t blk_off = static_cast<size_t>(rb + r) * static_cast<size_t>(router_q8_blocks_per_row);
                            sp_rows[static_cast<size_t>(r)] = unique_router_q8 + blk_off;
                            if (r_low_ptr) sp_lows[static_cast<size_t>(r)] = r_low_ptr + blk_off;
                            sp_scales[static_cast<size_t>(r)] = r_scales_ptr + blk_off;
                        }
                        const PrefillRowAuxViews gu_aux{r_low_ptr ? sp_lows.data() : nullptr, sp_scales.data(), nullptr};
                        auto *g_buf = reinterpret_cast<float (*)[kChunkCols]>(sp_gate.data());
                        auto *u_buf = reinterpret_cast<float (*)[kChunkCols]>(sp_up.data());
                        runStripChunkOrderedArbitraryRows(g_info, sp_rows.data(), br, g_buf, chunk, cols, isa, d_desc.purpose, gu_aux);
                        runStripChunkOrderedArbitraryRows(u_info, sp_rows.data(), br, u_buf, chunk, cols, isa, d_desc.purpose, gu_aux);
                        const int q8_chunk_offset = chunk * 2;
                        for (int r = 0; r < br; ++r)
                        {
                            const size_t act_off =
                                static_cast<size_t>(rb + r) * static_cast<size_t>(activation_blocks_per_row) +
                                static_cast<size_t>(q8_chunk_offset);
                            quantizeSwiGLUChunkToQ8(
                                g_buf[r], u_buf[r], activation_q8 + act_off, cols, swiglu_policy, isa, swiglu_limit,
                                a_low_ptr ? (a_low_ptr + act_off) : nullptr, a_scales_ptr + act_off, nullptr);
                        }
                    }

#pragma omp for schedule(dynamic, 1) nowait
                    for (int t = 0; t < total_dn_tasks; ++t)
                    {
                        const int chunk = t % down_fc;
                        const int b = t / down_fc;
                        const int rb = b * dn_base + std::min(b, dn_rem);
                        const int br = dn_base + (b < dn_rem ? 1 : 0);
                        if (br <= 0)
                            continue;
                        const int cols = std::min(64, hidden_width - chunk * 64);
                        if (sp_rows.size() < static_cast<size_t>(br)) sp_rows.resize(static_cast<size_t>(br));
                        if (a_low_ptr && sp_lows.size() < static_cast<size_t>(br)) sp_lows.resize(static_cast<size_t>(br));
                        if (sp_scales.size() < static_cast<size_t>(br)) sp_scales.resize(static_cast<size_t>(br));
                        if (sp_out.size() < static_cast<size_t>(br)) sp_out.resize(static_cast<size_t>(br));
                        for (int r = 0; r < br; ++r)
                        {
                            const size_t act_blk = static_cast<size_t>(rb + r) * static_cast<size_t>(activation_blocks_per_row);
                            sp_rows[static_cast<size_t>(r)] = activation_q8 + act_blk;
                            if (a_low_ptr) sp_lows[static_cast<size_t>(r)] = a_low_ptr + act_blk;
                            sp_scales[static_cast<size_t>(r)] = a_scales_ptr + act_blk;
                        }
                        const PrefillRowAuxViews dn_aux{a_low_ptr ? sp_lows.data() : nullptr, sp_scales.data(), nullptr};
                        auto *o_buf = reinterpret_cast<float (*)[kChunkCols]>(sp_out.data());
                        runStripChunkOrderedArbitraryRows(d_info, sp_rows.data(), br, o_buf, chunk, cols, isa, d_desc.purpose, dn_aux);
                        const int col_off = chunk * 64;
                        for (int r = 0; r < br; ++r)
                        {
                            float *dst = d_desc.output_rows.rowAddress(
                                d_desc.output, d_desc.ldc, static_cast<size_t>(rb + r)) + col_off;
                            std::memcpy(dst, o_buf[r], static_cast<size_t>(cols) * sizeof(float));
                        }
                    }
                };
                OMP_WORKSHARE_REGION(run_shared_panel_avx2);
                handled_single_q8_shared = true;
            }
        }
#endif
        if (!handled_single_q8_shared)
        {
        // Zero-barrier lock-free Zipf hybrid schedule:
        //   - Each hot expert band (e, b) tracks its own atomic remaining Gate/Up chunk count.
        //   - As soon as a hot band finishes its last Gate/Up chunk, it publishes its Down tasks
        //     into a lock-free ready queue (release-acquire visibility of activation_q8 + act_low_ptr).
        //   - All workers execute Priority 1 (Hot Gate/Up) -> Priority 2 (Ready Hot Down) ->
        //     Priority 3 (Cold/Medium Whole-Expert, 0 dependency on Hot Gate/Up) in one single
        //     barrier-free work pool, eliminating all 40 Phase-1 barrier idle tails!
        thread_local std::vector<HybridPhase2Task> cold_tasks;
        thread_local std::vector<int> hot_band_down_beg;
        thread_local std::vector<int> hot_band_down_cnt;
        thread_local std::vector<int> ready_down_indices;
        thread_local std::unique_ptr<std::atomic<int>[]> band_gu_rem_buf;
        thread_local size_t band_gu_rem_cap = 0;
#if LLAMINAR_COMPILED_WITH_AMX
        struct HotBandAMXMeta
        {
            int expert_idx = 0;
            int strip_begin = 0;
            int strip_rows = 0;
            int gu_k_blocks = 0;
            int dn_k_blocks = 0;
            size_t gu_blk_off = 0;
            size_t dn_blk_off = 0;
            bool gu_amx = false;
            bool gu_need_sum = false;
            bool gu_need_low = false;
            bool dn_amx = false;
            bool dn_need_sum = false;
            bool dn_need_low = false;
        };
        thread_local std::vector<HotBandAMXMeta> hb_amx_metas;
        thread_local std::vector<codebook_panels_amx::PrepackedAMXInputView> hb_gu_views;
        thread_local std::vector<codebook_panels_amx::PrepackedAMXInputView> hb_dn_views;
        thread_local std::vector<int8_t> hb_gu_a, hb_dn_a;
        thread_local std::vector<float> hb_gu_sa, hb_gu_sf, hb_gu_ssa, hb_dn_sa, hb_dn_sf, hb_dn_ssa;
        thread_local std::vector<int32_t> hb_gu_s0, hb_gu_s1, hb_dn_s0, hb_dn_s1;
        hb_amx_metas.clear();
        size_t hb_gu_total_blk = 0;
        size_t hb_dn_total_blk = 0;
        bool any_hb_gu_amx = false, any_hb_gu_sum = false, any_hb_gu_low = false;
        bool any_hb_dn_amx = false, any_hb_dn_sum = false, any_hb_dn_low = false;
#endif

        phase1_tasks.clear();
        hybrid_phase2_tasks.clear(); // Holds Hot Down tasks only
        cold_tasks.clear();
        hot_band_down_beg.clear();
        hot_band_down_cnt.clear();

        const bool has_cold_experts = (hot_expert_count < num_experts);
        const size_t hot_gu_chunks = hot_expert_count * static_cast<size_t>(gate_n_chunks);
        // Only split hot experts for worker saturation when there are no cold experts to hide tail latency.
        const int gu_row_bands = (has_cold_experts || hot_gu_chunks >= static_cast<size_t>(workers * 2))
            ? 1
            : std::clamp(
                  static_cast<int>((static_cast<size_t>(workers * 3) + hot_gu_chunks - 1u) / hot_gu_chunks),
                  1, std::max(1, max_hot_rows / 24));
        const size_t hot_down_chunks = hot_expert_count * static_cast<size_t>(down_n_chunks);
        const int base_down_chunks_per_task = (hot_down_chunks >= static_cast<size_t>(workers * 4))
            ? std::clamp(static_cast<int>(hot_down_chunks / static_cast<size_t>(workers * 4)), 1, 2)
            : 1;

        bool any_q6k_gu = false;
        bool any_q6k_down = false;
        bool any_scale_gu = false;
        bool any_scale_down = false;
        bool any_q8_gu = false;
        bool any_q8_down = false;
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
#if defined(__AVX2__)
            if (can_use_team_aux && isa >= ISALevel::AVX2)
            {
                if (matrixNeedsPrefillLowSumAuxX86(gate_info[e], isa) || matrixNeedsPrefillLowSumAuxX86(up_info[e], isa))
                    any_q6k_gu = true;
                if (matrixNeedsPrefillLowSumAuxX86(down_info[e], isa))
                    any_q6k_down = true;
                if (matrixNeedsPrefillScaleAuxX86(gate_info[e], isa) || matrixNeedsPrefillScaleAuxX86(up_info[e], isa))
                    any_scale_gu = true;
                if (matrixNeedsPrefillScaleAuxX86(down_info[e], isa))
                    any_scale_down = true;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (isa >= ISALevel::AVX512)
                {
                    if (matrixNeedsPrefillU8AuxX86(gate_info[e], isa) || matrixNeedsPrefillU8AuxX86(up_info[e], isa))
                        any_q8_gu = true;
                    if (matrixNeedsPrefillU8AuxX86(down_info[e], isa))
                        any_q8_down = true;
                }
#endif
            }
#endif

            const int rows = down_descriptors[e].rows;
            const uint64_t g_bytes = gate_info[e].packed ? gate_info[e].packed->preparedBytes() : 1u;
            const uint64_t u_bytes = up_info[e].packed ? up_info[e].packed->preparedBytes() : 1u;
            const uint64_t d_bytes = down_info[e].packed ? down_info[e].packed->preparedBytes() : 1u;
            if (rows > kHotExpertRowThreshold)
            {
                const int outlier_bands = (rows > 160) ? ((rows + 127) / 128) : 1;
                const int bands = std::max(outlier_bands, std::min(gu_row_bands, std::max(1, rows / 24)));
                const int base_r = rows / bands;
                const int rem_r = rows % bands;
                const int expert_down_cpt = (rows > 160) ? 1 : base_down_chunks_per_task;
                const uint64_t bytes_per_dchunk = std::max<uint64_t>(1u, d_bytes / static_cast<uint64_t>(std::max(1, down_n_chunks)));
                for (int b = 0; b < bands; ++b)
                {
                    const int sb = b * base_r + std::min(b, rem_r);
                    const int sr = base_r + (b < rem_r ? 1 : 0);
                    if (sr <= 0)
                        continue;
                    const int hb = static_cast<int>(hot_band_down_beg.size());
                    const int d_beg = static_cast<int>(hybrid_phase2_tasks.size());
                    for (int c = 0; c < gate_n_chunks; ++c)
                        phase1_tasks.push_back({static_cast<int>(e), c, sb, sr, hb});
                    for (int c = 0; c < down_n_chunks; c += expert_down_cpt)
                    {
                        const int cnt = std::min(expert_down_cpt, down_n_chunks - c);
                        const uint64_t cost =
                            static_cast<uint64_t>(sr) * static_cast<uint64_t>(cnt) * bytes_per_dchunk;
                        hybrid_phase2_tasks.push_back(
                            {static_cast<int>(e), c, cnt, sb, sr, cost, false, hb});
                    }
                    const int d_cnt = static_cast<int>(hybrid_phase2_tasks.size()) - d_beg;
                    hot_band_down_beg.push_back(d_beg);
                    hot_band_down_cnt.push_back(d_cnt);
#if LLAMINAR_COMPILED_WITH_AMX
                    const bool g_amx = gate_info[e].packed &&
                        codebook_panels_amx::canUseCodebookPanelAMX(*gate_info[e].packed, isa) &&
                        sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*gate_info[e].packed);
                    const bool u_amx = up_info[e].packed &&
                        codebook_panels_amx::canUseCodebookPanelAMX(*up_info[e].packed, isa) &&
                        sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*up_info[e].packed);
                    const bool d_amx = down_info[e].packed &&
                        codebook_panels_amx::canUseCodebookPanelAMX(*down_info[e].packed, isa) &&
                        sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*down_info[e].packed);
                    HotBandAMXMeta hm{};
                    hm.expert_idx = static_cast<int>(e);
                    hm.strip_begin = sb;
                    hm.strip_rows = sr;
                    const size_t nt = static_cast<size_t>((sr + 15) >> 4);
                    if (g_amx || u_amx)
                    {
                        hm.gu_amx = true;
                        hm.gu_k_blocks = std::max(gate_info[e].k_blocks, up_info[e].k_blocks);
                        hm.gu_blk_off = hb_gu_total_blk;
                        hm.gu_need_sum =
                            (g_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*gate_info[e].packed)) ||
                            (u_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*up_info[e].packed));
                        hm.gu_need_low =
                            (g_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*gate_info[e].packed)) ||
                            (u_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*up_info[e].packed));
                        hb_gu_total_blk += nt * static_cast<size_t>(hm.gu_k_blocks);
                        any_hb_gu_amx = true;
                        any_hb_gu_sum |= hm.gu_need_sum;
                        any_hb_gu_low |= hm.gu_need_low;
                    }
                    if (d_amx)
                    {
                        hm.dn_amx = true;
                        hm.dn_k_blocks = down_info[e].k_blocks;
                        hm.dn_blk_off = hb_dn_total_blk;
                        hm.dn_need_sum = codebook_panels_amx::codebookPanelNeedsSumAMX(*down_info[e].packed);
                        hm.dn_need_low = codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*down_info[e].packed);
                        hb_dn_total_blk += nt * static_cast<size_t>(hm.dn_k_blocks);
                        any_hb_dn_amx = true;
                        any_hb_dn_sum |= hm.dn_need_sum;
                        any_hb_dn_low |= hm.dn_need_low;
                    }
                    hb_amx_metas.push_back(hm);
#endif
                }
            }
            else
            {
                const uint64_t cost = static_cast<uint64_t>(rows) * (g_bytes + u_bytes + d_bytes);
                cold_tasks.push_back({static_cast<int>(e), 0, down_n_chunks, 0, rows, cost, true});
            }
            row_cursor += rows;
        }

        // LPT order: heaviest Hot Gate/Up bands first (so they unlock their Down tasks earliest!),
        // and heaviest Cold Whole-Expert tasks first (so tiny 1..3-row experts fill the final tail!).
        std::stable_sort(phase1_tasks.begin(), phase1_tasks.end(),
            [](const Phase1StripTask &a, const Phase1StripTask &b) { return a.strip_rows > b.strip_rows; });
        std::stable_sort(cold_tasks.begin(), cold_tasks.end(),
            [](const HybridPhase2Task &a, const HybridPhase2Task &b) { return a.cost > b.cost; });

        const size_t num_hot_bands = hot_band_down_beg.size();
        if (band_gu_rem_cap < num_hot_bands)
        {
            band_gu_rem_buf = std::make_unique<std::atomic<int>[]>(num_hot_bands);
            band_gu_rem_cap = num_hot_bands;
        }
        for (size_t hb = 0; hb < num_hot_bands; ++hb)
            band_gu_rem_buf[hb].store(gate_n_chunks, std::memory_order_relaxed);

        const size_t n_hot_down = hybrid_phase2_tasks.size();
        if (ready_down_indices.size() < n_hot_down)
            ready_down_indices.resize(n_hot_down);
#if LLAMINAR_COMPILED_WITH_AMX
        if (hb_gu_views.size() < num_hot_bands) hb_gu_views.resize(num_hot_bands);
        if (hb_dn_views.size() < num_hot_bands) hb_dn_views.resize(num_hot_bands);
        if (any_hb_gu_amx)
        {
            if (hb_gu_a.size() < hb_gu_total_blk * 512u) hb_gu_a.resize(hb_gu_total_blk * 512u);
            if (hb_gu_sa.size() < hb_gu_total_blk * 16u) hb_gu_sa.resize(hb_gu_total_blk * 16u);
            if (any_hb_gu_sum)
            {
                if (hb_gu_sf.size() < hb_gu_total_blk * 16u) hb_gu_sf.resize(hb_gu_total_blk * 16u);
                if (hb_gu_ssa.size() < hb_gu_total_blk * 16u) hb_gu_ssa.resize(hb_gu_total_blk * 16u);
            }
            if (any_hb_gu_low)
            {
                if (hb_gu_s0.size() < hb_gu_total_blk * 16u) hb_gu_s0.resize(hb_gu_total_blk * 16u);
                if (hb_gu_s1.size() < hb_gu_total_blk * 16u) hb_gu_s1.resize(hb_gu_total_blk * 16u);
            }
        }
        if (any_hb_dn_amx)
        {
            if (hb_dn_a.size() < hb_dn_total_blk * 512u) hb_dn_a.resize(hb_dn_total_blk * 512u);
            if (hb_dn_sa.size() < hb_dn_total_blk * 16u) hb_dn_sa.resize(hb_dn_total_blk * 16u);
            if (any_hb_dn_sum)
            {
                if (hb_dn_sf.size() < hb_dn_total_blk * 16u) hb_dn_sf.resize(hb_dn_total_blk * 16u);
                if (hb_dn_ssa.size() < hb_dn_total_blk * 16u) hb_dn_ssa.resize(hb_dn_total_blk * 16u);
            }
            if (any_hb_dn_low)
            {
                if (hb_dn_s0.size() < hb_dn_total_blk * 16u) hb_dn_s0.resize(hb_dn_total_blk * 16u);
                if (hb_dn_s1.size() < hb_dn_total_blk * 16u) hb_dn_s1.resize(hb_dn_total_blk * 16u);
            }
        }
        const HotBandAMXMeta *const hb_amx_ptr = hb_amx_metas.data();
        auto *const hb_gu_views_ptr = hb_gu_views.data();
        auto *const hb_dn_views_ptr = hb_dn_views.data();
        int8_t *const hb_gu_a_ptr = any_hb_gu_amx ? hb_gu_a.data() : nullptr;
        float *const hb_gu_sa_ptr = any_hb_gu_amx ? hb_gu_sa.data() : nullptr;
        float *const hb_gu_sf_ptr = any_hb_gu_sum ? hb_gu_sf.data() : nullptr;
        float *const hb_gu_ssa_ptr = any_hb_gu_sum ? hb_gu_ssa.data() : nullptr;
        int32_t *const hb_gu_s0_ptr = any_hb_gu_low ? hb_gu_s0.data() : nullptr;
        int32_t *const hb_gu_s1_ptr = any_hb_gu_low ? hb_gu_s1.data() : nullptr;
        int8_t *const hb_dn_a_ptr = any_hb_dn_amx ? hb_dn_a.data() : nullptr;
        float *const hb_dn_sa_ptr = any_hb_dn_amx ? hb_dn_sa.data() : nullptr;
        float *const hb_dn_sf_ptr = any_hb_dn_sum ? hb_dn_sf.data() : nullptr;
        float *const hb_dn_ssa_ptr = any_hb_dn_sum ? hb_dn_ssa.data() : nullptr;
        int32_t *const hb_dn_s0_ptr = any_hb_dn_low ? hb_dn_s0.data() : nullptr;
        int32_t *const hb_dn_s1_ptr = any_hb_dn_low ? hb_dn_s1.data() : nullptr;
#endif

        int16_t *router_low_ptr = nullptr;
        int16_t *act_low_ptr = nullptr;
        float *router_scale_ptr = nullptr;
        float *act_scale_ptr = nullptr;
        uint8_t *router_u8_ptr = nullptr;
        uint8_t *act_u8_ptr = nullptr;
#if defined(__AVX2__)
        const size_t router_need = static_cast<size_t>(unique_router_rows) * static_cast<size_t>(router_q8_blocks_per_row);
        const size_t act_need = static_cast<size_t>(route_rows) * static_cast<size_t>(activation_blocks_per_row);
        if (any_q6k_gu)
        {
            if (router_low_half_sums.size() < router_need)
                router_low_half_sums.resize(router_need);
            router_low_ptr = router_low_half_sums.data();
        }
        if (any_q6k_down)
        {
            if (act_low_half_sums.size() < act_need)
                act_low_half_sums.resize(act_need);
            act_low_ptr = act_low_half_sums.data();
        }
        if (any_scale_gu)
        {
            if (router_scales_buf.size() < router_need)
                router_scales_buf.resize(router_need);
            router_scale_ptr = router_scales_buf.data();
        }
        if (any_scale_down)
        {
            if (act_scales_buf.size() < act_need)
                act_scales_buf.resize(act_need);
            act_scale_ptr = act_scales_buf.data();
        }
        if (any_q8_gu)
        {
            if (router_u8_buf.size() < router_need * 32u)
                router_u8_buf.resize(router_need * 32u);
            router_u8_ptr = router_u8_buf.data();
        }
        if (any_q8_down)
        {
            if (act_u8_buf.size() < act_need * 32u)
                act_u8_buf.resize(act_need * 32u);
            act_u8_ptr = act_u8_buf.data();
        }
#else
        (void)any_q6k_gu;
        (void)any_q6k_down;
        (void)any_scale_gu;
        (void)any_scale_down;
        (void)any_q8_gu;
        (void)any_q8_down;
#endif

        struct ZeroBarrierQueueState
        {
            alignas(64) std::atomic<size_t> next_p1{0};
            alignas(64) std::atomic<size_t> next_ready_down{0};
            alignas(64) std::atomic<size_t> ready_down_avail{0};
            alignas(64) std::atomic<size_t> next_cold{0};
            alignas(64) std::atomic_flag publish_lock = ATOMIC_FLAG_INIT;
        };
        ZeroBarrierQueueState qstate;
        ZeroBarrierQueueState *const qs = &qstate;

        const PreparedMatrixInfo *const gate_info_ptr = gate_info.data();
        const PreparedMatrixInfo *const up_info_ptr = up_info.data();
        const PreparedMatrixInfo *const down_info_ptr = down_info.data();
        const int *const expert_begins_ptr = expert_begins.data();
        const BatchedPrequantizedProjectionDesc *const down_desc_ptr = down_descriptors.data();
        const int *const row_idx_ptr = router_row_indices.data();
        const size_t n_phase1 = phase1_tasks.size();
        const size_t n_cold = cold_tasks.size();
        const Phase1StripTask *const phase1_ptr = phase1_tasks.data();
        const HybridPhase2Task *const hot_down_ptr = hybrid_phase2_tasks.data();
        const HybridPhase2Task *const cold_ptr = cold_tasks.data();
        const int *const hb_down_beg_ptr = hot_band_down_beg.data();
        const int *const hb_down_cnt_ptr = hot_band_down_cnt.data();
        int *const ready_down_ptr = ready_down_indices.data();
        std::atomic<int> *const band_gu_rem_ptr = band_gu_rem_buf.get();

        auto run_hybrid_team = [=]()
        {
#if LLAMINAR_COMPILED_WITH_AMX
            codebook_panels_amx::AMXWorkerRegionGuard hybrid_amx_guard;
#endif
            thread_local std::vector<const Q8_1Block *> worker_row_ptrs;
            thread_local std::vector<const int16_t *> worker_low_ptrs;
            thread_local std::vector<const float *> worker_scale_ptrs;
            thread_local std::vector<const uint8_t *> worker_u8_ptrs;
            thread_local std::vector<AlignedChunkRow> worker_gate_buf;
            thread_local std::vector<AlignedChunkRow> worker_up_buf;
            thread_local std::vector<AlignedChunkRow> worker_out_buf;

#if defined(__AVX2__)
            if (router_low_ptr || router_scale_ptr || router_u8_ptr)
            {
#pragma omp for schedule(static)
                for (int row = 0; row < unique_router_rows; ++row)
                {
                    const size_t blk_off =
                        static_cast<size_t>(row) * static_cast<size_t>(router_q8_blocks_per_row);
                    populateRouterAuxRowX86(
                        unique_router_q8 + blk_off, router_q8_blocks_per_row,
                        router_low_ptr ? (router_low_ptr + blk_off) : nullptr,
                        router_scale_ptr ? (router_scale_ptr + blk_off) : nullptr,
                        router_u8_ptr ? (router_u8_ptr + blk_off * 32u) : nullptr);
                }
                // Implicit barrier publishes router aux buffers across all workers before work pool starts.
            }
#endif
#if LLAMINAR_COMPILED_WITH_AMX
            if (any_hb_gu_amx)
            {
#pragma omp for schedule(dynamic, 1)
                for (size_t hb = 0; hb < num_hot_bands; ++hb)
                {
                    const auto &hm = hb_amx_ptr[hb];
                    if (!hm.gu_amx)
                        continue;
                    const int sr = hm.strip_rows;
                    const int base_route = expert_begins_ptr[static_cast<size_t>(hm.expert_idx)] + hm.strip_begin;
                    if (worker_row_ptrs.size() < static_cast<size_t>(sr))
                        worker_row_ptrs.resize(static_cast<size_t>(sr));
                    if (hm.gu_need_low && router_low_ptr && worker_low_ptrs.size() < static_cast<size_t>(sr))
                        worker_low_ptrs.resize(static_cast<size_t>(sr));
                    if (router_scale_ptr && worker_scale_ptrs.size() < static_cast<size_t>(sr))
                        worker_scale_ptrs.resize(static_cast<size_t>(sr));
                    const Q8_1Block **rows_p = worker_row_ptrs.data();
                    const int16_t **lows_p = (hm.gu_need_low && router_low_ptr) ? worker_low_ptrs.data() : nullptr;
                    const float **scales_p = router_scale_ptr ? worker_scale_ptrs.data() : nullptr;
                    for (int r = 0; r < sr; ++r)
                    {
                        const int ur = row_idx_ptr[base_route + r];
                        const size_t boff = static_cast<size_t>(ur) * static_cast<size_t>(router_q8_blocks_per_row);
                        rows_p[r] = unique_router_q8 + boff;
                        if (lows_p) lows_p[r] = router_low_ptr + boff;
                        if (scales_p) scales_p[r] = router_scale_ptr + boff;
                    }
                    int8_t *const dst_a = hb_gu_a_ptr + hm.gu_blk_off * 512u;
                    float *const dst_sa = hb_gu_sa_ptr + hm.gu_blk_off * 16u;
                    float *const dst_sf = hm.gu_need_sum ? (hb_gu_sf_ptr + hm.gu_blk_off * 16u) : nullptr;
                    float *const dst_ssa = hm.gu_need_sum ? (hb_gu_ssa_ptr + hm.gu_blk_off * 16u) : nullptr;
                    int32_t *const dst_s0 = hm.gu_need_low ? (hb_gu_s0_ptr + hm.gu_blk_off * 16u) : nullptr;
                    int32_t *const dst_s1 = hm.gu_need_low ? (hb_gu_s1_ptr + hm.gu_blk_off * 16u) : nullptr;
                    codebook_panels_amx::packAMXIndexedRows(
                        rows_p, lows_p, scales_p, sr, hm.gu_k_blocks,
                        dst_a, dst_sa, dst_sf, dst_ssa, dst_s0, dst_s1);
                    hb_gu_views_ptr[hb] = codebook_panels_amx::PrepackedAMXInputView{
                        dst_a, dst_sa, dst_sf, dst_ssa, dst_s0, dst_s1, sr, hm.gu_k_blocks, 0};
                }
                // Implicit barrier publishes all hot-band Gate/Up AMX prepacks across workers.
            }
#endif

            auto exec_phase1 = [&](const Phase1StripTask &task) noexcept {
                const int e = task.expert_idx;
                const int chunk = task.chunk;
                const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
                const int base_route = expert_begins_ptr[static_cast<size_t>(e)] + task.strip_begin;
                const int sr = task.strip_rows;

                if (worker_row_ptrs.size() < static_cast<size_t>(sr))
                    worker_row_ptrs.resize(static_cast<size_t>(sr));
                if (router_low_ptr && worker_low_ptrs.size() < static_cast<size_t>(sr))
                    worker_low_ptrs.resize(static_cast<size_t>(sr));
                if (router_scale_ptr && worker_scale_ptrs.size() < static_cast<size_t>(sr))
                    worker_scale_ptrs.resize(static_cast<size_t>(sr));
                if (router_u8_ptr && worker_u8_ptrs.size() < static_cast<size_t>(sr))
                    worker_u8_ptrs.resize(static_cast<size_t>(sr));
                if (worker_gate_buf.size() < static_cast<size_t>(sr))
                    worker_gate_buf.resize(static_cast<size_t>(sr));
                if (worker_up_buf.size() < static_cast<size_t>(sr))
                    worker_up_buf.resize(static_cast<size_t>(sr));

                const Q8_1Block **in_rows = worker_row_ptrs.data();
                const int16_t **in_low_rows = router_low_ptr ? worker_low_ptrs.data() : nullptr;
                const float **in_scale_rows = router_scale_ptr ? worker_scale_ptrs.data() : nullptr;
                const uint8_t **in_u8_rows = router_u8_ptr ? worker_u8_ptrs.data() : nullptr;
                for (int r = 0; r < sr; ++r)
                {
                    const int unique_row = row_idx_ptr[base_route + r];
                    const size_t blk_off =
                        static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                    in_rows[r] = unique_router_q8 + blk_off;
                    if (in_low_rows)
                        in_low_rows[r] = router_low_ptr + blk_off;
                    if (in_scale_rows)
                        in_scale_rows[r] = router_scale_ptr + blk_off;
                    if (in_u8_rows)
                        in_u8_rows[r] = router_u8_ptr + blk_off * 32u;
                }
                const PrefillRowAuxViews gu_aux{in_low_rows, in_scale_rows, in_u8_rows};

                auto *gate_buf = reinterpret_cast<float (*)[kChunkCols]>(worker_gate_buf.data());
                auto *up_buf = reinterpret_cast<float (*)[kChunkCols]>(worker_up_buf.data());
                const auto purpose = down_desc_ptr[static_cast<size_t>(e)].purpose;
                const auto &g_info = gate_info_ptr[static_cast<size_t>(e)];
                const auto &u_info = up_info_ptr[static_cast<size_t>(e)];
                const int hb = task.hot_band_idx;
#if LLAMINAR_COMPILED_WITH_AMX
                if (hb >= 0 && hb_amx_ptr[hb].gu_amx)
                {
                    const auto *const p1_view = &hb_gu_views_ptr[hb];
                    runStripChunkOrderedArbitraryRows(g_info, in_rows, sr, gate_buf, chunk, cols, isa, purpose, gu_aux, p1_view);
                    runStripChunkOrderedArbitraryRows(u_info, in_rows, sr, up_buf, chunk, cols, isa, purpose, gu_aux, p1_view);
                }
                else
#endif
                {
                    runStripChunkOrderedArbitraryRows(g_info, in_rows, sr, gate_buf, chunk, cols, isa, purpose, gu_aux);
                    runStripChunkOrderedArbitraryRows(u_info, in_rows, sr, up_buf, chunk, cols, isa, purpose, gu_aux);
                }

                const int q8_chunk_offset = chunk * 2;
                for (int r = 0; r < sr; ++r)
                {
                    const size_t act_off =
                        static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row) +
                        static_cast<size_t>(q8_chunk_offset);
                    quantizeSwiGLUChunkToQ8(
                        gate_buf[r], up_buf[r], activation_q8 + act_off, cols, swiglu_policy, isa, swiglu_limit,
                        act_low_ptr ? (act_low_ptr + act_off) : nullptr,
                        act_scale_ptr ? (act_scale_ptr + act_off) : nullptr,
                        act_u8_ptr ? (act_u8_ptr + act_off * 32u) : nullptr);
                }

                if (band_gu_rem_ptr[hb].fetch_sub(1, std::memory_order_acq_rel) == 1)
                {
#if LLAMINAR_COMPILED_WITH_AMX
                    const auto &hm = hb_amx_ptr[hb];
                    if (hm.dn_amx)
                    {
                        const auto &d_desc_hb = down_desc_ptr[static_cast<size_t>(hm.expert_idx)];
                        const int exp_base = expert_begins_ptr[static_cast<size_t>(hm.expert_idx)];
                        const bool input_is_act =
                            (d_desc_hb.input_q8 ==
                             activation_q8 + static_cast<size_t>(exp_base) * static_cast<size_t>(activation_blocks_per_row));
                        const Q8_1Block *const swiglu_base =
                            d_desc_hb.input_q8 + static_cast<size_t>(hm.strip_begin) * static_cast<size_t>(activation_blocks_per_row);
                        const int16_t *const low_base =
                            (hm.dn_need_low && input_is_act && act_low_ptr)
                                ? (act_low_ptr + static_cast<size_t>(exp_base + hm.strip_begin) * static_cast<size_t>(activation_blocks_per_row))
                                : nullptr;
                        const float *const scale_base =
                            (input_is_act && act_scale_ptr)
                                ? (act_scale_ptr + static_cast<size_t>(exp_base + hm.strip_begin) * static_cast<size_t>(activation_blocks_per_row))
                                : nullptr;
                        const int nt = (hm.strip_rows + 15) >> 4;
                        int8_t *const dst_a = hb_dn_a_ptr + hm.dn_blk_off * 512u;
                        float *const dst_sa = hb_dn_sa_ptr + hm.dn_blk_off * 16u;
                        float *const dst_sf = hm.dn_need_sum ? (hb_dn_sf_ptr + hm.dn_blk_off * 16u) : nullptr;
                        float *const dst_ssa = hm.dn_need_sum ? (hb_dn_ssa_ptr + hm.dn_blk_off * 16u) : nullptr;
                        int32_t *const dst_s0 = hm.dn_need_low ? (hb_dn_s0_ptr + hm.dn_blk_off * 16u) : nullptr;
                        int32_t *const dst_s1 = hm.dn_need_low ? (hb_dn_s1_ptr + hm.dn_blk_off * 16u) : nullptr;
                        for (int t = 0; t < nt; ++t)
                        {
                            const int r0 = t * 16;
                            const int tr = std::min(16, hm.strip_rows - r0);
                            const size_t src_off = static_cast<size_t>(r0) * static_cast<size_t>(activation_blocks_per_row);
                            const size_t dst_blk = static_cast<size_t>(t) * static_cast<size_t>(hm.dn_k_blocks);
                            codebook_panels_amx::packAMXContiguousTile(
                                swiglu_base + src_off,
                                low_base ? (low_base + src_off) : nullptr,
                                scale_base ? (scale_base + src_off) : nullptr,
                                tr, hm.dn_k_blocks, static_cast<size_t>(activation_blocks_per_row),
                                dst_a + dst_blk * 512u,
                                dst_sa + dst_blk * 16u,
                                dst_sf ? (dst_sf + dst_blk * 16u) : nullptr,
                                dst_ssa ? (dst_ssa + dst_blk * 16u) : nullptr,
                                dst_s0 ? (dst_s0 + dst_blk * 16u) : nullptr,
                                dst_s1 ? (dst_s1 + dst_blk * 16u) : nullptr);
                        }
                        hb_dn_views_ptr[hb] = codebook_panels_amx::PrepackedAMXInputView{
                            dst_a, dst_sa, dst_sf, dst_ssa, dst_s0, dst_s1, hm.strip_rows, hm.dn_k_blocks, 0};
                    }
#endif
                    while (qs->publish_lock.test_and_set(std::memory_order_acquire))
                        cpuSpinPause();
                    const size_t tail = qs->ready_down_avail.load(std::memory_order_relaxed);
                    const int d_beg = hb_down_beg_ptr[hb];
                    const int d_cnt = hb_down_cnt_ptr[hb];
                    for (int i = 0; i < d_cnt; ++i)
                        ready_down_ptr[tail + static_cast<size_t>(i)] = d_beg + i;
                    qs->ready_down_avail.store(tail + static_cast<size_t>(d_cnt), std::memory_order_release);
                    qs->publish_lock.clear(std::memory_order_release);
                }
            };

            auto exec_hot_down = [&](const HybridPhase2Task &task) noexcept {
                const int e = task.expert_idx;
                const int sr = task.strip_rows;
                const auto &d_desc = down_desc_ptr[static_cast<size_t>(e)];
                const auto &d_info = down_info_ptr[static_cast<size_t>(e)];
                const int expert_base_route = expert_begins_ptr[static_cast<size_t>(e)];
                const bool input_is_act =
                    (d_desc.input_q8 ==
                     activation_q8 + static_cast<size_t>(expert_base_route) * static_cast<size_t>(activation_blocks_per_row));
                const bool use_act_low = input_is_act && (act_low_ptr != nullptr);
                const bool use_act_scale = input_is_act && (act_scale_ptr != nullptr);
                const bool use_act_u8 = input_is_act && (act_u8_ptr != nullptr);
                if (worker_row_ptrs.size() < static_cast<size_t>(sr))
                    worker_row_ptrs.resize(static_cast<size_t>(sr));
                if (use_act_low && worker_low_ptrs.size() < static_cast<size_t>(sr))
                    worker_low_ptrs.resize(static_cast<size_t>(sr));
                if (use_act_scale && worker_scale_ptrs.size() < static_cast<size_t>(sr))
                    worker_scale_ptrs.resize(static_cast<size_t>(sr));
                if (use_act_u8 && worker_u8_ptrs.size() < static_cast<size_t>(sr))
                    worker_u8_ptrs.resize(static_cast<size_t>(sr));
                if (worker_out_buf.size() < static_cast<size_t>(sr))
                    worker_out_buf.resize(static_cast<size_t>(sr));
                const Q8_1Block *const swiglu_base =
                    d_desc.input_q8 + static_cast<size_t>(task.strip_begin) * static_cast<size_t>(activation_blocks_per_row);
                const Q8_1Block **swiglu_rows = worker_row_ptrs.data();
                const int16_t **swiglu_low_rows = use_act_low ? worker_low_ptrs.data() : nullptr;
                const float **swiglu_scale_rows = use_act_scale ? worker_scale_ptrs.data() : nullptr;
                const uint8_t **swiglu_u8_rows = use_act_u8 ? worker_u8_ptrs.data() : nullptr;
                for (int r = 0; r < sr; ++r)
                {
                    swiglu_rows[r] = swiglu_base + static_cast<size_t>(r) * static_cast<size_t>(activation_blocks_per_row);
                    const size_t act_blk =
                        static_cast<size_t>(expert_base_route + task.strip_begin + r) *
                        static_cast<size_t>(activation_blocks_per_row);
                    if (swiglu_low_rows)
                        swiglu_low_rows[r] = act_low_ptr + act_blk;
                    if (swiglu_scale_rows)
                        swiglu_scale_rows[r] = act_scale_ptr + act_blk;
                    if (swiglu_u8_rows)
                        swiglu_u8_rows[r] = act_u8_ptr + act_blk * 32u;
                }
                const PrefillRowAuxViews dn_aux{swiglu_low_rows, swiglu_scale_rows, swiglu_u8_rows};
                auto *out_buf = reinterpret_cast<float (*)[kChunkCols]>(worker_out_buf.data());
                auto run_hot_dn_chunks = [&](const codebook_panels_amx::PrepackedAMXInputView *pre) noexcept {
                    for (int c_off = 0; c_off < task.chunk_count; ++c_off)
                    {
                        const int chunk = task.chunk_begin + c_off;
                        const int cols = std::min(kChunkCols, hidden_width - chunk * kChunkCols);
                        runStripChunkOrderedArbitraryRows(
                            d_info, swiglu_rows, sr, out_buf, chunk, cols, isa, d_desc.purpose, dn_aux, pre);
                        const int col_offset = chunk * kChunkCols;
                        for (int r = 0; r < sr; ++r)
                        {
                            float *dst = d_desc.output_rows.rowAddress(
                                             d_desc.output, d_desc.ldc, static_cast<size_t>(task.strip_begin + r)) +
                                         col_offset;
                            std::memcpy(dst, out_buf[r], static_cast<size_t>(cols) * sizeof(float));
                        }
                    }
                };
#if LLAMINAR_COMPILED_WITH_AMX
                if (task.hot_band_idx >= 0 && hb_amx_ptr[task.hot_band_idx].dn_amx)
                {
                    run_hot_dn_chunks(&hb_dn_views_ptr[task.hot_band_idx]);
                    return;
                }
#endif
                run_hot_dn_chunks(nullptr);
            };

            auto exec_cold_expert = [&](const HybridPhase2Task &task) noexcept {
                const int e = task.expert_idx;
                const int sr = task.strip_rows;
                const auto &d_desc = down_desc_ptr[static_cast<size_t>(e)];
                const auto &d_info = down_info_ptr[static_cast<size_t>(e)];
                const int base_route = expert_begins_ptr[static_cast<size_t>(e)];
                const Q8_1Block *in_rows[kStripMaxRows];
                const int16_t *in_low_rows[kStripMaxRows];
                const float *in_scale_rows[kStripMaxRows];
                const uint8_t *in_u8_rows[kStripMaxRows];
                for (int r = 0; r < sr; ++r)
                {
                    const int unique_row = row_idx_ptr[base_route + r];
                    const size_t blk_off =
                        static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                    in_rows[r] = unique_router_q8 + blk_off;
                    if (router_low_ptr)
                        in_low_rows[r] = router_low_ptr + blk_off;
                    if (router_scale_ptr)
                        in_scale_rows[r] = router_scale_ptr + blk_off;
                    if (router_u8_ptr)
                        in_u8_rows[r] = router_u8_ptr + blk_off * 32u;
                }
                const PrefillRowAuxViews gu_aux{
                    router_low_ptr ? in_low_rows : nullptr,
                    router_scale_ptr ? in_scale_rows : nullptr,
                    router_u8_ptr ? in_u8_rows : nullptr,
                };
                alignas(64) float gate_buf[kStripMaxRows][kChunkCols];
                alignas(64) float up_buf[kStripMaxRows][kChunkCols];
                const auto &g_info = gate_info_ptr[static_cast<size_t>(e)];
                const auto &u_info = up_info_ptr[static_cast<size_t>(e)];
                auto run_cold_gu = [&](const codebook_panels_amx::PrepackedAMXInputView *gu_pre) noexcept {
                    for (int chunk = 0; chunk < gate_n_chunks; ++chunk)
                    {
                        const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
                        runStripChunkOrdered(g_info, in_rows, sr, gate_buf, chunk, cols, isa, d_desc.purpose, gu_aux, gu_pre);
                        runStripChunkOrdered(u_info, in_rows, sr, up_buf, chunk, cols, isa, d_desc.purpose, gu_aux, gu_pre);
                        const int q8_chunk_offset = chunk * 2;
                        for (int r = 0; r < sr; ++r)
                        {
                            const size_t act_off =
                                static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row) +
                                static_cast<size_t>(q8_chunk_offset);
                            quantizeSwiGLUChunkToQ8(
                                gate_buf[r], up_buf[r], activation_q8 + act_off, cols, swiglu_policy, isa, swiglu_limit,
                                act_low_ptr ? (act_low_ptr + act_off) : nullptr,
                                act_scale_ptr ? (act_scale_ptr + act_off) : nullptr,
                                act_u8_ptr ? (act_u8_ptr + act_off * 32u) : nullptr);
                        }
                    }
                };
#if LLAMINAR_COMPILED_WITH_AMX
                thread_local ThreadAMXPrepackScratch tl_cold_pre;
                const bool g_amx = g_info.packed &&
                    codebook_panels_amx::canUseCodebookPanelAMX(*g_info.packed, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*g_info.packed);
                const bool u_amx = u_info.packed &&
                    codebook_panels_amx::canUseCodebookPanelAMX(*u_info.packed, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*u_info.packed);
                if (g_amx || u_amx)
                {
                    const bool need_low =
                        (g_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*g_info.packed)) ||
                        (u_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*u_info.packed));
                    const bool need_sum =
                        (g_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*g_info.packed)) ||
                        (u_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*u_info.packed));
                    const auto gu_view = tl_cold_pre.pack(
                        in_rows, gu_aux.low_sum_ptrs, gu_aux.scale_ptrs, sr,
                        std::max(g_info.k_blocks, u_info.k_blocks), need_low, need_sum);
                    run_cold_gu(&gu_view);
                }
                else
#endif
                {
                    run_cold_gu(nullptr);
                }
                const Q8_1Block *swiglu_rows[kStripMaxRows];
                const int16_t *swiglu_low_rows[kStripMaxRows];
                const float *swiglu_scale_rows[kStripMaxRows];
                const uint8_t *swiglu_u8_rows[kStripMaxRows];
                const bool input_is_act =
                    (d_desc.input_q8 ==
                     activation_q8 + static_cast<size_t>(base_route) * static_cast<size_t>(activation_blocks_per_row));
                const bool use_act_low = input_is_act && (act_low_ptr != nullptr);
                const bool use_act_scale = input_is_act && (act_scale_ptr != nullptr);
                const bool use_act_u8 = input_is_act && (act_u8_ptr != nullptr);
                for (int r = 0; r < sr; ++r)
                {
                    swiglu_rows[r] = d_desc.input_q8 + static_cast<size_t>(r) * static_cast<size_t>(activation_blocks_per_row);
                    const size_t act_blk =
                        static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row);
                    if (use_act_low)
                        swiglu_low_rows[r] = act_low_ptr + act_blk;
                    if (use_act_scale)
                        swiglu_scale_rows[r] = act_scale_ptr + act_blk;
                    if (use_act_u8)
                        swiglu_u8_rows[r] = act_u8_ptr + act_blk * 32u;
                }
                const PrefillRowAuxViews dn_aux{
                    use_act_low ? swiglu_low_rows : nullptr,
                    use_act_scale ? swiglu_scale_rows : nullptr,
                    use_act_u8 ? swiglu_u8_rows : nullptr,
                };
                alignas(64) float out_buf[kStripMaxRows][kChunkCols];
                auto run_cold_dn = [&](const codebook_panels_amx::PrepackedAMXInputView *dn_pre) noexcept {
                    for (int chunk = 0; chunk < down_n_chunks; ++chunk)
                    {
                        const int cols = std::min(kChunkCols, hidden_width - chunk * kChunkCols);
                        runStripChunkOrdered(d_info, swiglu_rows, sr, out_buf, chunk, cols, isa, d_desc.purpose, dn_aux, dn_pre);
                        const int col_offset = chunk * kChunkCols;
                        for (int r = 0; r < sr; ++r)
                        {
                            float *dst = d_desc.output_rows.rowAddress(d_desc.output, d_desc.ldc, static_cast<size_t>(r)) +
                                         col_offset;
                            std::memcpy(dst, out_buf[r], static_cast<size_t>(cols) * sizeof(float));
                        }
                    }
                };
#if LLAMINAR_COMPILED_WITH_AMX
                if (d_info.packed &&
                    codebook_panels_amx::canUseCodebookPanelAMX(*d_info.packed, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*d_info.packed))
                {
                    codebook_panels_amx::PrepackedAMXInputView dn_view{};
                    const codebook_panels_amx::PrepackedAMXInputView *dn_pre = nullptr;
                    if (down_n_chunks >= 2)
                    {
                        dn_view = tl_cold_pre.pack(
                            swiglu_rows, dn_aux.low_sum_ptrs, dn_aux.scale_ptrs, sr, d_info.k_blocks,
                            codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*d_info.packed),
                            codebook_panels_amx::codebookPanelNeedsSumAMX(*d_info.packed));
                        dn_pre = &dn_view;
                    }
                    run_cold_dn(dn_pre);
                    return;
                }
#endif
                run_cold_dn(nullptr);
            };

            for (;;)
            {
                // Priority 1: Hot Gate/Up (unlocks Hot Down as soon as each hot band finishes).
                if (qs->next_p1.load(std::memory_order_relaxed) < n_phase1)
                {
                    const size_t p1 = qs->next_p1.fetch_add(1, std::memory_order_relaxed);
                    if (p1 < n_phase1)
                    {
                        exec_phase1(phase1_ptr[p1]);
                        continue;
                    }
                }

                // Priority 2: Ready Hot Down (acquire-reads ready_down_avail -> guarantees visibility).
                size_t rd = qs->next_ready_down.load(std::memory_order_relaxed);
                const size_t avail = qs->ready_down_avail.load(std::memory_order_acquire);
                if (rd < avail)
                {
                    if (qs->next_ready_down.compare_exchange_weak(
                            rd, rd + 1, std::memory_order_relaxed, std::memory_order_relaxed))
                    {
                        exec_hot_down(hot_down_ptr[ready_down_ptr[rd]]);
                        continue;
                    }
                    continue;
                }

                // Priority 3: Independent Cold/Medium Whole-Expert tasks (0 barrier stall!).
                if (qs->next_cold.load(std::memory_order_relaxed) < n_cold)
                {
                    const size_t ci = qs->next_cold.fetch_add(1, std::memory_order_relaxed);
                    if (ci < n_cold)
                    {
                        exec_cold_expert(cold_ptr[ci]);
                        continue;
                    }
                }

                // Done once all P1, Cold, and Hot Down tasks have been claimed.
                if (qs->next_p1.load(std::memory_order_relaxed) >= n_phase1 &&
                    qs->next_cold.load(std::memory_order_relaxed) >= n_cold &&
                    qs->next_ready_down.load(std::memory_order_acquire) >= n_hot_down)
                    break;
                cpuSpinPause();
            }
        };
        OMP_WORKSHARE_REGION(run_hybrid_team);
        }
    }
    else if (schedule == GroupedExpertSchedule::WholeExperts)
    {
        single_pass_tasks.clear();
        bool any_q6k_gu = false;
        bool any_q6k_down = false;
        bool any_scale_gu = false;
        bool any_scale_down = false;
        bool any_q8_gu = false;
        bool any_q8_down = false;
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
#if defined(__AVX2__)
            if (can_use_team_aux && isa >= ISALevel::AVX2 && down_descriptors[e].purpose == ProjectionRowsPurpose::Prefill)
            {
                if (matrixNeedsPrefillLowSumAuxX86(gate_info[e], isa) || matrixNeedsPrefillLowSumAuxX86(up_info[e], isa))
                    any_q6k_gu = true;
                if (matrixNeedsPrefillLowSumAuxX86(down_info[e], isa))
                    any_q6k_down = true;
                if (matrixNeedsPrefillScaleAuxX86(gate_info[e], isa) || matrixNeedsPrefillScaleAuxX86(up_info[e], isa))
                    any_scale_gu = true;
                if (matrixNeedsPrefillScaleAuxX86(down_info[e], isa))
                    any_scale_down = true;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (isa >= ISALevel::AVX512)
                {
                    if (matrixNeedsPrefillU8AuxX86(gate_info[e], isa) || matrixNeedsPrefillU8AuxX86(up_info[e], isa))
                        any_q8_gu = true;
                    if (matrixNeedsPrefillU8AuxX86(down_info[e], isa))
                        any_q8_down = true;
                }
#endif
            }
#endif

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

        int16_t *router_low_ptr = nullptr;
        int16_t *act_low_ptr = nullptr;
        float *router_scale_ptr = nullptr;
        float *act_scale_ptr = nullptr;
        uint8_t *router_u8_ptr = nullptr;
        uint8_t *act_u8_ptr = nullptr;
#if defined(__AVX2__)
        const size_t router_need = static_cast<size_t>(unique_router_rows) * static_cast<size_t>(router_q8_blocks_per_row);
        const size_t act_need = static_cast<size_t>(route_rows) * static_cast<size_t>(activation_blocks_per_row);
        if (any_q6k_gu)
        {
            if (router_low_half_sums.size() < router_need)
                router_low_half_sums.resize(router_need);
            router_low_ptr = router_low_half_sums.data();
        }
        if (any_q6k_down)
        {
            if (act_low_half_sums.size() < act_need)
                act_low_half_sums.resize(act_need);
            act_low_ptr = act_low_half_sums.data();
        }
        if (any_scale_gu)
        {
            if (router_scales_buf.size() < router_need)
                router_scales_buf.resize(router_need);
            router_scale_ptr = router_scales_buf.data();
        }
        if (any_scale_down)
        {
            if (act_scales_buf.size() < act_need)
                act_scales_buf.resize(act_need);
            act_scale_ptr = act_scales_buf.data();
        }
        if (any_q8_gu)
        {
            if (router_u8_buf.size() < router_need * 32u)
                router_u8_buf.resize(router_need * 32u);
            router_u8_ptr = router_u8_buf.data();
        }
        if (any_q8_down)
        {
            if (act_u8_buf.size() < act_need * 32u)
                act_u8_buf.resize(act_need * 32u);
            act_u8_ptr = act_u8_buf.data();
        }
#else
        (void)any_q6k_gu;
        (void)any_q6k_down;
        (void)any_scale_gu;
        (void)any_scale_down;
        (void)any_q8_gu;
        (void)any_q8_down;
#endif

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
#if LLAMINAR_COMPILED_WITH_AMX
            codebook_panels_amx::AMXWorkerRegionGuard sp_amx_guard;
#endif
#if defined(__AVX2__)
            if (router_low_ptr || router_scale_ptr || router_u8_ptr)
            {
#pragma omp for schedule(static)
                for (int row = 0; row < unique_router_rows; ++row)
                {
                    const size_t blk_off =
                        static_cast<size_t>(row) * static_cast<size_t>(router_q8_blocks_per_row);
                    populateRouterAuxRowX86(
                        unique_router_q8 + blk_off, router_q8_blocks_per_row,
                        router_low_ptr ? (router_low_ptr + blk_off) : nullptr,
                        router_scale_ptr ? (router_scale_ptr + blk_off) : nullptr,
                        router_u8_ptr ? (router_u8_ptr + blk_off * 32u) : nullptr);
                }
            }
#endif
#pragma omp for schedule(dynamic, 1)
            for (size_t t = 0; t < n_tasks; ++t)
            {
                const auto &task = tasks_ptr[t];
                const int e = task.expert_idx;
                const int sr = task.strip_rows;
                const int expert_base_route = expert_begins_ptr[static_cast<size_t>(e)];
                const int base_route = expert_base_route + task.strip_begin;

                const Q8_1Block *in_rows[kStripMaxRows];
                const int16_t *in_low_rows[kStripMaxRows];
                const float *in_scale_rows[kStripMaxRows];
                const uint8_t *in_u8_rows[kStripMaxRows];
                for (int r = 0; r < sr; ++r)
                {
                    const int unique_row = row_idx_ptr[base_route + r];
                    const size_t blk_off =
                        static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                    in_rows[r] = unique_router_q8 + blk_off;
                    if (router_low_ptr)
                        in_low_rows[r] = router_low_ptr + blk_off;
                    if (router_scale_ptr)
                        in_scale_rows[r] = router_scale_ptr + blk_off;
                    if (router_u8_ptr)
                        in_u8_rows[r] = router_u8_ptr + blk_off * 32u;
                }
                const PrefillRowAuxViews gu_aux{
                    router_low_ptr ? in_low_rows : nullptr,
                    router_scale_ptr ? in_scale_rows : nullptr,
                    router_u8_ptr ? in_u8_rows : nullptr,
                };

                alignas(64) float gate_buf[kStripMaxRows][kChunkCols];
                alignas(64) float up_buf[kStripMaxRows][kChunkCols];
                const auto &g_info = gate_info_ptr[static_cast<size_t>(e)];
                const auto &u_info = up_info_ptr[static_cast<size_t>(e)];
                auto run_sp_gu = [&](const codebook_panels_amx::PrepackedAMXInputView *sp_gu_pre) noexcept {
                    for (int chunk = 0; chunk < gate_n_chunks; ++chunk)
                    {
                        const int cols = std::min(kChunkCols, intermediate - chunk * kChunkCols);
                        const auto purpose = down_desc_ptr[static_cast<size_t>(e)].purpose;
                        runStripChunkOrdered(g_info, in_rows, sr, gate_buf, chunk, cols, isa, purpose, gu_aux, sp_gu_pre);
                        runStripChunkOrdered(u_info, in_rows, sr, up_buf, chunk, cols, isa, purpose, gu_aux, sp_gu_pre);

                        const int q8_chunk_offset = chunk * 2;
                        for (int r = 0; r < sr; ++r)
                        {
                            const size_t act_off =
                                static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row) +
                                static_cast<size_t>(q8_chunk_offset);
                            quantizeSwiGLUChunkToQ8(
                                gate_buf[r], up_buf[r], activation_q8 + act_off, cols, swiglu_policy, isa, swiglu_limit,
                                act_low_ptr ? (act_low_ptr + act_off) : nullptr,
                                act_scale_ptr ? (act_scale_ptr + act_off) : nullptr,
                                act_u8_ptr ? (act_u8_ptr + act_off * 32u) : nullptr);
                        }
                    }
                };
#if LLAMINAR_COMPILED_WITH_AMX
                thread_local ThreadAMXPrepackScratch tl_sp_pre;
                const bool g_amx = g_info.packed &&
                    codebook_panels_amx::canUseCodebookPanelAMX(*g_info.packed, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*g_info.packed);
                const bool u_amx = u_info.packed &&
                    codebook_panels_amx::canUseCodebookPanelAMX(*u_info.packed, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*u_info.packed);
                if (g_amx || u_amx)
                {
                    const bool need_low =
                        (g_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*g_info.packed)) ||
                        (u_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*u_info.packed));
                    const bool need_sum =
                        (g_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*g_info.packed)) ||
                        (u_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*u_info.packed));
                    const auto sp_gu_view = tl_sp_pre.pack(
                        in_rows, gu_aux.low_sum_ptrs, gu_aux.scale_ptrs, sr,
                        std::max(g_info.k_blocks, u_info.k_blocks), need_low, need_sum);
                    run_sp_gu(&sp_gu_view);
                }
                else
#endif
                {
                    run_sp_gu(nullptr);
                }

                // Down consumes the exact freshly published L1d-hot Q8_1 rows immediately.
                const auto &d_desc = down_desc_ptr[static_cast<size_t>(e)];
                const auto &d_info = down_info_ptr[static_cast<size_t>(e)];
                const bool input_is_act =
                    (d_desc.input_q8 ==
                     activation_q8 + static_cast<size_t>(expert_base_route) * static_cast<size_t>(activation_blocks_per_row));
                const bool use_act_low = input_is_act && (act_low_ptr != nullptr);
                const bool use_act_scale = input_is_act && (act_scale_ptr != nullptr);
                const bool use_act_u8 = input_is_act && (act_u8_ptr != nullptr);
                const Q8_1Block *const swiglu_base =
                    d_desc.input_q8 + static_cast<size_t>(task.strip_begin) * static_cast<size_t>(activation_blocks_per_row);
                const Q8_1Block *swiglu_rows[kStripMaxRows];
                const int16_t *swiglu_low_rows[kStripMaxRows];
                const float *swiglu_scale_rows[kStripMaxRows];
                const uint8_t *swiglu_u8_rows[kStripMaxRows];
                for (int r = 0; r < sr; ++r)
                {
                    swiglu_rows[r] = swiglu_base + static_cast<size_t>(r) * static_cast<size_t>(activation_blocks_per_row);
                    const size_t act_blk =
                        static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row);
                    if (use_act_low)
                        swiglu_low_rows[r] = act_low_ptr + act_blk;
                    if (use_act_scale)
                        swiglu_scale_rows[r] = act_scale_ptr + act_blk;
                    if (use_act_u8)
                        swiglu_u8_rows[r] = act_u8_ptr + act_blk * 32u;
                }
                const PrefillRowAuxViews dn_aux{
                    use_act_low ? swiglu_low_rows : nullptr,
                    use_act_scale ? swiglu_scale_rows : nullptr,
                    use_act_u8 ? swiglu_u8_rows : nullptr,
                };

                alignas(64) float out_buf[kStripMaxRows][kChunkCols];
                auto run_sp_dn = [&](const codebook_panels_amx::PrepackedAMXInputView *sp_dn_pre) noexcept {
                    for (int chunk = 0; chunk < down_n_chunks; ++chunk)
                    {
                        const int cols = std::min(kChunkCols, hidden_width - chunk * kChunkCols);
                        runStripChunkOrdered(d_info, swiglu_rows, sr, out_buf, chunk, cols, isa, d_desc.purpose, dn_aux, sp_dn_pre);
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
                };
#if LLAMINAR_COMPILED_WITH_AMX
                if (d_info.packed &&
                    codebook_panels_amx::canUseCodebookPanelAMX(*d_info.packed, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*d_info.packed))
                {
                    codebook_panels_amx::PrepackedAMXInputView sp_dn_view{};
                    const codebook_panels_amx::PrepackedAMXInputView *sp_dn_pre = nullptr;
                    if (down_n_chunks >= 2)
                    {
                        sp_dn_view = tl_sp_pre.pack(
                            swiglu_rows, dn_aux.low_sum_ptrs, dn_aux.scale_ptrs, sr, d_info.k_blocks,
                            codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*d_info.packed),
                            codebook_panels_amx::codebookPanelNeedsSumAMX(*d_info.packed));
                        sp_dn_pre = &sp_dn_view;
                    }
                    run_sp_dn(sp_dn_pre);
                }
                else
#endif
                {
                    run_sp_dn(nullptr);
                }
            }
        };
        OMP_WORKSHARE_REGION(run_single_pass);
    }
    else if (schedule == GroupedExpertSchedule::StandaloneRows)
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
    else if (schedule == GroupedExpertSchedule::BalancedColumns)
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
        // Down takes five chunks per task, or fewer if that would leave less than four tasks per worker.
        const int down_group = std::clamp(static_cast<int>(num_experts) * down_n_chunks / (4 * workers), 1, 5);

        bool any_q6k_gu = false;
        bool any_q6k_down = false;
        bool any_scale_gu = false;
        bool any_scale_down = false;
        bool any_q8_gu = false;
        bool any_q8_down = false;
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
#if defined(__AVX2__)
            if (can_use_team_aux && isa >= ISALevel::AVX2 && down_descriptors[e].purpose == ProjectionRowsPurpose::Prefill)
            {
                if (matrixNeedsPrefillLowSumAuxX86(gate_info[e], isa) || matrixNeedsPrefillLowSumAuxX86(up_info[e], isa))
                    any_q6k_gu = true;
                if (matrixNeedsPrefillLowSumAuxX86(down_info[e], isa))
                    any_q6k_down = true;
                if (matrixNeedsPrefillScaleAuxX86(gate_info[e], isa) || matrixNeedsPrefillScaleAuxX86(up_info[e], isa))
                    any_scale_gu = true;
                if (matrixNeedsPrefillScaleAuxX86(down_info[e], isa))
                    any_scale_down = true;
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (isa >= ISALevel::AVX512)
                {
                    if (matrixNeedsPrefillU8AuxX86(gate_info[e], isa) || matrixNeedsPrefillU8AuxX86(up_info[e], isa))
                        any_q8_gu = true;
                    if (matrixNeedsPrefillU8AuxX86(down_info[e], isa))
                        any_q8_down = true;
                }
#endif
            }
#endif

            const int rows = down_descriptors[e].rows;
            for (int strip_begin = 0; strip_begin < rows; strip_begin += kStripMaxRows)
            {
                const int strip_rows = std::min(kStripMaxRows, rows - strip_begin);
                for (int c = 0; c < gate_n_chunks; ++c)
                    phase1_tasks.push_back({static_cast<int>(e), c, strip_begin, strip_rows});
                for (int c = 0; c < down_n_chunks; c += down_group)
                    phase2_tasks.push_back({static_cast<int>(e), c, std::min(down_group, down_n_chunks - c), strip_begin, strip_rows});
            }
            row_cursor += rows;
        }

        // LPT ordering: schedule heavy strips first so dynamic worksharing finishes evenly.
        std::stable_sort(phase1_tasks.begin(), phase1_tasks.end(),
            [](const Phase1StripTask &a, const Phase1StripTask &b) { return a.strip_rows > b.strip_rows; });
        std::stable_sort(phase2_tasks.begin(), phase2_tasks.end(),
            [](const Phase2StripTask &a, const Phase2StripTask &b) { return a.strip_rows > b.strip_rows; });

        int16_t *router_low_ptr = nullptr;
        int16_t *act_low_ptr = nullptr;
        float *router_scale_ptr = nullptr;
        float *act_scale_ptr = nullptr;
        uint8_t *router_u8_ptr = nullptr;
        uint8_t *act_u8_ptr = nullptr;
#if defined(__AVX2__)
        const size_t router_need = static_cast<size_t>(unique_router_rows) * static_cast<size_t>(router_q8_blocks_per_row);
        const size_t act_need = static_cast<size_t>(route_rows) * static_cast<size_t>(activation_blocks_per_row);
        if (any_q6k_gu)
        {
            if (router_low_half_sums.size() < router_need)
                router_low_half_sums.resize(router_need);
            router_low_ptr = router_low_half_sums.data();
        }
        if (any_q6k_down)
        {
            if (act_low_half_sums.size() < act_need)
                act_low_half_sums.resize(act_need);
            act_low_ptr = act_low_half_sums.data();
        }
        if (any_scale_gu)
        {
            if (router_scales_buf.size() < router_need)
                router_scales_buf.resize(router_need);
            router_scale_ptr = router_scales_buf.data();
        }
        if (any_scale_down)
        {
            if (act_scales_buf.size() < act_need)
                act_scales_buf.resize(act_need);
            act_scale_ptr = act_scales_buf.data();
        }
        if (any_q8_gu)
        {
            if (router_u8_buf.size() < router_need * 32u)
                router_u8_buf.resize(router_need * 32u);
            router_u8_ptr = router_u8_buf.data();
        }
        if (any_q8_down)
        {
            if (act_u8_buf.size() < act_need * 32u)
                act_u8_buf.resize(act_need * 32u);
            act_u8_ptr = act_u8_buf.data();
        }
#else
        (void)any_q6k_gu;
        (void)any_q6k_down;
        (void)any_scale_gu;
        (void)any_scale_down;
        (void)any_q8_gu;
        (void)any_q8_down;
#endif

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
#if LLAMINAR_COMPILED_WITH_AMX
            codebook_panels_amx::AMXWorkerRegionGuard ft_amx_guard;
#endif
#if defined(__AVX2__)
            if (router_low_ptr || router_scale_ptr || router_u8_ptr)
            {
#pragma omp for schedule(static)
                for (int row = 0; row < unique_router_rows; ++row)
                {
                    const size_t blk_off =
                        static_cast<size_t>(row) * static_cast<size_t>(router_q8_blocks_per_row);
                    populateRouterAuxRowX86(
                        unique_router_q8 + blk_off, router_q8_blocks_per_row,
                        router_low_ptr ? (router_low_ptr + blk_off) : nullptr,
                        router_scale_ptr ? (router_scale_ptr + blk_off) : nullptr,
                        router_u8_ptr ? (router_u8_ptr + blk_off * 32u) : nullptr);
                }
            }
#endif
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
                const int16_t *in_low_rows[kStripMaxRows];
                const float *in_scale_rows[kStripMaxRows];
                const uint8_t *in_u8_rows[kStripMaxRows];
                for (int r = 0; r < sr; ++r)
                {
                    const int unique_row = row_idx_ptr[base_route + r];
                    const size_t blk_off =
                        static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                    in_rows[r] = unique_router_q8 + blk_off;
                    if (router_low_ptr)
                        in_low_rows[r] = router_low_ptr + blk_off;
                    if (router_scale_ptr)
                        in_scale_rows[r] = router_scale_ptr + blk_off;
                    if (router_u8_ptr)
                        in_u8_rows[r] = router_u8_ptr + blk_off * 32u;
                }
                const PrefillRowAuxViews gu_aux{
                    router_low_ptr ? in_low_rows : nullptr,
                    router_scale_ptr ? in_scale_rows : nullptr,
                    router_u8_ptr ? in_u8_rows : nullptr,
                };

                alignas(64) float gate_buf[kStripMaxRows][kChunkCols];
                alignas(64) float up_buf[kStripMaxRows][kChunkCols];
                const auto purpose = down_desc_ptr[static_cast<size_t>(e)].purpose;
                const auto &g_info = gate_info_ptr[static_cast<size_t>(e)];
                const auto &u_info = up_info_ptr[static_cast<size_t>(e)];
#if LLAMINAR_COMPILED_WITH_AMX
                thread_local ThreadAMXPrepackScratch tl_ft_pre;
                const bool g_amx = g_info.packed &&
                    codebook_panels_amx::canUseCodebookPanelAMX(*g_info.packed, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*g_info.packed);
                const bool u_amx = u_info.packed &&
                    codebook_panels_amx::canUseCodebookPanelAMX(*u_info.packed, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*u_info.packed);
                if (g_amx || u_amx)
                {
                    const bool need_low =
                        (g_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*g_info.packed)) ||
                        (u_amx && codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*u_info.packed));
                    const bool need_sum =
                        (g_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*g_info.packed)) ||
                        (u_amx && codebook_panels_amx::codebookPanelNeedsSumAMX(*u_info.packed));
                    const auto ft_gu_view = tl_ft_pre.pack(
                        in_rows, gu_aux.low_sum_ptrs, gu_aux.scale_ptrs, sr,
                        std::max(g_info.k_blocks, u_info.k_blocks), need_low, need_sum);
                    runStripChunkOrdered(g_info, in_rows, sr, gate_buf, chunk, cols, isa, purpose, gu_aux, &ft_gu_view);
                    runStripChunkOrdered(u_info, in_rows, sr, up_buf, chunk, cols, isa, purpose, gu_aux, &ft_gu_view);
                }
                else
#endif
                {
                    runStripChunkOrdered(g_info, in_rows, sr, gate_buf, chunk, cols, isa, purpose, gu_aux);
                    runStripChunkOrdered(u_info, in_rows, sr, up_buf, chunk, cols, isa, purpose, gu_aux);
                }

                const int q8_chunk_offset = chunk * 2;
                for (int r = 0; r < sr; ++r)
                {
                    const size_t act_off =
                        static_cast<size_t>(base_route + r) * static_cast<size_t>(activation_blocks_per_row) +
                        static_cast<size_t>(q8_chunk_offset);
                    quantizeSwiGLUChunkToQ8(
                        gate_buf[r], up_buf[r], activation_q8 + act_off, cols, swiglu_policy, isa, swiglu_limit,
                        act_low_ptr ? (act_low_ptr + act_off) : nullptr,
                        act_scale_ptr ? (act_scale_ptr + act_off) : nullptr,
                        act_u8_ptr ? (act_u8_ptr + act_off * 32u) : nullptr);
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
                const int expert_base_route = expert_begins_ptr[static_cast<size_t>(e)];
                const auto &d_desc = down_desc_ptr[static_cast<size_t>(e)];
                const auto &d_info = down_info_ptr[static_cast<size_t>(e)];
                const bool input_is_act =
                    (d_desc.input_q8 ==
                     activation_q8 + static_cast<size_t>(expert_base_route) * static_cast<size_t>(activation_blocks_per_row));
                const bool use_act_low = input_is_act && (act_low_ptr != nullptr);
                const bool use_act_scale = input_is_act && (act_scale_ptr != nullptr);
                const bool use_act_u8 = input_is_act && (act_u8_ptr != nullptr);
                const Q8_1Block *const swiglu_base =
                    d_desc.input_q8 + static_cast<size_t>(task.strip_begin) * static_cast<size_t>(activation_blocks_per_row);

                const Q8_1Block *swiglu_rows[kStripMaxRows];
                const int16_t *swiglu_low_rows[kStripMaxRows];
                const float *swiglu_scale_rows[kStripMaxRows];
                const uint8_t *swiglu_u8_rows[kStripMaxRows];
                for (int r = 0; r < sr; ++r)
                {
                    swiglu_rows[r] = swiglu_base + static_cast<size_t>(r) * static_cast<size_t>(activation_blocks_per_row);
                    const size_t act_blk =
                        static_cast<size_t>(expert_base_route + task.strip_begin + r) *
                        static_cast<size_t>(activation_blocks_per_row);
                    if (use_act_low)
                        swiglu_low_rows[r] = act_low_ptr + act_blk;
                    if (use_act_scale)
                        swiglu_scale_rows[r] = act_scale_ptr + act_blk;
                    if (use_act_u8)
                        swiglu_u8_rows[r] = act_u8_ptr + act_blk * 32u;
                }
                const PrefillRowAuxViews dn_aux{
                    use_act_low ? swiglu_low_rows : nullptr,
                    use_act_scale ? swiglu_scale_rows : nullptr,
                    use_act_u8 ? swiglu_u8_rows : nullptr,
                };

                alignas(64) float out_buf[kStripMaxRows][kChunkCols];
                auto run_ft_dn = [&](const codebook_panels_amx::PrepackedAMXInputView *dn_pre) noexcept {
                    for (int c_off = 0; c_off < task.chunk_count; ++c_off)
                    {
                        const int chunk = task.chunk_begin + c_off;
                        const int cols = std::min(kChunkCols, hidden_width - chunk * kChunkCols);
                        runStripChunkOrdered(d_info, swiglu_rows, sr, out_buf, chunk, cols, isa, d_desc.purpose, dn_aux, dn_pre);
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
                };
#if LLAMINAR_COMPILED_WITH_AMX
                thread_local ThreadAMXPrepackScratch tl_ft_dn_pre;
                if (d_info.packed &&
                    codebook_panels_amx::canUseCodebookPanelAMX(*d_info.packed, isa) &&
                    sr >= codebook_panels_amx::codebookPanelMinRowsAMX(*d_info.packed))
                {
                    codebook_panels_amx::PrepackedAMXInputView dn_view{};
                    const codebook_panels_amx::PrepackedAMXInputView *dn_pre = nullptr;
                    if (task.chunk_count >= 2)
                    {
                        dn_view = tl_ft_dn_pre.pack(
                            swiglu_rows, dn_aux.low_sum_ptrs, dn_aux.scale_ptrs, sr, d_info.k_blocks,
                            codebook_panels_amx::codebookPanelNeedsLowHalfSumAMX(*d_info.packed),
                            codebook_panels_amx::codebookPanelNeedsSumAMX(*d_info.packed));
                        dn_pre = &dn_view;
                    }
                    run_ft_dn(dn_pre);
                }
                else
#endif
                {
                    run_ft_dn(nullptr);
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
             {"schedule", groupedExpertScheduleName(schedule)},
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
#if defined(__AVX2__)
    alignas(32) float local_router_scales[512];
    alignas(32) int16_t local_router_lows[512];
    bool have_local_router_aux = false;
#endif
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
#if defined(__AVX2__)
        if (isa == ISALevel::AVX2 && max_unique_row >= 2)
        {
            for (int bi = 0; bi < total_router_blocks; ++bi)
            {
                local_router_scales[bi] = nativeQuantisedFP16ScaleToFP32(local_router_q8[bi].d);
                local_router_lows[bi] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(local_router_q8[bi]));
            }
            have_local_router_aux = true;
        }
#endif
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
            const bool uses_unique = (!expert_input_ptr[e] || expert_input_ptr[e] == unique_router_q8);
            const Q8_1Block *const in_q8_base = uses_unique ? router_q8_ptr : expert_input_ptr[e];
            const auto e_swiglu_pol = expert_swiglu_pol_ptr[e];

            const Q8_1Block *in_rows[kStripMaxRows];
            const int16_t *in_lows[kStripMaxRows];
            const float *in_scales[kStripMaxRows];
            bool pass_aux = false;
#if defined(__AVX2__)
            pass_aux = (uses_unique && have_local_router_aux && sr >= 3);
#endif
            for (int r = 0; r < sr; ++r)
            {
                const int unique_row = row_idx_ptr[base_route + r];
                const size_t boff = static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                in_rows[r] = in_q8_base + boff;
#if defined(__AVX2__)
                if (pass_aux)
                {
                    in_lows[r] = local_router_lows + boff;
                    in_scales[r] = local_router_scales + boff;
                }
#endif
            }
            const PrefillRowAuxViews gu_aux{pass_aux ? in_lows : nullptr, pass_aux ? in_scales : nullptr, nullptr};

            alignas(64) float gate_buf[kStripMaxRows][kChunkCols];
            alignas(64) float up_buf[kStripMaxRows][kChunkCols];
            runStripChunkOrdered(gate_info_ptr[e], in_rows, sr, gate_buf, chunk, cols, isa, purpose, gu_aux);
            runStripChunkOrdered(up_info_ptr[e], in_rows, sr, up_buf, chunk, cols, isa, purpose, gu_aux);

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
            const bool uses_unique = (!expert_input_ptr[e] || expert_input_ptr[e] == unique_router_q8);
            const Q8_1Block *const in_q8_base = uses_unique ? router_q8_ptr : expert_input_ptr[e];
            const Q8_1Block *in_rows[kStripMaxRows];
            const int16_t *in_lows[kStripMaxRows];
            const float *in_scales[kStripMaxRows];
            bool pass_aux = false;
#if defined(__AVX2__)
            pass_aux = (uses_unique && have_local_router_aux && sr >= 3);
#endif
            for (int r = 0; r < sr; ++r)
            {
                const int unique_row = row_idx_ptr[base_route + r];
                const size_t boff = static_cast<size_t>(unique_row) * static_cast<size_t>(router_q8_blocks_per_row);
                in_rows[r] = in_q8_base + boff;
#if defined(__AVX2__)
                if (pass_aux)
                {
                    in_lows[r] = local_router_lows + boff;
                    in_scales[r] = local_router_scales + boff;
                }
#endif
            }
            const PrefillRowAuxViews gu_aux{pass_aux ? in_lows : nullptr, pass_aux ? in_scales : nullptr, nullptr};
            alignas(64) float tmp_buf[kStripMaxRows][kChunkCols];
            const auto &info = is_up ? up_info_ptr[e] : gate_info_ptr[e];
            runStripChunkOrdered(info, in_rows, sr, tmp_buf, chunk, cols, isa, down_desc_ptr[e].purpose, gu_aux);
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
#if LLAMINAR_COMPILED_WITH_AMX
    if (codebook_panels_amx::canUseCodebookPanelAMX(packed, isa) &&
        live_rows >= codebook_panels_amx::codebookPanelMinRowsAMX(packed))
    {
        codebook_panels_amx::runCodebookStripChunkKRangePanelAMX(
            packed, row_ptrs, live_rows, out_buf, chunk, kb_start, kb_end, cols);
        return;
    }
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    if (isa >= ISALevel::AVX512)
    {
        if (is_compact_ms)
        {
            int r = 0;
            for (; r + 4 <= live_rows; r += 4)
                multi_scale::dispatch<16>(packed,
                    std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                    std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                    chunk, kb_start, kb_end, false, cols);
            for (; r + 2 <= live_rows; r += 2)
                multi_scale::dispatch<16>(packed,
                    std::array{row_ptrs[r], row_ptrs[r + 1]},
                    std::array{out_buf[r], out_buf[r + 1]},
                    chunk, kb_start, kb_end, false, cols);
            for (; r < live_rows; ++r)
                multi_scale::dispatch<16>(packed,
                    std::array{row_ptrs[r]}, std::array{out_buf[r]},
                    chunk, kb_start, kb_end, false, cols);
            return;
        }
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
    if (isa == ISALevel::AVX2)
    {
        if (codebook_panels_avx2::supportsCodebookPanelAVX2(packed) &&
            live_rows >= codebook_panels_avx2::codebookPanelMinRowsAVX2(packed))
        {
            codebook_panels_avx2::runCodebookStripChunkKRangePanelAVX2(
                packed, row_ptrs, live_rows, out_buf, chunk, kb_start, kb_end);
            return;
        }
        if (is_compact_ms)
        {
            if (live_rows >= 3 && packed.codebook_id >= 9 && packed.codebook_id <= 17)
            {
                multi_scale::avx2_compact::projectCompactMultiScaleStripChunkOrderedAVX2(
                    packed, row_ptrs, live_rows, out_buf, chunk, kb_start, kb_end, 1, kb_end - kb_start);
                return;
            }
            const bool is_q5k = (packed.codebook_id == native_quantised_formats::Q5_K.codebook_id);
            if (is_q5k && live_rows >= 3)
            {
                projectQ5KStripChunkOrderedAVX2(
                    packed, row_ptrs, live_rows, out_buf, chunk, kb_start, kb_end, 1, kb_end - kb_start);
                return;
            }
            int r = 0;
            if (is_q5k)
            {
                for (; r + 4 <= live_rows; r += 4)
                    multi_scale::avx2_compact::dispatchAVX2(packed,
                        std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                        chunk, kb_start, kb_end, false, cols);
                if (r + 3 <= live_rows)
                {
                    multi_scale::avx2_compact::dispatchAVX2(packed,
                        std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                        chunk, kb_start, kb_end, false, cols);
                    r += 3;
                }
            }
            for (; r + 2 <= live_rows; r += 2)
                multi_scale::avx2_compact::dispatchAVX2(packed,
                    std::array{row_ptrs[r], row_ptrs[r + 1]},
                    std::array{out_buf[r], out_buf[r + 1]},
                    chunk, kb_start, kb_end, false, cols);
            for (; r < live_rows; ++r)
                multi_scale::avx2_compact::dispatchAVX2(packed,
                    std::array{row_ptrs[r]}, std::array{out_buf[r]},
                    chunk, kb_start, kb_end, false, cols);
            return;
        }
        int r = 0;
        if (is_nibble)
        {
            const __m256i lut256 = (nibbleDecodeKind(packed.codebook_id) == NibbleDecodeKind::LUT)
                ? build_decode_lut_avx2_for_codebook(packed.codebook_id) : _mm256_setzero_si256();
            if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                packed.codebook_id == native_quantised_formats::Q4_K.codebook_id && packed.is_asymmetric)
            {
                for (; r + 4 <= live_rows; r += 4)
                    multi_scale::x86::nibbleSingleScaleRowsAVX2<5, 4>(
                        packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                        chunk, kb_start, kb_end, false, lut256);
                if (r + 3 <= live_rows)
                {
                    multi_scale::x86::nibbleSingleScaleRowsAVX2<5, 3>(
                        packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                        chunk, kb_start, kb_end, false, lut256);
                    r += 3;
                }
            }
            else if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale &&
                     packed.codebook_id == native_quantised_formats::IQ4_XS.codebook_id && !packed.is_asymmetric)
            {
                for (; r + 4 <= live_rows; r += 4)
                    multi_scale::x86::nibbleSingleScaleRowsAVX2<4, 4>(
                        packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                        chunk, kb_start, kb_end, false, lut256);
                if (r + 3 <= live_rows)
                {
                    multi_scale::x86::nibbleSingleScaleRowsAVX2<4, 3>(
                        packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                        chunk, kb_start, kb_end, false, lut256);
                    r += 3;
                }
            }
            else if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT)
            {
                for (; r + 4 <= live_rows; r += 4)
                    projectPlainNibbleAVX2<4>(
                        packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                        chunk, kb_start, kb_end, false, lut256);
                if (r + 3 <= live_rows)
                {
                    projectPlainNibbleAVX2<3>(
                        packed, std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                        chunk, kb_start, kb_end, false, lut256);
                    r += 3;
                }
            }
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
            const bool is_q8_0_direct =
                !packed.is_asymmetric &&
                packed.usesSignedInt8SingleScale();
            if (is_q8_0_direct)
            {
                for (; r + 4 <= live_rows; r += 4)
                    projectSignedQ8AVX2<4>(
                        packed,
                        std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2], row_ptrs[r + 3]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2], out_buf[r + 3]},
                        chunk, kb_start, kb_end, false);
                if (r + 3 <= live_rows)
                {
                    projectSignedQ8AVX2<3>(
                        packed,
                        std::array{row_ptrs[r], row_ptrs[r + 1], row_ptrs[r + 2]},
                        std::array{out_buf[r], out_buf[r + 1], out_buf[r + 2]},
                        chunk, kb_start, kb_end, false);
                    r += 3;
                }
            }
            else if (packed.usesQ6KNativeDualScale() && live_rows >= 3)
            {
                projectQ6KStripChunkOrderedAVX2(packed, row_ptrs, live_rows, out_buf, chunk, kb_start, kb_end, 1, kb_end - kb_start);
                return;
            }
            else if (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale && live_rows >= 2)
            {
                projectQ5StripChunkOrderedAVX2(packed, row_ptrs, live_rows, out_buf, chunk, kb_start, kb_end, 1, kb_end - kb_start);
                return;
            }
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

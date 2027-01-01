/**
 * @file CPUNativeQuantisedSingleScaleX86Kernels.h
 * @brief AVX2/AVX-512 contiguous leaves of the whole-block single-scale coded formats.
 *
 * These leaves replace the generic multi_scale::rows() traversal on x86 for
 * the two compact codebooks whose 32 values share one source scale, Q5_K and
 * IQ3_S, and (AVX-512) the generic nibble chunks for the superblock-coded
 * nibble formats Q4_K and IQ4_XS. They read the same file-density units
 * (Q5_K: four nibble words, eight bit planes, a 12-bit code and a d|dmin
 * superblock word; IQ3_S: two index words, a qh and sign word, a sign tail
 * byte, a 4-bit code and a d superblock word; Q4_K: four nibble words, a
 * 12-bit code and a d|dmin word; IQ4_XS: four nibble words, a 6-bit code and
 * a d word) and keep the exact arithmetic of the kernels they replace: an
 * exact INT32 dot per column and block, then the unchanged per-policy FP32
 * block contribution in ascending K.
 *
 * Only the physical traversal and integer formulation differ:
 * - register-bounded groups of column strips share one sequential walk of the
 *   chunk row, with all eight K groups unrolled (fixed-stride loads);
 * - superblock headers and block units are addressed once per superblock,
 *   without per-block geometry branches;
 * - the policy and the physical layout are fixed before the K traversal, so
 *   the K loop holds no format, encoding or policy branch;
 * - weights enter the dot unsigned. IQ3_S grid bytes are biased by sixteen
 *   (an immutable derived copy of the source grid, [17,31] or [1,15] after
 *   the sign), and sixteen times the activation sum is removed again. This
 *   requires Q8_1Block::sum_qs to equal the sum of the 32 published bytes on
 *   both widths (AVX2 formerly used a signed dot that never read it), which
 *   every production quantizer guarantees and
 *   CPUCompensationFreeUnits.ProductionActivationQuantizersPublishExactSums
 *   (V2_Integration_CPUCompensationFreeUnits, ProductionTestPreflight) proves;
 *   AVX2 keeps four groups' bounded INT16 pair sums before widening;
 * - ordered K partitions fold through addOrderedAVX2()/addOrderedAVX512(),
 *   so the earlier partition's NaN payload wins as in every other x86 tree.
 * No decoded weights are stored, nothing is allocated and NEON is unaffected.
 */
#pragma once

#if defined(__AVX2__)

#include "CPUNativeOrderedPartitionPlan.h"
#include "CPUNativeQuantisedAVX2CachePlan.h"
#include "CPUNativeQuantisedAVX512CachePlan.h"
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

namespace llaminar2::cpu::native_quantised
{
    /** @brief Widen the six-bit IQ4_XS codes of one SIMD strip. */
    template <int Columns>
    [[nodiscard, gnu::always_inline]] inline auto iq4xsCodes(const std::uint8_t *planes, int column)
    {
        using I = typename multi_scale::SIMD<Columns>::I;
        if constexpr (Columns == 16)
        {
            std::uint64_t low;
            std::uint32_t high;
            std::memcpy(&low, planes + column / 2, sizeof(low));
            std::memcpy(&high, planes + 32 + column / 4, sizeof(high));
            const auto first = _pdep_u64(low & 0xffffffffull, 0x0f0f0f0f0f0f0f0full) |
                _pdep_u64(high & 0xffffu, 0x3030303030303030ull);
            const auto second = _pdep_u64(low >> 32, 0x0f0f0f0f0f0f0f0full) |
                _pdep_u64(high >> 16, 0x3030303030303030ull);
            return std::bit_cast<I>(_mm512_cvtepu8_epi32(
                _mm_set_epi64x(static_cast<long long>(second), static_cast<long long>(first))));
        }
        else
        {
            std::uint32_t low;
            std::uint16_t high;
            std::memcpy(&low, planes + column / 2, sizeof(low));
            std::memcpy(&high, planes + 32 + column / 4, sizeof(high));
            // Pure SIMD unpack avoids microcoded 18-cycle PDEP on AMD Zen 1/2 while remaining 100% bit-identical.
            const __m128i lo_raw = _mm_cvtsi32_si128(static_cast<int>(low));
            const __m128i lo_nib = _mm_and_si128(
                _mm_unpacklo_epi8(lo_raw, _mm_srli_epi16(lo_raw, 4)), _mm_set1_epi8(15));
            const __m256i lo_lanes = _mm256_cvtepu8_epi32(lo_nib);
            const __m256i hi_lanes = _mm256_slli_epi32(
                _mm256_and_si256(
                    _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(high)),
                                      _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                    _mm256_set1_epi32(3)),
                4);
            return std::bit_cast<I>(_mm256_or_si256(lo_lanes, hi_lanes));
        }
    }

    /** @brief Widen the original IQ4_XS superblock d of one SIMD strip. */
    template <int Columns>
    [[nodiscard, gnu::always_inline]] inline auto iq4xsBases(const std::uint8_t *header, int column)
    {
        const auto *bases = header + 2 * column;
        using F = typename multi_scale::SIMD<Columns>::F;
        if constexpr (Columns == 16)
            return std::bit_cast<F>(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(bases))));
        else
            return std::bit_cast<F>(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(bases))));
    }

    /** @brief Widen the twelve-bit Q4_K codes of one SIMD strip. */
    template <int Columns>
    [[nodiscard, gnu::always_inline]] inline auto q4kCodes(const std::uint8_t *planes, int column)
    {
        using Ops = multi_scale::SIMD<Columns>;
        using L = coded_metadata::Lanes<Ops>;
        typename Ops::I low;
        if constexpr (Columns == 16)
            low = std::bit_cast<typename Ops::I>(_mm512_cvtepu8_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(planes + column))));
        else
            low = std::bit_cast<typename Ops::I>(_mm256_cvtepu8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i *>(planes + column))));
        return low | (L::nibbles(planes + 64, column) << 8);
    }
} // namespace llaminar2::cpu::native_quantised
#include <utility>

#include "CPUNativeQuantisedMultiScaleKernels.h"

namespace llaminar2::cpu::native_quantised::multi_scale::x86
{
    /** @return Whether every byte of every grid entry is a positive value below sixteen. */
    consteval bool iq3sGridBytesBelowSixteen()
    {
        for (const std::uint32_t entry : iq3s_grid)
            for (int byte = 0; byte < 4; ++byte)
            {
                const auto value = (entry >> (8 * byte)) & 255u;
                if (value == 0 || value > 15)
                    return false;
            }
        return true;
    }
    static_assert(iq3sGridBytesBelowSixteen(), "IQ3_S biased grid requires source magnitudes in [1,15]");

    /**
     * @brief The immutable IQ3_S source grid with sixteen added to every byte.
     *
     * A positive value w becomes 16 + w in [17,31]; its negation is 32 minus
     * that byte, 16 - w in [1,15]. Both are unsigned dot operands whose INT16
     * pair sums stay below 2*31*128 = 7936, and the dot over a block equals
     * the signed dot plus sixteen times the activation sum. This is a codebook
     * constant (2 KiB), not a prepared or expanded weight representation.
     */
    alignas(64) inline constexpr std::array<std::uint32_t, 512> kIQ3SGridPlus16 = [] {
        std::array<std::uint32_t, 512> table{};
        for (std::size_t index = 0; index < table.size(); ++index)
            table[index] = iq3s_grid[index] + 0x10101010u;
        return table;
    }();

    /**
     * @brief Column strips that share one K traversal for a tile.
     * @tparam Lanes Eight AVX2 or sixteen AVX-512 output columns per strip.
     * @tparam Rows Live activation rows sharing each decode.
     *
     * Bounded by accumulators, superblock factors and decode temporaries:
     * AVX-512 has 32 vector registers, AVX2 sixteen.
     */
    template <int Codebook, int Lanes, std::size_t Rows>
    inline constexpr int kSingleScaleStrips =
        Lanes == 16 && Rows == 1 ? (Codebook == 11 ? 2 : 4)
        : (Lanes == 8 && Rows == 1 && Codebook == 7 ? 2 : 1);

    /**
     * @brief Physical identity of a single-scale coded leaf.
     * @tparam Codebook 4 (IQ4_XS), 5 (Q4_K), 7 (Q5_K) or 11 (IQ3_S).
     */
    template <int Codebook> struct SingleScaleLayout
    {
        static_assert(Codebook == 4 || Codebook == 5 || Codebook == 7 || Codebook == 11);
        static constexpr auto encoding = Codebook == 5 ? CPUNativeQuantisedEncoding::Q4KSuperblockCoded
            : Codebook == 4 ? CPUNativeQuantisedEncoding::NibbleLUTSourceScale
                            : CPUNativeQuantisedEncoding::CompactMultiScale;
        /// Whether the block contribution carries an additive minimum.
        static constexpr bool affine = Codebook == 5 || Codebook == 7;
        /// Whether the payload is four plain nibble words (low: groups 0..3, high: 4..7).
        static constexpr bool nibbles = Codebook == 4 || Codebook == 5;
    };

    /** @return One signed Q8 activation word, replicated to every lane. */
    template <typename I>
    [[nodiscard, gnu::always_inline]] inline I activationWord(const Q8_1Block &block, int group) noexcept
    {
        int word;
        std::memcpy(&word, block.qs + group * 4, sizeof(word));
        return I{} + word;
    }

    /** @return kLanes contiguous unsigned bytes zero-extended to INT32 lanes (VPMOVZXBD). */
    template <int Lanes>
    [[nodiscard, gnu::always_inline]] inline typename SIMD<Lanes>::I zeroExtendBytes(const std::uint8_t *source) noexcept
    {
        using I = typename SIMD<Lanes>::I;
        if constexpr (Lanes == 8)
            return std::bit_cast<I>(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(source))));
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        else
            return std::bit_cast<I>(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(source))));
#endif
    }

    /**
     * @brief Replicate one byte of each column word into all four of its bytes.
     * @tparam Byte Source byte in [0,3].
     */
    template <int Lanes, int Byte>
    [[nodiscard, gnu::always_inline]] inline typename SIMD<Lanes>::I replicateByte(typename SIMD<Lanes>::I value) noexcept
    {
        using I = typename SIMD<Lanes>::I;
        constexpr int base = Byte * 0x01010101;
        if constexpr (Lanes == 8)
            return std::bit_cast<I>(_mm256_shuffle_epi8(std::bit_cast<__m256i>(value),
                _mm256_setr_epi32(base, base + 0x04040404, base + 0x08080808, base + 0x0c0c0c0c,
                                  base, base + 0x04040404, base + 0x08080808, base + 0x0c0c0c0c)));
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        else
            return std::bit_cast<I>(_mm512_shuffle_epi8(std::bit_cast<__m512i>(value),
                _mm512_set4_epi32(base + 0x0c0c0c0c, base + 0x08080808, base + 0x04040404, base)));
#endif
    }

    /**
     * @brief Decode one IQ3_S group to unsigned dot bytes 16 +- |grid|.
     * @tparam Group Four-value group in [0,7].
     * @param unit First byte of the 64-column block: index words 0 and 1, the
     *        qh/sign word 2 at byte 512 and the sign-tail plane at byte 768.
     * @param column First column of the strip.
     * @return Bytes equal to sixteen plus the signed source values.
     *
     * The index and sign bits are exactly decodeIQ3SGroup()'s: byte Group%4
     * of index word Group/4 plus qh bit Group as bit eight, and sign byte
     * Group/2 tested in its low (even group) or high (odd group) nibble.
     * Loading a word plane B bytes late puts byte B of every column word at
     * byte 0, so one replicating shuffle serves every sign byte and no source
     * word needs to stay live across groups. Late loads end inside the unit.
     */
    template <int Lanes, int Group>
    [[nodiscard, gnu::always_inline]] inline typename SIMD<Lanes>::I decodeIQ3S(const std::uint8_t *unit, int column) noexcept
    {
        using Ops = SIMD<Lanes>;
        using I = typename Ops::I;
        const I index = (load<I>(unit + (Group / 4) * 256 + column * 4 + Group % 4) & 255) |
                        ((load<I>(unit + 512 + column * 4) << (8 - Group)) & 256);
        const I sign_source = Group < 6 ? load<I>(unit + 512 + column * 4 + 1 + Group / 2)
                                        : zeroExtendBytes<Lanes>(unit + 768 + column);
        const I signs = replicateByte<Lanes, 0>(sign_source);
        constexpr int bits = 0x08040201 << (4 * (Group % 2));
        if constexpr (Lanes == 8)
        {
            const __m256i grid = std::bit_cast<__m256i>(SIMD<8>::grid4(kIQ3SGridPlus16.data(), index));
            // Negated bytes: 32 - u == (u ^ 0xff) + 33 (mod 256) where the sign is set.
            const __m256i mask = _mm256_set1_epi32(bits);
            const __m256i negative = _mm256_cmpeq_epi8(_mm256_and_si256(std::bit_cast<__m256i>(signs), mask), mask);
            return std::bit_cast<I>(_mm256_add_epi8(_mm256_xor_si256(grid, negative),
                                                    _mm256_and_si256(negative, _mm256_set1_epi8(33))));
        }
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        else
        {
            const __m512i grid = _mm512_i32gather_epi32(std::bit_cast<__m512i>(index), kIQ3SGridPlus16.data(), 4);
            const __mmask64 negative = _mm512_test_epi8_mask(std::bit_cast<__m512i>(signs), _mm512_set1_epi32(bits));
            return std::bit_cast<I>(_mm512_mask_sub_epi8(grid, negative, _mm512_set1_epi8(32), grid));
        }
#endif
    }

    /**
     * @brief Decode one Q5_K group to unsigned five-bit dot bytes.
     * @tparam Group Four-value group in [0,7].
     * @param unit First byte of the 64-column block.
     * @param column First column of the strip.
     * @param raw Low-nibble word Group%4 of the strip.
     * @return Exactly dotSingleScale()'s low | 16*fifth-bit bytes.
     */
    template <int Lanes, int Group>
    [[nodiscard, gnu::always_inline]] inline typename SIMD<Lanes>::I decodeQ5K(
        const std::uint8_t *unit, int column, typename SIMD<Lanes>::I raw) noexcept
    {
        using Ops = SIMD<Lanes>;
        using I = typename Ops::I;
        const auto *fifth = unit + 1024 + 32 * Group + column / 2;
        if constexpr (Lanes == 8)
        {
            const I low = (Group < 4 ? raw : raw >> 4) & 0x0F0F0F0F;
            return low | Ops::template q5High<false>(fifth);
        }
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        else
        {
            // (nibble & 15) | (bit ? 16 : 0): a zero-masked byte broadcast of
            // sixteen from a general register (no vector constant) and one
            // ternary-logic merge (A | (B & C), imm 0xF8).
            std::uint64_t mask;
            std::memcpy(&mask, fifth, sizeof(mask));
            const __m512i nibbles = Group < 4 ? std::bit_cast<__m512i>(raw) : _mm512_srli_epi32(std::bit_cast<__m512i>(raw), 4);
            const __m512i high = _mm512_maskz_set1_epi8(mask, 16);
            return std::bit_cast<I>(_mm512_ternarylogic_epi32(high, nibbles, _mm512_set1_epi8(15), 0xF8));
        }
#endif
    }

    /**
     * @brief Accumulate one strip's eight unsigned groups into one exact INT32 dot per row.
     * @tparam Order The eight groups in visiting order; integer sums are order-free.
     * @param decode Group decoder, called once per group and shared by every row.
     *
     * AVX-512 uses VPDPBUSD per group. AVX2 sums four groups' VPMADDUBSW
     * pair sums in INT16 (each at most 2*31*128 = 7936, four at most 31744)
     * and widens once; the INT32 dot is identical in every case. Visiting groups
     * that share a source word back to back keeps that word's live range short.
     */
    template <int Lanes, std::size_t Rows, int... Order, typename Decode>
    [[gnu::always_inline]] inline void dotGroups(std::integer_sequence<int, Order...>,
                                                 const std::array<const Q8_1Block *, Rows> &activation, int kb,
                                                 Decode &&decode, typename SIMD<Lanes>::I (&dots)[Rows]) noexcept
    {
        static_assert(sizeof...(Order) == 8);
        using I = typename SIMD<Lanes>::I;
        constexpr int order[8] = {Order...};
        if constexpr (Lanes == 8)
        {
            const auto quad = [&]<int First>() {
                __m256i sums[Rows];
                const auto group = [&]<int Slot>() {
                    constexpr int Group = order[Slot];
                    const auto weights = std::bit_cast<__m256i>(decode.template operator()<Group>());
#pragma GCC unroll 4
                    for (std::size_t row = 0; row < Rows; ++row)
                    {
                        const auto pairs = _mm256_maddubs_epi16(weights,
                            std::bit_cast<__m256i>(activationWord<I>(activation[row][kb], Group)));
                        sums[row] = Slot == First ? pairs : _mm256_add_epi16(sums[row], pairs);
                    }
                };
                group.template operator()<First>();
                group.template operator()<First + 1>();
                group.template operator()<First + 2>();
                group.template operator()<First + 3>();
#pragma GCC unroll 4
                for (std::size_t row = 0; row < Rows; ++row)
                    dots[row] += std::bit_cast<I>(_mm256_madd_epi16(sums[row], _mm256_set1_epi16(1)));
            };
            quad.template operator()<0>();
            quad.template operator()<4>();
        }
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
        else
        {
            const auto group = [&]<int Group>() {
                const auto weights = decode.template operator()<Group>();
                [&]<std::size_t... Row>(std::index_sequence<Row...>) {
                    ((dots[Row] = SIMD<16>::dot(dots[Row], weights, activationWord<I>(activation[Row][kb], Group))), ...);
                }(std::make_index_sequence<Rows>{});
            };
            (group.template operator()<Order>(), ...);
        }
#endif
    }

    /**
     * @brief Contiguous Q5_K/IQ3_S tile under one fixed FP32 policy.
     * @tparam Codebook 7 (Q5_K) or 11 (IQ3_S).
     * @tparam Lanes Eight AVX2 or sixteen AVX-512 columns per strip.
     * @tparam Rows Rows sharing every decode, in [1,4].
     * @tparam Policy Prepared numerical policy.
     * @param packed Admitted coded compact matrix (CompactMultiScale, phase 0).
     * @param activation Persistent Q8_1 rows.
     * @param output Sixty-four writable FP32 columns per row.
     * @param chunk Output-column chunk.
     * @param begin First logical K block; may start inside a superblock.
     * @param end One-past-last logical K block.
     * @param accumulate Start from the existing output instead of positive zero (Contiguous only).
     * @param partitions Exact ordered partition count; one for Contiguous.
     * @param blocks_per_partition Consecutive K blocks per ordered partition; unused for Contiguous.
     */
    template <int Codebook, int Lanes, std::size_t Rows, Reduction Tree, CPUProjectionNumericalPolicy Policy,
              typename Packed, bool SingleSubchunk = false>
    LLAMINAR_MULTISCALE_EXACT inline void singleScalePolicy(const Packed &packed,
        const std::array<const Q8_1Block *, Rows> &activation, const std::array<float *, Rows> &output, int chunk,
        int begin, int end, bool accumulate, int partitions, int blocks_per_partition, int subchunk = 0,
        const std::uint8_t *next_chunk_data = nullptr,
        const avx2_cache_plan::Activation4BitLutAVX2 *act_lut = nullptr)
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        (void)act_lut;
        using Layout = SingleScaleLayout<Codebook>;
        static_assert(!Layout::nibbles, "Q4_K and IQ4_XS use nibblePolicy()");
        using Ops = SIMD<Lanes>;
        using I = typename Ops::I;
        using F = typename Ops::F;
        using L = coded_metadata::Lanes<Ops>;
        constexpr int strips = SingleSubchunk ? 1 : kSingleScaleStrips<Codebook, Lanes, Rows>;
        constexpr auto encoding = Layout::encoding;
        constexpr std::size_t data_stride = preparedDataStride(encoding, Codebook);
        constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, Layout::affine, Codebook);
        // IQ3_S weights enter the dot as 16 + w; Q5_K values are unsigned already.
        constexpr int center = Codebook == 11 ? 16 : 0;
        const auto geometry = preparedBlockGeometry(encoding, Layout::affine, Codebook,
                                                    static_cast<std::size_t>(packed.blocks_per_row),
                                                    static_cast<std::size_t>(packed.superblock_phase));
        // Once per call, cold: the walk range is admitted, so every superblock
        // step below advances; requireSingleScaleTile() admitted the ordered
        // plan's int arithmetic.
        requireSuperblockWalk(begin, end, geometry.blocks_per_row, geometry.phase);
        const std::uint8_t *const row_base = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
        if constexpr (Codebook == 7 && Lanes == 8 && Rows == 1 && !SingleSubchunk)
        {
            // Two-half interleaved Q5_K M=1 AVX2 kernel (0-ULP bit-exact):
            // 1) Consumes worker-precomputed per-block 4-bit activation-sum LUTs & FP32 scale
            //    (zero per-block LUT rebuild across chunks), falling back to our 10-op SIMD builder.
            // 2) Splits each 64-col block into two 32-col halves so scale staging overlaps DRAM
            //    fetches of the next half/block with 4 pinned YMM accumulators (zero dot_buf/hi_sum spills).
            // 3) Processes two 5th-bit groups per 256-bit vpshufb (4 iters/half), unpacks superblock
            //    headers via vpshufb + vcvtph2ps, and streams evenly interleaved 64B T1+T0 prefetches.
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            const __m256i mask63 = _mm256_set1_epi32(63);
            const __m256i ones16 = _mm256_set1_epi16(1);
            const __m128i m0f_128 = _mm_set1_epi8(0x0F);
            const __m128i neg0_16 = _mm_set1_epi16(static_cast<short>(0x8000u));
            const __m256 sign_mask = _mm256_set1_ps(-0.0f);
            const __m128i lo16_shuf = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
            const __m128i hi16_shuf = _mm_setr_epi8(2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1);
            const int bpr = packed.blocks_per_row;
            const int pf_dist = avx2_cache_plan::decodeStreamSuperblockPrefetchBlocksAVX2(block_stride);
            const int pf_l1 = avx2_cache_plan::decodeStreamSuperblockL1PrefetchBlocksAVX2(block_stride);
            const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();
            const bool have_lut = (act_lut != nullptr && act_lut->source == activation[0] &&
                                   end <= act_lut->num_blocks);
            const int partition_count = Tree == Reduction::OrderedPartitions ? partitions : 1;

            auto run_q5k = [&]<bool UseT1>() LLAMINAR_MULTISCALE_EXACT {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
                alignas(32) float reduced_buf[8][8]{};
                alignas(32) float acc_buf[8][8];
                alignas(32) float sb_d[8][8], sb_neg_dmin[8][8];
                alignas(32) std::uint8_t fb_lo[8][16], fb_hi[8][16];
                int cur_sb_end = -1;
                auto staged_avx2 = [&](__m256 v) noexcept -> __m256 {
                    const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    const __m128i clean = _mm_andnot_si128(_mm_cmpeq_epi16(h, neg0_16), h);
                    return _mm256_cvtph_ps(clean);
                };
                for (int partition = 0; partition < partition_count; ++partition)
                {
#pragma GCC unroll 8
                    for (int s = 0; s < 8; ++s)
                        _mm256_store_ps(acc_buf[s],
                            (Tree == Reduction::Contiguous && accumulate)
                                ? _mm256_loadu_ps(output[0] + s * 8) : _mm256_setzero_ps());
                    const int first = Tree == Reduction::OrderedPartitions ? begin + partition * blocks_per_partition : begin;
                    const int last = Tree == Reduction::OrderedPartitions ? std::min(first + blocks_per_partition, end) : end;
                    const std::uint8_t *const tail_next = next_chunk_data;
                    for (int kb = first; kb < last;)
                    {
                        if (kb >= cur_sb_end)
                        {
                            cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                            const std::uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                            for (int s = 0; s < 8; ++s)
                            {
                                const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(header + s * 32 + 0));
                                const __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(header + s * 32 + 16));
                                const __m128i dh = _mm_unpacklo_epi64(_mm_shuffle_epi8(w0, lo16_shuf), _mm_shuffle_epi8(w1, lo16_shuf));
                                const __m128i mh = _mm_unpacklo_epi64(_mm_shuffle_epi8(w0, hi16_shuf), _mm_shuffle_epi8(w1, hi16_shuf));
                                _mm256_store_ps(sb_d[s], _mm256_cvtph_ps(dh));
                                _mm256_store_ps(sb_neg_dmin[s], _mm256_xor_ps(_mm256_cvtph_ps(mh), sign_mask));
                            }
                        }
                        const int sub_end = std::min(last, cur_sb_end);
                        const std::uint8_t *unit = row_base + geometry.blockOffset(0, kb);
                        for (; kb < sub_end; ++kb, unit += block_stride)
                        {
                            const char *const unit_c = reinterpret_cast<const char *>(unit);
                            const char *const raw_t1 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                                row_base, tail_next, geometry, kb, end, bpr, pf_dist);
                            const char *const pf_t1 = raw_t1 ? raw_t1 : unit_c;
                            [[maybe_unused]] const char *pf_t0 = unit_c;
                            if constexpr (UseT1)
                            {
                                const char *const raw_t0 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                                    row_base, tail_next, geometry, kb, end, bpr, pf_l1);
                                if (raw_t0)
                                    pf_t0 = raw_t0;
                            }
                            auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                                const char *nh = nullptr;
                                if (kb + dist < end)
                                {
                                    if (kb + dist == cur_sb_end)
                                        nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, cur_sb_end));
                                }
                                else if (tail_next != nullptr && kb + dist == end)
                                {
                                    nh = reinterpret_cast<const char *>(tail_next + geometry.headerOffset(0, 0));
                                }
                                if (nh != nullptr)
                                {
                                    if constexpr (IsT1)
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T1);
                                        _mm_prefetch(nh + 64, _MM_HINT_T1);
                                        _mm_prefetch(nh + 128, _MM_HINT_T1);
                                        _mm_prefetch(nh + 192, _MM_HINT_T1);
                                    }
                                    else
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T0);
                                        _mm_prefetch(nh + 64, _MM_HINT_T0);
                                        _mm_prefetch(nh + 128, _MM_HINT_T0);
                                        _mm_prefetch(nh + 192, _MM_HINT_T0);
                                    }
                                }
                            };
                            if constexpr (UseT1)
                            {
                                prefetch_sb_hdr.template operator()<true>(pf_dist);
                                prefetch_sb_hdr.template operator()<false>(pf_l1);
                            }
                            else
                            {
                                prefetch_sb_hdr.template operator()<false>(pf_dist);
                            }
                            auto pf_line = [&](std::size_t off) noexcept {
                                if constexpr (UseT1)
                                {
                                    _mm_prefetch(pf_t1 + off, _MM_HINT_T1);
                                    _mm_prefetch(pf_t0 + off, _MM_HINT_T0);
                                }
                                else
                                {
                                    _mm_prefetch(pf_t1 + off, _MM_HINT_T0);
                                }
                            };

                            const Q8_1Block &a = activation[0][kb];
                            float scale_a;
                            const std::uint8_t (*lut_lo)[16];
                            const std::uint8_t (*lut_hi)[16];
                            if (__builtin_expect(have_lut, 1))
                            {
                                scale_a = act_lut->act_scale[kb];
                                lut_lo = act_lut->lo[kb];
                                lut_hi = act_lut->hi[kb];
                            }
                            else
                            {
                                scale_a = nativeQuantisedFP16ScaleToFP32(a.d);
                                avx2_cache_plan::buildActivation4BitLutBlockAVX2(a.qs, fb_lo, fb_hi);
                                lut_lo = fb_lo;
                                lut_hi = fb_hi;
                            }
                            std::int32_t act_words[8];
                            std::memcpy(act_words, a.qs, 32);
                            const std::uint8_t *const planes = unit + data_stride;

                            for (int half = 0; half < 2; ++half)
                            {
                                const std::size_t hoff = static_cast<std::size_t>(half) * 128u;
                                __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
                                __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g)
                                {
                                    const std::size_t goff = static_cast<std::size_t>(g) * 256u + hoff;
                                    const __m256i a_lo = _mm256_set1_epi32(act_words[g]);
                                    const __m256i a_hi = _mm256_set1_epi32(act_words[g + 4]);
                                    const std::uint8_t *const nb = unit + goff;
                                    auto step = [&](const std::uint8_t *p, __m256i &sv) noexcept {
                                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
                                        sv = _mm256_add_epi16(sv, _mm256_add_epi16(
                                            _mm256_maddubs_epi16(_mm256_and_si256(raw, mask0f), a_lo),
                                            _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f), a_hi)));
                                    };
                                    pf_line(goff + 0u);  step(nb + 0, s0);  step(nb + 32, s1);
                                    pf_line(goff + 64u); step(nb + 64, s2); step(nb + 96, s3);
                                }

                                // Dual-group 5th-bit LUT lookup: 4 iterations cover all 8 groups for 32 cols.
                                __m256i h_ev0 = _mm256_setzero_si256(), h_ev1 = _mm256_setzero_si256();
                                __m256i h_od0 = _mm256_setzero_si256(), h_od1 = _mm256_setzero_si256();
                                const std::uint8_t *const fb_half = unit + 1024 + half * 16;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int k = 0; k < 4; ++k)
                                {
                                    if (half == 0)
                                        pf_line(1024u + static_cast<std::size_t>(k) * 64u);
                                    const int g0 = k * 2, g1 = k * 2 + 1;
                                    const __m256i T_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(lut_lo[g0]));
                                    const __m256i T_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(lut_hi[g0]));
                                    const __m128i f0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(fb_half + g0 * 32));
                                    const __m128i f1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(fb_half + g1 * 32));
                                    const __m256i raw_fb = _mm256_inserti128_si256(_mm256_castsi128_si256(f0), f1, 1);
                                    const __m256i lo_n = _mm256_and_si256(raw_fb, mask0f);
                                    const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(raw_fb, 4), mask0f);
                                    const __m256i ev_lo = _mm256_shuffle_epi8(T_lo, lo_n);
                                    const __m256i ev_hi = _mm256_shuffle_epi8(T_hi, lo_n);
                                    h_ev0 = _mm256_add_epi16(h_ev0, _mm256_unpacklo_epi8(ev_lo, ev_hi));
                                    h_ev1 = _mm256_add_epi16(h_ev1, _mm256_unpackhi_epi8(ev_lo, ev_hi));
                                    const __m256i od_lo = _mm256_shuffle_epi8(T_lo, hi_n);
                                    const __m256i od_hi = _mm256_shuffle_epi8(T_hi, hi_n);
                                    h_od0 = _mm256_add_epi16(h_od0, _mm256_unpacklo_epi8(od_lo, od_hi));
                                    h_od1 = _mm256_add_epi16(h_od1, _mm256_unpackhi_epi8(od_lo, od_hi));
                                }
                                pf_line(data_stride + static_cast<std::size_t>(half) * 64u);

                                const __m128i ev0 = _mm_add_epi16(_mm256_castsi256_si128(h_ev0), _mm256_extracti128_si256(h_ev0, 1));
                                const __m128i ev1 = _mm_add_epi16(_mm256_castsi256_si128(h_ev1), _mm256_extracti128_si256(h_ev1, 1));
                                const __m128i od0 = _mm_add_epi16(_mm256_castsi256_si128(h_od0), _mm256_extracti128_si256(h_od0, 1));
                                const __m128i od1 = _mm_add_epi16(_mm256_castsi256_si128(h_od1), _mm256_extracti128_si256(h_od1, 1));
                                const __m256i ds[4] = {
                                    _mm256_add_epi32(_mm256_madd_epi16(s0, ones16), _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_unpacklo_epi16(ev0, od0)), 4)),
                                    _mm256_add_epi32(_mm256_madd_epi16(s1, ones16), _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_unpackhi_epi16(ev0, od0)), 4)),
                                    _mm256_add_epi32(_mm256_madd_epi16(s2, ones16), _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_unpacklo_epi16(ev1, od1)), 4)),
                                    _mm256_add_epi32(_mm256_madd_epi16(s3, ones16), _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_unpackhi_epi16(ev1, od1)), 4)),
                                };
                                const int s_base = half * 4;
#pragma GCC unroll 4
                                for (int i = 0; i < 4; ++i)
                                {
                                    const int s = s_base + i;
                                    const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(planes + s * 8)));
                                    std::int32_t pk4;
                                    std::memcpy(&pk4, planes + 64 + s * 4, sizeof(pk4));
                                    const __m128i nb = _mm_cvtsi32_si128(pk4);
                                    const __m128i unp = _mm_and_si128(_mm_unpacklo_epi8(nb, _mm_srli_epi16(nb, 4)), m0f_128);
                                    const __m256i sc_i = _mm256_and_si256(b, mask63);
                                    const __m256i mn_i = _mm256_or_si256(_mm256_srli_epi32(b, 6), _mm256_slli_epi32(_mm256_cvtepu8_epi32(unp), 2));
                                    const __m256 sc = staged_avx2(_mm256_mul_ps(_mm256_load_ps(sb_d[s]), _mm256_cvtepi32_ps(sc_i)));
                                    const __m256 mn = staged_avx2(_mm256_mul_ps(_mm256_load_ps(sb_neg_dmin[s]), _mm256_cvtepi32_ps(mn_i)));
                                    _mm256_store_ps(acc_buf[s], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                        _mm256_load_ps(acc_buf[s]), ds[i], sc, a.sum_qs, mn, scale_a));
                                }
                            }
                        }
                    }
                    if constexpr (Tree == Reduction::OrderedPartitions)
                    {
                        for (int s = 0; s < 8; ++s)
                        {
                            const __m256 v = _mm256_load_ps(acc_buf[s]);
                            _mm256_store_ps(reduced_buf[s],
                                partition == 0 ? v : addOrderedAVX2(_mm256_load_ps(reduced_buf[s]), v));
                        }
                    }
                    else
                    {
                        for (int s = 0; s < 8; ++s)
                            _mm256_storeu_ps(output[0] + s * 8, _mm256_load_ps(acc_buf[s]));
                    }
                }
                if constexpr (Tree == Reduction::OrderedPartitions)
                {
                    for (int s = 0; s < 8; ++s)
                        _mm256_storeu_ps(output[0] + s * 8, _mm256_load_ps(reduced_buf[s]));
                }
            };
            if (use_t1)
                run_q5k.template operator()<true>();
            else
                run_q5k.template operator()<false>();
            return;
        }
        if constexpr (Codebook == 7 && Lanes == 8 && Rows == 2 && !SingleSubchunk)
        {
            // Single-linear-pass block-outer Q5_K M=2 (TwoTermQ8 / grouped) AVX2 kernel:
            // eliminates the 8-pass strided DRAM walk, processes 2 strips (16 cols = 64B full
            // cache line) per z with shared activation broadcasts across both strips, SIMD high-bit
            // spread, and 4-group INT16 accumulation (2 vpmaddwd/strip/row/block, <= 14 live YMMs).
            const __m256i q5_shuf = _mm256_setr_epi32(
                0, 0, 0x01010101, 0x01010101, 0x02020202, 0x02020202, 0x03030303, 0x03030303);
            const __m256i q5_masks = _mm256_setr_epi32(
                0x08040201, static_cast<int>(0x80402010u), 0x08040201, static_cast<int>(0x80402010u),
                0x08040201, static_cast<int>(0x80402010u), 0x08040201, static_cast<int>(0x80402010u));
            const __m256i q5_v16 = _mm256_set1_epi8(16);
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);
            alignas(32) float reduced_buf[2][8][8]{};
            alignas(32) float acc_buf[2][8][8];
            alignas(32) float sb_d[8][8], sb_dmin[8][8];
            int cur_sb_end = -1;
            const int partition_count = Tree == Reduction::OrderedPartitions ? partitions : 1;
            for (int partition = 0; partition < partition_count; ++partition)
            {
#pragma GCC unroll 2
                for (int r = 0; r < 2; ++r)
                    for (int s = 0; s < 8; ++s)
                        _mm256_store_ps(acc_buf[r][s],
                            (Tree == Reduction::Contiguous && accumulate)
                                ? _mm256_loadu_ps(output[r] + s * 8) : _mm256_setzero_ps());
                const int first = Tree == Reduction::OrderedPartitions ? begin + partition * blocks_per_partition : begin;
                const int last = Tree == Reduction::OrderedPartitions ? std::min(first + blocks_per_partition, end) : end;
                for (int kb = first; kb < last;)
                {
                    if (kb >= cur_sb_end)
                    {
                        cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                        const std::uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                        for (int s = 0; s < 8; ++s)
                        {
                            const I word = L::template superblockWords<7>(header, s * 8);
                            const F d_v = L::half(word);
                            const F dm_v = L::half(word >> 16);
                            std::memcpy(sb_d[s], &d_v, sizeof(F));
                            std::memcpy(sb_dmin[s], &dm_v, sizeof(F));
                        }
                    }
                    const int sub_end = std::min(last, cur_sb_end);
                    const std::uint8_t *unit = row_base + geometry.blockOffset(0, kb);
                    for (; kb < sub_end; ++kb, unit += block_stride)
                    {
                        const char *const pf = reinterpret_cast<const char *>(
                            unit + ((kb + 1 < end) ? block_stride : 0u));
                        const Q8_1Block &a0 = activation[0][kb];
                        const Q8_1Block &a1 = activation[1][kb];
                        const float scale_a0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                        const float scale_a1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                        auto q5_hi_vec = [&](const std::uint8_t *fifth) noexcept -> __m256i {
                            std::uint32_t pk;
                            std::memcpy(&pk, fifth, sizeof(pk));
                            const __m256i qh = _mm256_set1_epi32(static_cast<int>(pk));
                            const __m256i eq = _mm256_cmpeq_epi8(
                                _mm256_and_si256(_mm256_shuffle_epi8(qh, q5_shuf), q5_masks), q5_masks);
                            return _mm256_and_si256(eq, q5_v16);
                        };
                        for (int z = 0; z < 4; ++z)
                        {
                            const int s0 = z * 2;
                            const int col0 = z * 16;
                            _mm_prefetch(pf + z * 64 + 0, _MM_HINT_T0);
                            _mm_prefetch(pf + z * 64 + 256, _MM_HINT_T0);
                            _mm_prefetch(pf + z * 64 + 512, _MM_HINT_T0);
                            _mm_prefetch(pf + z * 64 + 768, _MM_HINT_T0);
                            _mm_prefetch(pf + 1024 + z * 64, _MM_HINT_T0);
                            if (z == 0)
                            {
                                _mm_prefetch(pf + data_stride, _MM_HINT_T0);
                                _mm_prefetch(pf + data_stride + 64, _MM_HINT_T0);
                            }
                            const std::uint8_t *const nb = unit + col0 * 4;
                            const std::uint8_t *const fb = unit + 1024 + col0 / 2;
                            alignas(32) std::int32_t d0_buf[2][2][8];
                            {
                                __m256i s0_r0 = _mm256_setzero_si256(), s0_r1 = _mm256_setzero_si256();
                                __m256i s1_r0 = _mm256_setzero_si256(), s1_r1 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 2; ++g)
                                {
                                    {
                                        const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nb + g * 256 + 0));
                                        const __m256i w0l = _mm256_or_si256(_mm256_and_si256(raw0, mask0f), q5_hi_vec(fb + 32 * g + 0));
                                        s0_r0 = _mm256_add_epi16(s0_r0, _mm256_maddubs_epi16(w0l, std::bit_cast<__m256i>(activationWord<I>(a0, g))));
                                        s0_r1 = _mm256_add_epi16(s0_r1, _mm256_maddubs_epi16(w0l, std::bit_cast<__m256i>(activationWord<I>(a1, g))));
                                        const __m256i w0h = _mm256_or_si256(
                                            _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), q5_hi_vec(fb + 32 * (g + 4) + 0));
                                        s0_r0 = _mm256_add_epi16(s0_r0, _mm256_maddubs_epi16(w0h, std::bit_cast<__m256i>(activationWord<I>(a0, g + 4))));
                                        s0_r1 = _mm256_add_epi16(s0_r1, _mm256_maddubs_epi16(w0h, std::bit_cast<__m256i>(activationWord<I>(a1, g + 4))));
                                    }
                                    {
                                        const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nb + g * 256 + 32));
                                        const __m256i w1l = _mm256_or_si256(_mm256_and_si256(raw1, mask0f), q5_hi_vec(fb + 32 * g + 4));
                                        s1_r0 = _mm256_add_epi16(s1_r0, _mm256_maddubs_epi16(w1l, std::bit_cast<__m256i>(activationWord<I>(a0, g))));
                                        s1_r1 = _mm256_add_epi16(s1_r1, _mm256_maddubs_epi16(w1l, std::bit_cast<__m256i>(activationWord<I>(a1, g))));
                                        const __m256i w1h = _mm256_or_si256(
                                            _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), q5_hi_vec(fb + 32 * (g + 4) + 4));
                                        s1_r0 = _mm256_add_epi16(s1_r0, _mm256_maddubs_epi16(w1h, std::bit_cast<__m256i>(activationWord<I>(a0, g + 4))));
                                        s1_r1 = _mm256_add_epi16(s1_r1, _mm256_maddubs_epi16(w1h, std::bit_cast<__m256i>(activationWord<I>(a1, g + 4))));
                                    }
                                }
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d0_buf[0][0]), _mm256_madd_epi16(s0_r0, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d0_buf[0][1]), _mm256_madd_epi16(s0_r1, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d0_buf[1][0]), _mm256_madd_epi16(s1_r0, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d0_buf[1][1]), _mm256_madd_epi16(s1_r1, ones16));
                            }
                            __m256i s0_r0 = _mm256_setzero_si256(), s0_r1 = _mm256_setzero_si256();
                            __m256i s1_r0 = _mm256_setzero_si256(), s1_r1 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 2; g < 4; ++g)
                            {
                                {
                                    const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nb + g * 256 + 0));
                                    const __m256i w0l = _mm256_or_si256(_mm256_and_si256(raw0, mask0f), q5_hi_vec(fb + 32 * g + 0));
                                    s0_r0 = _mm256_add_epi16(s0_r0, _mm256_maddubs_epi16(w0l, std::bit_cast<__m256i>(activationWord<I>(a0, g))));
                                    s0_r1 = _mm256_add_epi16(s0_r1, _mm256_maddubs_epi16(w0l, std::bit_cast<__m256i>(activationWord<I>(a1, g))));
                                    const __m256i w0h = _mm256_or_si256(
                                        _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f), q5_hi_vec(fb + 32 * (g + 4) + 0));
                                    s0_r0 = _mm256_add_epi16(s0_r0, _mm256_maddubs_epi16(w0h, std::bit_cast<__m256i>(activationWord<I>(a0, g + 4))));
                                    s0_r1 = _mm256_add_epi16(s0_r1, _mm256_maddubs_epi16(w0h, std::bit_cast<__m256i>(activationWord<I>(a1, g + 4))));
                                }
                                {
                                    const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nb + g * 256 + 32));
                                    const __m256i w1l = _mm256_or_si256(_mm256_and_si256(raw1, mask0f), q5_hi_vec(fb + 32 * g + 4));
                                    s1_r0 = _mm256_add_epi16(s1_r0, _mm256_maddubs_epi16(w1l, std::bit_cast<__m256i>(activationWord<I>(a0, g))));
                                    s1_r1 = _mm256_add_epi16(s1_r1, _mm256_maddubs_epi16(w1l, std::bit_cast<__m256i>(activationWord<I>(a1, g))));
                                    const __m256i w1h = _mm256_or_si256(
                                        _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f), q5_hi_vec(fb + 32 * (g + 4) + 4));
                                    s1_r0 = _mm256_add_epi16(s1_r0, _mm256_maddubs_epi16(w1h, std::bit_cast<__m256i>(activationWord<I>(a0, g + 4))));
                                    s1_r1 = _mm256_add_epi16(s1_r1, _mm256_maddubs_epi16(w1h, std::bit_cast<__m256i>(activationWord<I>(a1, g + 4))));
                                }
                            }
                            const __m256i dots_pair[2][2] = {
                                {
                                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d0_buf[0][0])), _mm256_madd_epi16(s0_r0, ones16)),
                                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d0_buf[0][1])), _mm256_madd_epi16(s0_r1, ones16))
                                },
                                {
                                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d0_buf[1][0])), _mm256_madd_epi16(s1_r0, ones16)),
                                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d0_buf[1][1])), _mm256_madd_epi16(s1_r1, ones16))
                                }
                            };
#pragma GCC unroll 2
                            for (int idx = 0; idx < 2; ++idx)
                            {
                                const int s = s0 + idx;
                                const int col = s * 8;
                                const I code = zeroExtendBytes<8>(unit + data_stride + col) |
                                               (L::nibbles(unit + data_stride + 64, col) << 8);
                                const __m256 sc = std::bit_cast<__m256>(L::staged(load<F>(sb_d[s]) * L::toFloat(code & 63)));
                                const __m256 mn = std::bit_cast<__m256>(L::staged(-load<F>(sb_dmin[s]) * L::toFloat((code >> 6) & 63)));
                                _mm256_store_ps(acc_buf[0][s], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(acc_buf[0][s]), dots_pair[idx][0], sc, a0.sum_qs, mn, scale_a0));
                                _mm256_store_ps(acc_buf[1][s], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(acc_buf[1][s]), dots_pair[idx][1], sc, a1.sum_qs, mn, scale_a1));
                            }
                        }
                    }
                }
                if constexpr (Tree == Reduction::OrderedPartitions)
                {
                    for (int r = 0; r < 2; ++r)
                        for (int s = 0; s < 8; ++s)
                        {
                            const __m256 v = _mm256_load_ps(acc_buf[r][s]);
                            _mm256_store_ps(reduced_buf[r][s],
                                partition == 0 ? v : addOrderedAVX2(_mm256_load_ps(reduced_buf[r][s]), v));
                        }
                }
                else
                {
                    for (int r = 0; r < 2; ++r)
                        for (int s = 0; s < 8; ++s)
                            _mm256_storeu_ps(output[r] + s * 8, _mm256_load_ps(acc_buf[r][s]));
                }
            }
            if constexpr (Tree == Reduction::OrderedPartitions)
            {
                for (int r = 0; r < 2; ++r)
                    for (int s = 0; s < 8; ++s)
                        _mm256_storeu_ps(output[r] + s * 8, _mm256_load_ps(reduced_buf[r][s]));
            }
            return;
        }
        const int pass_begin = SingleSubchunk ? (subchunk * Lanes) : 0;
        const int pass_end = SingleSubchunk ? (pass_begin + Lanes) : 64;
        for (int pass = pass_begin; pass < pass_end; pass += Lanes * strips)
        {
            F reduced[Rows][strips];
            // Ordered trees start every partition at positive zero and fold it
            // into the earlier ones in ascending order, exactly as rows() and
            // the nibble ordered kernels do. Contiguous K is one partition.
            const int partition_count = Tree == Reduction::OrderedPartitions ? partitions : 1;
            for (int partition = 0; partition < partition_count; ++partition)
            {
                F acc[Rows][strips];
#pragma GCC unroll 4
                for (std::size_t row = 0; row < Rows; ++row)
#pragma GCC unroll 4
                    for (int strip = 0; strip < strips; ++strip)
                        acc[row][strip] = Tree == Reduction::Contiguous && accumulate
                            ? load<F>(output[row] + (SingleSubchunk ? 0 : (pass + strip * Lanes))) : F{};
                const int first = Tree == Reduction::OrderedPartitions ? begin + partition * blocks_per_partition : begin;
                const int last = Tree == Reduction::OrderedPartitions ? std::min(first + blocks_per_partition, end) : end;
                for (int kb = first; kb < last;)
                {
                    // One superblock (or its ragged/partial intersection) at a time:
                    // its header stays resident in L1 and is widened per block, so
                    // no factor vector has to survive the block's decode.
                    const int superblock_end = std::min(last, static_cast<int>(geometry.superblockEnd(kb)));
                    const std::uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                    const std::uint8_t *unit = row_base + geometry.blockOffset(0, kb);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                    if constexpr (Codebook == 7 && Lanes == 16 && Rows <= 2 && strips == 4)
                    {
                        // Zero-spill linear cache-line-streaming Q5_K M=1..2 AVX-512 superblock traversal:
                        // hoist superblock (d, dmin) once per superblock, share decoded w_lo/w_hi across
                        // Rows, keep group/block loops compact (unroll 1), and stream dual-level T1+T0.
                        alignas(64) float sb_d_arr[4][16];
                        alignas(64) float sb_dmin_arr[4][16];
#pragma GCC unroll 4
                        for (int strip = 0; strip < 4; ++strip)
                        {
                            const I word = L::template superblockWords<7>(header, pass + strip * 16);
                            _mm512_store_ps(sb_d_arr[strip], std::bit_cast<__m512>(L::half(word)));
                            _mm512_store_ps(sb_dmin_arr[strip], std::bit_cast<__m512>(L::half(word >> 16)));
                        }
                        const int bpr = packed.blocks_per_row;
                        const int total_chunks = (packed.N + 63) / 64;
                        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
                        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
                        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
                        const std::uint8_t *const tail_next = next_chunk_data
                            ? next_chunk_data
                            : ((chunk + 1 < total_chunks)
                                ? (packed.interleavedBase() + geometry.blockOffset(chunk + 1, 0))
                                : nullptr);
                        auto emit_pf = [&](const char *p1, const char *p0, std::size_t off) noexcept {
                            if (use_t1)
                            {
                                if (p1 != nullptr) _mm_prefetch(p1 + off, _MM_HINT_T1);
                                if (p0 != nullptr) _mm_prefetch(p0 + off, _MM_HINT_T0);
                            }
                            else if (p1 != nullptr)
                            {
                                _mm_prefetch(p1 + off, _MM_HINT_T0);
                            }
                        };
                        const __m512i z15 = _mm512_set1_epi8(15);
                        const __m512i z16 = _mm512_set1_epi8(16);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (; kb < superblock_end; ++kb, unit += block_stride)
                        {
                            const char *const pf_t1 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                                row_base, tail_next, geometry, kb, end, bpr, pf_dist);
                            const char *const pf_t0 = use_t1
                                ? avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                                      row_base, tail_next, geometry, kb, end, bpr, pf_l1)
                                : nullptr;
                            auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                                const char *nh = nullptr;
                                if (kb + dist < end)
                                {
                                    if (kb + dist == superblock_end)
                                        nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, superblock_end));
                                }
                                else if (tail_next != nullptr && kb + dist == end)
                                {
                                    nh = reinterpret_cast<const char *>(tail_next + geometry.headerOffset(0, 0));
                                }
                                if (nh != nullptr)
                                {
                                    if constexpr (IsT1)
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T1);
                                        _mm_prefetch(nh + 64, _MM_HINT_T1);
                                        _mm_prefetch(nh + 128, _MM_HINT_T1);
                                        _mm_prefetch(nh + 192, _MM_HINT_T1);
                                    }
                                    else
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T0);
                                        _mm_prefetch(nh + 64, _MM_HINT_T0);
                                        _mm_prefetch(nh + 128, _MM_HINT_T0);
                                        _mm_prefetch(nh + 192, _MM_HINT_T0);
                                    }
                                }
                            };
                            if (use_t1)
                            {
                                prefetch_sb_hdr.template operator()<true>(pf_dist);
                                prefetch_sb_hdr.template operator()<false>(pf_l1);
                            }
                            else
                            {
                                prefetch_sb_hdr.template operator()<false>(pf_dist);
                            }
                            I dots[Rows][4]{};
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                const std::size_t goff = static_cast<std::size_t>(g) * 256u;
                                emit_pf(pf_t1, pf_t0, goff + 0u);
                                emit_pf(pf_t1, pf_t0, goff + 64u);
                                emit_pf(pf_t1, pf_t0, goff + 128u);
                                emit_pf(pf_t1, pf_t0, goff + 192u);
                                emit_pf(pf_t1, pf_t0, 1024u + static_cast<std::size_t>(g) * 64u);
                                I a_lo[Rows], a_hi[Rows];
#pragma GCC unroll 2
                                for (std::size_t r = 0; r < Rows; ++r)
                                {
                                    a_lo[r] = activationWord<I>(activation[r][kb], g);
                                    a_hi[r] = activationWord<I>(activation[r][kb], g + 4);
                                }
                                const std::uint8_t *const nib_base = unit + g * 256;
                                const std::uint8_t *const f_lo = unit + 1024 + 32 * g;
                                const std::uint8_t *const f_hi = unit + 1024 + 32 * (g + 4);
#pragma GCC unroll 4
                                for (int strip = 0; strip < 4; ++strip)
                                {
                                    const int col = pass + strip * 16;
                                    const __m512i raw = _mm512_loadu_si512(nib_base + col * 4);
                                    std::uint64_t m_lo, m_hi;
                                    std::memcpy(&m_lo, f_lo + col / 2, sizeof(m_lo));
                                    std::memcpy(&m_hi, f_hi + col / 2, sizeof(m_hi));
                                    const __m512i w_lo = _mm512_ternarylogic_epi32(
                                        _mm512_maskz_mov_epi8(m_lo, z16), raw, z15, 0xF8);
                                    const __m512i w_hi = _mm512_ternarylogic_epi32(
                                        _mm512_maskz_mov_epi8(m_hi, z16), _mm512_srli_epi32(raw, 4), z15, 0xF8);
#pragma GCC unroll 2
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        dots[r][strip] = SIMD<16>::dot(dots[r][strip], std::bit_cast<I>(w_lo), a_lo[r]);
                                        dots[r][strip] = SIMD<16>::dot(dots[r][strip], std::bit_cast<I>(w_hi), a_hi[r]);
                                    }
                                }
                            }
                            emit_pf(pf_t1, pf_t0, data_stride + 0u);
                            emit_pf(pf_t1, pf_t0, data_stride + 64u);
                            emit_pf(pf_t1, pf_t0, block_stride - 1u);
                            float scale_a[Rows];
                            int sum_qs[Rows];
#pragma GCC unroll 2
                            for (std::size_t r = 0; r < Rows; ++r)
                            {
                                scale_a[r] = nativeQuantisedFP16ScaleToFP32(activation[r][kb].d);
                                sum_qs[r] = activation[r][kb].sum_qs;
                            }
#pragma GCC unroll 4
                            for (int strip = 0; strip < 4; ++strip)
                            {
                                const int col = pass + strip * 16;
                                const I code = zeroExtendBytes<16>(unit + data_stride + col) |
                                               (L::nibbles(unit + data_stride + 64, col) << 8);
                                const F sbd = std::bit_cast<F>(_mm512_load_ps(sb_d_arr[strip]));
                                const F sbdm = std::bit_cast<F>(_mm512_load_ps(sb_dmin_arr[strip]));
                                const F scale0 = L::staged(sbd * L::toFloat(code & 63));
                                const F scale1 = L::staged(-sbdm * L::toFloat((code >> 6) & 63));
#pragma GCC unroll 2
                                for (std::size_t r = 0; r < Rows; ++r)
                                {
                                    acc[r][strip] = std::bit_cast<F>(accumulateCorrectedSingleScaleBlockAVX512(
                                        std::bit_cast<__m512>(acc[r][strip]), std::bit_cast<__m512i>(dots[r][strip]),
                                        std::bit_cast<__m512>(scale0), sum_qs[r],
                                        std::bit_cast<__m512>(scale1), scale_a[r], Policy));
                                }
                            }
                        }
                        continue;
                    }
#endif
                    if constexpr (Codebook == 7 && Lanes == 8 && Rows >= 2 && strips == 1)
                    {
                        // Zero-spill multi-row (Rows = 2..4) AVX2 Q5_K superblock-outer path:
                        // hoists superblock (d, dmin) once per superblock, keeps FP accumulators
                        // in L1d stack across the inner g-loop so live YMMs stay <= 12.
                        const I sb_word = L::template superblockWords<7>(header, pass);
                        alignas(32) float sb_d_buf[8], sb_dm_buf[8];
                        alignas(32) float acc_buf[Rows][8];
                        const F sb_d_v = L::half(sb_word);
                        const F sb_dm_v = L::half(sb_word >> 16);
                        std::memcpy(sb_d_buf, &sb_d_v, sizeof(F));
                        std::memcpy(sb_dm_buf, &sb_dm_v, sizeof(F));
#pragma GCC unroll 4
                        for (std::size_t r = 0; r < Rows; ++r)
                            std::memcpy(acc_buf[r], &acc[r][0], sizeof(F));
                        const __m256i ones16 = _mm256_set1_epi16(1);
                        for (; kb < superblock_end; ++kb, unit += block_stride)
                        {
                            const char *const pf = reinterpret_cast<const char *>(
                                unit + ((kb + 1 < last) ? block_stride : 0u));
                            __m256i dots[Rows];
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                dots[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                _mm_prefetch(pf + g * 256 + pass * 4, _MM_HINT_T0);
                                const I raw = load<I>(unit + g * 256 + pass * 4);
                                const __m256i w_lo = std::bit_cast<__m256i>(
                                    (raw & 0x0F0F0F0F) | Ops::template q5High<Rows >= 3>(unit + 1024 + 32 * g + pass / 2));
                                const __m256i w_hi = std::bit_cast<__m256i>(
                                    ((raw >> 4) & 0x0F0F0F0F) | Ops::template q5High<Rows >= 3>(unit + 1024 + 32 * (g + 4) + pass / 2));
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < Rows; ++r)
                                {
                                    const __m256i a_lo = std::bit_cast<__m256i>(activationWord<I>(activation[r][kb], g));
                                    const __m256i a_hi = std::bit_cast<__m256i>(activationWord<I>(activation[r][kb], g + 4));
                                    const __m256i p16 = _mm256_add_epi16(_mm256_maddubs_epi16(w_lo, a_lo),
                                                                         _mm256_maddubs_epi16(w_hi, a_hi));
                                    dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(p16, ones16));
                                }
                            }
                            const I code = zeroExtendBytes<8>(unit + data_stride + pass) |
                                           (L::nibbles(unit + data_stride + 64, pass) << 8);
                            const F scale0 = L::staged(load<F>(sb_d_buf) * L::toFloat(code & 63));
                            const F scale1 = L::staged(-load<F>(sb_dm_buf) * L::toFloat((code >> 6) & 63));
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                            {
                                const Q8_1Block &a = activation[r][kb];
                                _mm256_store_ps(acc_buf[r], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(acc_buf[r]), dots[r],
                                    std::bit_cast<__m256>(scale0), a.sum_qs,
                                    std::bit_cast<__m256>(scale1), nativeQuantisedFP16ScaleToFP32(a.d)));
                            }
                        }
#pragma GCC unroll 4
                        for (std::size_t r = 0; r < Rows; ++r)
                            acc[r][0] = load<F>(acc_buf[r]);
                        continue;
                    }
                    for (; kb < superblock_end; ++kb, unit += block_stride)
                    {
                        // Re-read the L1-resident header in every block: hoisting its
                        // widened factors out of the block loop would only spill them.
                        const std::uint8_t *block_header = header;
                        asm("" : "+r"(block_header));
    #pragma GCC unroll 4
                        for (int strip = 0; strip < strips; ++strip)
                        {
                            const int column = pass + strip * Lanes;
                            I dots[Rows]{};
                            [[maybe_unused]] I code;
                            if constexpr (Codebook == 11)
                            {
                                dotGroups<Lanes, Rows>(std::integer_sequence<int, 0, 1, 2, 3, 4, 5, 6, 7>{}, activation, kb,
                                    [&]<int Group>() { return decodeIQ3S<Lanes, Group>(unit, column); }, dots);
                                code = L::nibbles(unit + data_stride, column);
                            }
                            else
                            {
                                // Groups g and g + 4 share nibble word g: visit them together.
                                dotGroups<Lanes, Rows>(std::integer_sequence<int, 0, 4, 1, 5, 2, 6, 3, 7>{}, activation, kb,
                                    [&]<int Group>() {
                                        return decodeQ5K<Lanes, Group>(unit, column, load<I>(unit + (Group % 4) * 256 + column * 4));
                                    }, dots);
                                code = zeroExtendBytes<Lanes>(unit + data_stride + column) |
                                       (L::nibbles(unit + data_stride + 64, column) << 8);
                            }
                            // The codec's widened factors: iq3sSourceScale() and reconstruct<7>().
                            F scale0, scale1{};
                            if constexpr (Codebook == 11)
                            {
                                const I word = L::template superblockWords<11>(block_header, column);
                                scale0 = L::half(word) * L::toFloat(2 * (code & 15) + 1);
                            }
                            else
                            {
                                const I word = L::template superblockWords<7>(block_header, column);
                                const F dmin = L::half(word >> 16);
                                scale0 = L::staged(L::half(word) * L::toFloat(code & 63));
                                scale1 = L::staged(-dmin * L::toFloat((code >> 6) & 63));
                            }
    #pragma GCC unroll 4
                            for (std::size_t row = 0; row < Rows; ++row)
                            {
                                const Q8_1Block &a = activation[row][kb];
                                const auto dot = dots[row] - center * static_cast<int>(a.sum_qs);
                                const float scale_a = nativeQuantisedFP16ScaleToFP32(a.d);
                                if constexpr (Lanes == 8)
                                {
                                    if constexpr (Layout::affine)
                                        acc[row][strip] = std::bit_cast<F>(accumulateCorrectedSingleScaleBlockAVX2(
                                            std::bit_cast<__m256>(acc[row][strip]), std::bit_cast<__m256i>(dot),
                                            std::bit_cast<__m256>(scale0), a.sum_qs, std::bit_cast<__m256>(scale1), scale_a, Policy));
                                    else
                                        acc[row][strip] = std::bit_cast<F>(accumulateSingleScaleBlockAVX2(
                                            std::bit_cast<__m256>(acc[row][strip]), std::bit_cast<__m256i>(dot),
                                            std::bit_cast<__m256>(scale0), scale_a, Policy));
                                }
    #if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
                                else
                                {
                                    if constexpr (Layout::affine)
                                        acc[row][strip] = std::bit_cast<F>(accumulateCorrectedSingleScaleBlockAVX512(
                                            std::bit_cast<__m512>(acc[row][strip]), std::bit_cast<__m512i>(dot),
                                            std::bit_cast<__m512>(scale0), a.sum_qs, std::bit_cast<__m512>(scale1), scale_a, Policy));
                                    else
                                        acc[row][strip] = std::bit_cast<F>(accumulateSingleScaleBlockAVX512(
                                            std::bit_cast<__m512>(acc[row][strip]), std::bit_cast<__m512i>(dot),
                                            std::bit_cast<__m512>(scale0), scale_a, Policy));
                                }
#endif
                            }
                        }
                    }
                }
#pragma GCC unroll 4
                for (std::size_t row = 0; row < Rows; ++row)
#pragma GCC unroll 4
                    for (int strip = 0; strip < strips; ++strip)
                        reduced[row][strip] = partition == 0 ? acc[row][strip] : foldOrdered<Lanes>(reduced[row][strip], acc[row][strip]);
            }
#pragma GCC unroll 4
            for (std::size_t row = 0; row < Rows; ++row)
#pragma GCC unroll 4
                for (int strip = 0; strip < strips; ++strip)
                    std::memcpy(output[row] + (SingleSubchunk ? 0 : (pass + strip * Lanes)), &reduced[row][strip], sizeof(F));
        }
    }

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    /**
     * @brief AVX-512 Q4_K / IQ4_XS tile under one fixed FP32 policy and K tree.
     * @tparam Codebook 5 (Q4_K) or 4 (IQ4_XS).
     * @tparam Rows Rows sharing each decoded weight vector.
     * @tparam Policy Prepared numerical policy.
     *
     * Traversal: chunk row -> source superblock -> block -> 16-column strip, so
     * the chunk row streams once in order. Each strip widens its superblock d
     * once and keeps it in registers for the superblock's blocks; the codec
     * then combines it with each block's code exactly as reconstruct<5>()
     * (with q4KBase()) and sourceScaleFactors() do. Every column still visits
     * ascending K with its own accumulator, so the bytes are unchanged.
     */
    template <int Codebook, std::size_t Rows, Reduction Tree, CPUProjectionNumericalPolicy Policy, typename Packed,
              bool SingleSubchunk = false>
    LLAMINAR_MULTISCALE_EXACT inline void nibblePolicy(const Packed &packed,
        const std::array<const Q8_1Block *, Rows> &activation, const std::array<float *, Rows> &output, int chunk,
        int begin, int end, bool accumulate, int partitions, int blocks_per_partition, __m512i decode_lut, int lut_bias,
        int subchunk = 0, const std::uint8_t *next_chunk_data = nullptr)
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        using Layout = SingleScaleLayout<Codebook>;
        static_assert(Layout::nibbles);
        using Ops = SIMD<16>;
        using I = typename Ops::I;
        using F = typename Ops::F;
        using L = coded_metadata::Lanes<Ops>;
        constexpr int strips = SingleSubchunk ? 1 : (Rows <= 4 ? 4 : (Rows <= 6 ? 2 : 1));
        constexpr auto encoding = Layout::encoding;
        constexpr std::size_t data_stride = preparedDataStride(encoding, Codebook);
        constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, Layout::affine, Codebook);
        // IQ4_XS LUT bytes are lut_bias + w; Q4_K nibbles are unsigned already.
        const int center = Codebook == 4 ? lut_bias : 0;
        const auto geometry = preparedBlockGeometry(encoding, Layout::affine, Codebook,
                                                    static_cast<std::size_t>(packed.blocks_per_row),
                                                    static_cast<std::size_t>(packed.superblock_phase));
        // Once per call, cold: the walk range is admitted, so every superblock
        // step below advances; requireSingleScaleTile() admitted the ordered
        // plan's int arithmetic.
        requireSuperblockWalk(begin, end, geometry.blocks_per_row, geometry.phase);
        const std::uint8_t *const row_base = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
        const int pass_begin = SingleSubchunk ? (subchunk * 16) : 0;
        const int pass_end = SingleSubchunk ? ((subchunk + 1) * 16) : 64;
        const int partition_count = Tree == Reduction::OrderedPartitions ? partitions : 1;
        // Partition outer, 16-column pass inner: keeps each bounded K-partition
        // (e.g. 20 blocks = 23 KB of Q4_K weights + 8-12 activation rows) L1d-hot
        // across all four column passes while preserving identical ascending
        // partition fold order into output[row].
        for (int partition = 0; partition < partition_count; ++partition)
        {
            const int first = Tree == Reduction::OrderedPartitions ? begin + partition * blocks_per_partition : begin;
            const int last = Tree == Reduction::OrderedPartitions ? std::min(first + blocks_per_partition, end) : end;
            const int total_chunks = (packed.N + 63) / 64;
            const std::uint8_t *const tail_next = next_chunk_data
                ? next_chunk_data
                : ((chunk + 1 < total_chunks)
                    ? (packed.interleavedBase() + geometry.blockOffset(chunk + 1, 0))
                    : nullptr);
            for (int pass = pass_begin; pass < pass_end; pass += 16 * strips)
            {
                F acc[Rows][strips];
#pragma GCC unroll 12
                for (std::size_t row = 0; row < Rows; ++row)
#pragma GCC unroll 4
                    for (int strip = 0; strip < strips; ++strip)
                        acc[row][strip] = Tree == Reduction::Contiguous && accumulate
                            ? load<F>(output[row] + (SingleSubchunk ? 0 : (pass + strip * 16))) : F{};
                const int bpr = packed.blocks_per_row;
                const int pf_dist_m1 = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
                const int pf_l1_m1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
                const bool use_t1_m1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
                auto emit_pf_m1 = [&](const char *p1, const char *p0, std::size_t off) noexcept {
                    if (use_t1_m1)
                    {
                        if (p1 != nullptr) _mm_prefetch(p1 + off, _MM_HINT_T1);
                        if (p0 != nullptr) _mm_prefetch(p0 + off, _MM_HINT_T0);
                    }
                    else if (p1 != nullptr)
                    {
                        _mm_prefetch(p1 + off, _MM_HINT_T0);
                    }
                };
                for (int kb = first; kb < last;)
                {
                    const int superblock_end = std::min(last, static_cast<int>(geometry.superblockEnd(kb)));
                    const std::uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                    const std::uint8_t *const first_unit = row_base + geometry.blockOffset(0, kb);
                    const std::uint8_t *unit = first_unit;
                    if constexpr ((Codebook == 5 || Codebook == 4) && Rows <= 2 && strips == 4 && !SingleSubchunk)
                    {
                        // Zero-spill linear cache-line-streaming Q4_K / IQ4_XS M=1..2 AVX-512 superblock traversal:
                        // hoists superblock factors once per superblock (stack-backed so M=2 fits in ZMMs with 0
                        // spills), shares decoded nibbles/LUTs and block scales across Rows, keeps group & block loops
                        // compact (unroll 1) for DSB uOp cache, and streams cache-adaptive dual-level T1+T0 prefetches.
                        alignas(64) float sb_d_arr[4][16];
                        [[maybe_unused]] alignas(64) float sb_dmin_arr[4][16];
#pragma GCC unroll 4
                        for (int strip = 0; strip < 4; ++strip)
                        {
                            if constexpr (Codebook == 5)
                            {
                                const I sb_word = L::template superblockWords<5>(header, pass + strip * 16);
                                _mm512_store_ps(sb_d_arr[strip], std::bit_cast<__m512>(L::half(sb_word)));
                                _mm512_store_ps(sb_dmin_arr[strip], std::bit_cast<__m512>(L::half(sb_word >> 16)));
                            }
                            else
                            {
                                _mm512_store_ps(sb_d_arr[strip],
                                                std::bit_cast<__m512>(iq4xsBases<16>(header, pass + strip * 16)));
                            }
                        }
                        const __m512i mask0f = _mm512_set1_epi8(0x0F);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int k = kb; k < superblock_end; ++k, unit += block_stride)
                        {
                            const char *const pf_t1 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                                row_base, tail_next, geometry, k, end, bpr, pf_dist_m1);
                            const char *const pf_t0 = use_t1_m1
                                ? avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                                      row_base, tail_next, geometry, k, end, bpr, pf_l1_m1)
                                : nullptr;
                            auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                                const char *nh = nullptr;
                                if (k + dist < end)
                                {
                                    if (k + dist == superblock_end)
                                        nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, superblock_end));
                                }
                                else if (tail_next != nullptr && k + dist == end)
                                {
                                    nh = reinterpret_cast<const char *>(tail_next + geometry.headerOffset(0, 0));
                                }
                                if (nh != nullptr)
                                {
                                    if constexpr (IsT1)
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T1);
                                        _mm_prefetch(nh + 64, _MM_HINT_T1);
                                        if constexpr (Codebook == 5)
                                        {
                                            _mm_prefetch(nh + 128, _MM_HINT_T1);
                                            _mm_prefetch(nh + 192, _MM_HINT_T1);
                                        }
                                    }
                                    else
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T0);
                                        _mm_prefetch(nh + 64, _MM_HINT_T0);
                                        if constexpr (Codebook == 5)
                                        {
                                            _mm_prefetch(nh + 128, _MM_HINT_T0);
                                            _mm_prefetch(nh + 192, _MM_HINT_T0);
                                        }
                                    }
                                }
                            };
                            if (use_t1_m1)
                            {
                                prefetch_sb_hdr.template operator()<true>(pf_dist_m1);
                                prefetch_sb_hdr.template operator()<false>(pf_l1_m1);
                            }
                            else
                            {
                                prefetch_sb_hdr.template operator()<false>(pf_dist_m1);
                            }
                            I dots[Rows][4]{};
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                const std::size_t goff = static_cast<std::size_t>(g) * 256u;
                                emit_pf_m1(pf_t1, pf_t0, goff + 0u);
                                emit_pf_m1(pf_t1, pf_t0, goff + 64u);
                                emit_pf_m1(pf_t1, pf_t0, goff + 128u);
                                emit_pf_m1(pf_t1, pf_t0, goff + 192u);
                                I a_lo[Rows], a_hi[Rows];
#pragma GCC unroll 2
                                for (std::size_t r = 0; r < Rows; ++r)
                                {
                                    a_lo[r] = activationWord<I>(activation[r][k], g);
                                    a_hi[r] = activationWord<I>(activation[r][k], g + 4);
                                }
                                const std::uint8_t *const nib_base = unit + g * 256;
#pragma GCC unroll 4
                                for (int strip = 0; strip < 4; ++strip)
                                {
                                    const int col = pass + strip * 16;
                                    const __m512i raw = _mm512_loadu_si512(nib_base + col * 4);
                                    __m512i w_lo = _mm512_and_si512(raw, mask0f);
                                    __m512i w_hi = _mm512_and_si512(_mm512_srli_epi32(raw, 4), mask0f);
                                    if constexpr (Codebook == 4)
                                    {
                                        w_lo = _mm512_shuffle_epi8(decode_lut, w_lo);
                                        w_hi = _mm512_shuffle_epi8(decode_lut, w_hi);
                                    }
#pragma GCC unroll 2
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        dots[r][strip] = SIMD<16>::dot(dots[r][strip], std::bit_cast<I>(w_lo), a_lo[r]);
                                        dots[r][strip] = SIMD<16>::dot(dots[r][strip], std::bit_cast<I>(w_hi), a_hi[r]);
                                    }
                                }
                            }
                            emit_pf_m1(pf_t1, pf_t0, data_stride + 0u);
                            if constexpr (Codebook == 5)
                            {
                                emit_pf_m1(pf_t1, pf_t0, data_stride + 64u);
                                emit_pf_m1(pf_t1, pf_t0, block_stride - 1u);
                            }
                            const std::uint8_t *const planes = unit + data_stride;
                            float scale_a[Rows];
                            [[maybe_unused]] int sum_qs[Rows];
                            [[maybe_unused]] int center_term[Rows];
#pragma GCC unroll 2
                            for (std::size_t r = 0; r < Rows; ++r)
                            {
                                scale_a[r] = nativeQuantisedFP16ScaleToFP32(activation[r][k].d);
                                sum_qs[r] = activation[r][k].sum_qs;
                                center_term[r] = center * static_cast<int>(activation[r][k].sum_qs);
                            }
#pragma GCC unroll 4
                            for (int strip = 0; strip < 4; ++strip)
                            {
                                const int col = pass + strip * 16;
                                if constexpr (Codebook == 5)
                                {
                                    const F sbd = std::bit_cast<F>(_mm512_load_ps(sb_d_arr[strip]));
                                    const F sbdm = std::bit_cast<F>(_mm512_load_ps(sb_dmin_arr[strip]));
                                    const coded_metadata::Q4KBaseFactors<F> q4k{sbd, sbdm};
                                    const auto factors = coded_metadata::reconstruct<5, Ops>(
                                        q4kCodes<16>(planes, col), q4k);
#pragma GCC unroll 2
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        acc[r][strip] = std::bit_cast<F>(accumulateCorrectedSingleScaleBlockAVX512(
                                            std::bit_cast<__m512>(acc[r][strip]),
                                            std::bit_cast<__m512i>(dots[r][strip]),
                                            std::bit_cast<__m512>(factors.primary), sum_qs[r],
                                            std::bit_cast<__m512>(factors.secondary), scale_a[r], Policy));
                                    }
                                }
                                else
                                {
                                    const F sbd = std::bit_cast<F>(_mm512_load_ps(sb_d_arr[strip]));
                                    const auto scale0 = coded_metadata::sourceScaleFactors<kNativeQuantisedIQ4XSSourceScaleCodebook, Ops>(
                                        iq4xsCodes<16>(planes, col), sbd).primary;
#pragma GCC unroll 2
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        acc[r][strip] = std::bit_cast<F>(accumulateSingleScaleBlockAVX512(
                                            std::bit_cast<__m512>(acc[r][strip]),
                                            std::bit_cast<__m512i>(dots[r][strip] - center_term[r]),
                                            std::bit_cast<__m512>(scale0), scale_a[r], Policy));
                                    }
                                }
                            }
                        }
                        kb = superblock_end;
                        continue;
                    }
                    // Widen every strip's superblock d once; it stays in registers
                    // for the superblock's blocks. For single-strip wide prefill
                    // tiles (strips == 1), Q4_K's superblock dmin also fits in one
                    // ZMM register and avoids 8x redundant FP16->FP32 widens.
                    F base[strips];
                    [[maybe_unused]] F dmin_hoisted[strips <= 2 ? strips : 1]{};
#pragma GCC unroll 4
                    for (int strip = 0; strip < strips; ++strip)
                    {
                        if constexpr (Codebook == 5)
                        {
                            const I sb_word = L::template superblockWords<5>(header, pass + strip * 16);
                            base[strip] = L::half(sb_word);
                            if constexpr (strips <= 2)
                                dmin_hoisted[strip] = L::half(sb_word >> 16);
                        }
                        else
                        {
                            base[strip] = iq4xsBases<16>(header, pass + strip * 16);
                        }
                    }
                    for (int k = kb; k < superblock_end; ++k, unit += block_stride)
                    {
#pragma GCC unroll 4
                        for (int strip = 0; strip < strips; ++strip)
                        {
                            const int column = pass + strip * 16;
                            I dots[Rows]{};
                            // Groups g and g + 4 share nibble word g: visit them together.
                            dotGroups<16, Rows>(std::integer_sequence<int, 0, 4, 1, 5, 2, 6, 3, 7>{}, activation, k,
                                [&]<int Group>() {
                                    const I raw = load<I>(unit + (Group % 4) * 256 + column * 4);
                                    const I nibble = (Group < 4 ? raw : raw >> 4) & 0x0F0F0F0F;
                                    if constexpr (Codebook == 4)
                                        return std::bit_cast<I>(_mm512_shuffle_epi8(decode_lut, std::bit_cast<__m512i>(nibble)));
                                    else
                                        return nibble;
                                }, dots);
                            const std::uint8_t *const planes = unit + data_stride;
                            F scale0, scale1{};
                            if constexpr (Codebook == 5)
                            {
                                F dmin_val;
                                if constexpr (strips <= 2)
                                {
                                    dmin_val = dmin_hoisted[strip];
                                }
                                else
                                {
                                    const std::uint8_t *block_header = header;
                                    asm("" : "+r"(block_header));
                                    dmin_val = L::half(L::template superblockWords<5>(block_header, column) >> 16);
                                }
                                const coded_metadata::Q4KBaseFactors<F> q4k{base[strip], dmin_val};
                                const auto factors = coded_metadata::reconstruct<5, Ops>(
                                    q4kCodes<16>(planes, column), q4k);
                                scale0 = factors.primary;
                                scale1 = factors.secondary;
                            }
                            else
                                scale0 = coded_metadata::sourceScaleFactors<kNativeQuantisedIQ4XSSourceScaleCodebook, Ops>(
                                    iq4xsCodes<16>(planes, column), base[strip]).primary;
#pragma GCC unroll 12
                            for (std::size_t row = 0; row < Rows; ++row)
                            {
                                const Q8_1Block &a = activation[row][k];
                                const auto dot = dots[row] - center * static_cast<int>(a.sum_qs);
                                const float scale_a = nativeQuantisedFP16ScaleToFP32(a.d);
                                if constexpr (Layout::affine)
                                    acc[row][strip] = std::bit_cast<F>(accumulateCorrectedSingleScaleBlockAVX512(
                                        std::bit_cast<__m512>(acc[row][strip]), std::bit_cast<__m512i>(dot),
                                        std::bit_cast<__m512>(scale0), a.sum_qs, std::bit_cast<__m512>(scale1), scale_a, Policy));
                                else
                                    acc[row][strip] = std::bit_cast<F>(accumulateSingleScaleBlockAVX512(
                                        std::bit_cast<__m512>(acc[row][strip]), std::bit_cast<__m512i>(dot),
                                        std::bit_cast<__m512>(scale0), scale_a, Policy));
                            }
                        }
                    }
                    kb = superblock_end;
                }
#pragma GCC unroll 12
                for (std::size_t row = 0; row < Rows; ++row)
#pragma GCC unroll 4
                    for (int strip = 0; strip < strips; ++strip)
                    {
                        float *const dst = output[row] + (SingleSubchunk ? 0 : (pass + strip * 16));
                        const F out_val = (partition == 0) ? acc[row][strip]
                                                           : foldOrdered<16>(load<F>(dst), acc[row][strip]);
                        std::memcpy(dst, &out_val, sizeof(F));
                    }
            }
        }
    }

#endif

    /**
     * @brief Validate a requested K interval and, for ordered trees, its exact partition geometry.
     * @throws std::invalid_argument For a chunk, K interval or partition tree outside the admitted matrix.
     *
     * The K interval is the kernel's walk range, 0 <= begin <= end <=
     * blocks_per_row, exactly as its entry's requireSuperblockWalk() admits it.
     * An empty trailing K tile of a short row is legal and contributes positive
     * zero; its producers hand it over as [blocks, blocks) (orderedKTileBegin()),
     * never reversed. A reversed interval is rejected here, recoverably, before
     * the fatal entry admission is reached.
     */
    template <Reduction Tree, typename Packed>
    inline void requireSingleScaleTile(const Packed &packed, int chunk, int begin, int end, int partitions,
                                       int blocks_per_partition)
    {
        if (chunk < 0 || chunk >= packed.N_padded / 64 || begin < 0 || begin > end || end > packed.blocks_per_row)
            throw std::invalid_argument("Multi-scale CPU tile is outside its admitted geometry");
        if constexpr (Tree == Reduction::OrderedPartitions)
            // The shared authority's exact int arithmetic bound (begin + partitions
            // * width <= INT_MAX), keeping this API's recoverable rejection.
            if (blocks_per_partition <= 0 ||
                !admitsOrderedPartitionArithmetic(begin, end, partitions, blocks_per_partition))
                throw std::invalid_argument("Multi-scale CPU tile requires an exact bounded ordered K tree");
    }

    /**
     * @brief AVX2 Q4_K (5) or IQ4_XS (4) superblock-outer streaming tile (Rows = 1..4).
     *
     * Eliminates 8-pass half-cache-line thrashing and per-block superblock geometry/header
     * reloads on AVX2: Q4_K M=1 streams 32 columns (4 YMMs = 2 full 64B cache lines) with
     * 8-group INT16 accumulation (1 vpmaddwd/strip/block); IQ4_XS M=1 streams 16 columns
     * (2 YMMs = 1 full 64B cache line) with hoisted superblock bases and shared abs(a);
     * Rows = 2..4 stream 8 columns with hoisted superblock factors in a single DRAM pass.
     * Ordered partitions retain superblock header caching across partition boundaries and
     * exact addOrderedAVX2() folds (0-ULP bit-identical, NaN payloads included).
     */
    template <int Codebook, std::size_t Rows, Reduction Tree, CPUProjectionNumericalPolicy Policy, typename Packed>
    LLAMINAR_MULTISCALE_EXACT inline void nibblePolicyAVX2(
        const Packed &packed,
        const std::array<const Q8_1Block *, Rows> &activation,
        const std::array<float *, Rows> &output,
        int chunk,
        int begin,
        int end,
        bool accumulate,
        int partitions,
        int blocks_per_partition,
        __m256i decode_lut,
        const std::uint8_t *next_chunk_data = nullptr)
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(Codebook == 4 || Codebook == 5);
        static_assert(Rows >= 1 && Rows <= 4);
        using Layout = SingleScaleLayout<Codebook>;
        using Ops = SIMD<8>;
        using I = typename Ops::I;
        using F = typename Ops::F;
        using L = coded_metadata::Lanes<Ops>;
        constexpr auto encoding = Layout::encoding;
        constexpr std::size_t data_stride = preparedDataStride(encoding, Codebook);
        constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, Layout::affine, Codebook);
        const auto geometry = preparedBlockGeometry(encoding, Layout::affine, Codebook,
                                                    static_cast<std::size_t>(packed.blocks_per_row),
                                                    static_cast<std::size_t>(packed.superblock_phase));
        requireSuperblockWalk(begin, end, geometry.blocks_per_row, geometry.phase);
        const std::uint8_t *const row_base = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
        const int partition_count = Tree == Reduction::OrderedPartitions ? partitions : 1;

        if constexpr (Codebook == 5 && Rows == 1)
        {
            // Two-half interleaved Q4_K M=1 AVX2 kernel (0-ULP bit-exact):
            // 1) Splits each 64-col block into two 32-col halves so scale staging overlaps DRAM
            //    fetches of the next half/block with 4 pinned YMM accumulators (zero dot_buf spills).
            // 2) Unpacks superblock (d, -dmin) headers via vpshufb + vcvtph2ps and stages FP16
            //    factors with hoisted -0.0 canonicalization mask.
            // 3) Dedicated <bool UseT1> specialization with evenly interleaved 64B T1+T0 prefetches.
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            const __m256i mask63 = _mm256_set1_epi32(63);
            const __m256i ones16 = _mm256_set1_epi16(1);
            const __m128i m0f_128 = _mm_set1_epi8(0x0F);
            const __m128i neg0_16 = _mm_set1_epi16(static_cast<short>(0x8000u));
            const __m256 sign_mask = _mm256_set1_ps(-0.0f);
            const __m128i lo16_shuf = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
            const __m128i hi16_shuf = _mm_setr_epi8(2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1);
            const int bpr = packed.blocks_per_row;
            const int pf_dist = avx2_cache_plan::decodeStreamSuperblockPrefetchBlocksAVX2(block_stride);
            const int pf_l1 = avx2_cache_plan::decodeStreamSuperblockL1PrefetchBlocksAVX2(block_stride);
            const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();

            auto run_q4k = [&]<bool UseT1>() LLAMINAR_MULTISCALE_EXACT {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
                alignas(32) float reduced_buf[8][8]{};
                alignas(32) float acc_buf[8][8];
                alignas(32) float sb_d[8][8], sb_neg_dmin[8][8];
                int cur_sb_end = -1;
                auto staged_avx2 = [&](__m256 v) noexcept -> __m256 {
                    const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    const __m128i clean = _mm_andnot_si128(_mm_cmpeq_epi16(h, neg0_16), h);
                    return _mm256_cvtph_ps(clean);
                };
                for (int partition = 0; partition < partition_count; ++partition)
                {
                    for (int s = 0; s < 8; ++s)
                        _mm256_store_ps(acc_buf[s],
                            (Tree == Reduction::Contiguous && accumulate)
                                ? _mm256_loadu_ps(output[0] + s * 8) : _mm256_setzero_ps());
                    const int first = Tree == Reduction::OrderedPartitions ? begin + partition * blocks_per_partition : begin;
                    const int last = Tree == Reduction::OrderedPartitions ? std::min(first + blocks_per_partition, end) : end;
                    const std::uint8_t *const tail_next = next_chunk_data;
                    for (int kb = first; kb < last;)
                    {
                        if (kb >= cur_sb_end)
                        {
                            cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                            const std::uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                            for (int s = 0; s < 8; ++s)
                            {
                                const __m128i w0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(header + s * 32 + 0));
                                const __m128i w1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(header + s * 32 + 16));
                                const __m128i dh = _mm_unpacklo_epi64(_mm_shuffle_epi8(w0, lo16_shuf), _mm_shuffle_epi8(w1, lo16_shuf));
                                const __m128i mh = _mm_unpacklo_epi64(_mm_shuffle_epi8(w0, hi16_shuf), _mm_shuffle_epi8(w1, hi16_shuf));
                                _mm256_store_ps(sb_d[s], _mm256_cvtph_ps(dh));
                                _mm256_store_ps(sb_neg_dmin[s], _mm256_xor_ps(_mm256_cvtph_ps(mh), sign_mask));
                            }
                        }
                        const int sub_end = std::min(last, cur_sb_end);
                        const std::uint8_t *unit = row_base + geometry.blockOffset(0, kb);
                        for (; kb < sub_end; ++kb, unit += block_stride)
                        {
                            const char *const unit_c = reinterpret_cast<const char *>(unit);
                            const char *const raw_t1 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                                row_base, tail_next, geometry, kb, end, bpr, pf_dist);
                            const char *const pf_t1 = raw_t1 ? raw_t1 : unit_c;
                            [[maybe_unused]] const char *pf_t0 = unit_c;
                            if constexpr (UseT1)
                            {
                                const char *const raw_t0 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                                    row_base, tail_next, geometry, kb, end, bpr, pf_l1);
                                if (raw_t0)
                                    pf_t0 = raw_t0;
                            }
                            auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                                const char *nh = nullptr;
                                if (kb + dist < end)
                                {
                                    if (kb + dist == cur_sb_end)
                                        nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, cur_sb_end));
                                }
                                else if (tail_next != nullptr && kb + dist == end)
                                {
                                    nh = reinterpret_cast<const char *>(tail_next + geometry.headerOffset(0, 0));
                                }
                                if (nh != nullptr)
                                {
                                    if constexpr (IsT1)
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T1);
                                        _mm_prefetch(nh + 64, _MM_HINT_T1);
                                        _mm_prefetch(nh + 128, _MM_HINT_T1);
                                        _mm_prefetch(nh + 192, _MM_HINT_T1);
                                    }
                                    else
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T0);
                                        _mm_prefetch(nh + 64, _MM_HINT_T0);
                                        _mm_prefetch(nh + 128, _MM_HINT_T0);
                                        _mm_prefetch(nh + 192, _MM_HINT_T0);
                                    }
                                }
                            };
                            if constexpr (UseT1)
                            {
                                prefetch_sb_hdr.template operator()<true>(pf_dist);
                                prefetch_sb_hdr.template operator()<false>(pf_l1);
                            }
                            else
                            {
                                prefetch_sb_hdr.template operator()<false>(pf_dist);
                            }
                            auto pf_line = [&](std::size_t off) noexcept {
                                if constexpr (UseT1)
                                {
                                    _mm_prefetch(pf_t1 + off, _MM_HINT_T1);
                                    _mm_prefetch(pf_t0 + off, _MM_HINT_T0);
                                }
                                else
                                {
                                    _mm_prefetch(pf_t1 + off, _MM_HINT_T0);
                                }
                            };

                            const Q8_1Block &a = activation[0][kb];
                            const float scale_a = nativeQuantisedFP16ScaleToFP32(a.d);
                            std::int32_t act_words[8];
                            std::memcpy(act_words, a.qs, 32);
                            const std::uint8_t *const planes = unit + data_stride;

                            for (int half = 0; half < 2; ++half)
                            {
                                const std::size_t hoff = static_cast<std::size_t>(half) * 128u;
                                __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
                                __m256i s2 = _mm256_setzero_si256(), s3 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g)
                                {
                                    const std::size_t goff = static_cast<std::size_t>(g) * 256u + hoff;
                                    const __m256i a_lo = _mm256_set1_epi32(act_words[g]);
                                    const __m256i a_hi = _mm256_set1_epi32(act_words[g + 4]);
                                    const std::uint8_t *const nb = unit + goff;
                                    auto step = [&](const std::uint8_t *p, __m256i &sv) noexcept {
                                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
                                        sv = _mm256_add_epi16(sv, _mm256_add_epi16(
                                            _mm256_maddubs_epi16(_mm256_and_si256(raw, mask0f), a_lo),
                                            _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f), a_hi)));
                                    };
                                    pf_line(goff + 0u);  step(nb + 0, s0);  step(nb + 32, s1);
                                    pf_line(goff + 64u); step(nb + 64, s2); step(nb + 96, s3);
                                }
                                pf_line(data_stride + static_cast<std::size_t>(half) * 64u);

                                const __m256i ds[4] = {
                                    _mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16),
                                    _mm256_madd_epi16(s2, ones16), _mm256_madd_epi16(s3, ones16)
                                };
                                const int s_base = half * 4;
#pragma GCC unroll 4
                                for (int i = 0; i < 4; ++i)
                                {
                                    const int s = s_base + i;
                                    const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(planes + s * 8)));
                                    std::int32_t pk4;
                                    std::memcpy(&pk4, planes + 64 + s * 4, sizeof(pk4));
                                    const __m128i nb = _mm_cvtsi32_si128(pk4);
                                    const __m128i unp = _mm_and_si128(_mm_unpacklo_epi8(nb, _mm_srli_epi16(nb, 4)), m0f_128);
                                    const __m256i sc_i = _mm256_and_si256(b, mask63);
                                    const __m256i mn_i = _mm256_or_si256(_mm256_srli_epi32(b, 6), _mm256_slli_epi32(_mm256_cvtepu8_epi32(unp), 2));
                                    const __m256 sc = staged_avx2(_mm256_mul_ps(_mm256_load_ps(sb_d[s]), _mm256_cvtepi32_ps(sc_i)));
                                    const __m256 mn = staged_avx2(_mm256_mul_ps(_mm256_load_ps(sb_neg_dmin[s]), _mm256_cvtepi32_ps(mn_i)));
                                    _mm256_store_ps(acc_buf[s], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                        _mm256_load_ps(acc_buf[s]), ds[i], sc, a.sum_qs, mn, scale_a));
                                }
                            }
                        }
                    }
                    if constexpr (Tree == Reduction::OrderedPartitions)
                    {
                        for (int s = 0; s < 8; ++s)
                        {
                            const __m256 v = _mm256_load_ps(acc_buf[s]);
                            _mm256_store_ps(reduced_buf[s],
                                partition == 0 ? v : addOrderedAVX2(_mm256_load_ps(reduced_buf[s]), v));
                        }
                    }
                    else
                    {
                        for (int s = 0; s < 8; ++s)
                            _mm256_storeu_ps(output[0] + s * 8, _mm256_load_ps(acc_buf[s]));
                    }
                }
                if constexpr (Tree == Reduction::OrderedPartitions)
                {
                    for (int s = 0; s < 8; ++s)
                        _mm256_storeu_ps(output[0] + s * 8, _mm256_load_ps(reduced_buf[s]));
                }
            };
            if (use_t1)
                run_q4k.template operator()<true>();
            else
                run_q4k.template operator()<false>();
            return;
        }

        if constexpr (Codebook == 5 && Rows == 2)
        {
            // Single-linear-pass block-outer Q4_K M=2 (TwoTermQ8 / grouped) AVX2 kernel:
            // processes 2 strips (16 cols = full 64B cache line) per z with 4 INT16 accumulators
            // across all 8 groups (only 4 vpmaddwd/16-cols), shared activation broadcasts across
            // both strips, zero hot-loop spills (<= 11 live YMMs), and full cache-line prefetches.
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);
            alignas(32) float reduced_buf[2][8][8]{};
            alignas(32) float acc_buf[2][8][8];
            alignas(32) float sb_d[8][8], sb_dmin[8][8];
            int cur_sb_end = -1;
            for (int partition = 0; partition < partition_count; ++partition)
            {
#pragma GCC unroll 2
                for (int r = 0; r < 2; ++r)
                    for (int s = 0; s < 8; ++s)
                        _mm256_store_ps(acc_buf[r][s],
                            (Tree == Reduction::Contiguous && accumulate)
                                ? _mm256_loadu_ps(output[r] + s * 8) : _mm256_setzero_ps());
                const int first = Tree == Reduction::OrderedPartitions ? begin + partition * blocks_per_partition : begin;
                const int last = Tree == Reduction::OrderedPartitions ? std::min(first + blocks_per_partition, end) : end;
                for (int kb = first; kb < last;)
                {
                    if (kb >= cur_sb_end)
                    {
                        cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                        const std::uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                        for (int s = 0; s < 8; ++s)
                        {
                            const I w = L::template superblockWords<5>(header, s * 8);
                            const F d_v = L::half(w);
                            const F dm_v = L::half(w >> 16);
                            std::memcpy(sb_d[s], &d_v, sizeof(F));
                            std::memcpy(sb_dmin[s], &dm_v, sizeof(F));
                        }
                    }
                    const int sub_end = std::min(last, cur_sb_end);
                    const std::uint8_t *unit = row_base + geometry.blockOffset(0, kb);
                    for (; kb < sub_end; ++kb, unit += block_stride)
                    {
                        const char *const pf = reinterpret_cast<const char *>(
                            unit + ((kb + 1 < end) ? block_stride : 0u));
                        const Q8_1Block &a0 = activation[0][kb];
                        const Q8_1Block &a1 = activation[1][kb];
                        const float scale_a0 = nativeQuantisedFP16ScaleToFP32(a0.d);
                        const float scale_a1 = nativeQuantisedFP16ScaleToFP32(a1.d);
                        const std::uint8_t *const planes = unit + data_stride;
                        for (int z = 0; z < 4; ++z)
                        {
                            const int s0 = z * 2;
                            const int col0 = z * 16;
                            _mm_prefetch(pf + z * 64 + 0, _MM_HINT_T0);
                            _mm_prefetch(pf + z * 64 + 256, _MM_HINT_T0);
                            _mm_prefetch(pf + z * 64 + 512, _MM_HINT_T0);
                            _mm_prefetch(pf + z * 64 + 768, _MM_HINT_T0);
                            if (z == 0)
                            {
                                _mm_prefetch(pf + data_stride, _MM_HINT_T0);
                                _mm_prefetch(pf + data_stride + 64, _MM_HINT_T0);
                            }
                            const std::uint8_t *const nb = unit + col0 * 4;
                            __m256i s0_r0 = _mm256_setzero_si256(), s0_r1 = _mm256_setzero_si256();
                            __m256i s1_r0 = _mm256_setzero_si256(), s1_r1 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nb + g * 256 + 0));
                                const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nb + g * 256 + 32));
                                {
                                    const __m256i a_lo0 = std::bit_cast<__m256i>(activationWord<I>(a0, g));
                                    const __m256i a_lo1 = std::bit_cast<__m256i>(activationWord<I>(a1, g));
                                    const __m256i lo0 = _mm256_and_si256(raw0, mask0f);
                                    const __m256i lo1 = _mm256_and_si256(raw1, mask0f);
                                    s0_r0 = _mm256_add_epi16(s0_r0, _mm256_maddubs_epi16(lo0, a_lo0));
                                    s0_r1 = _mm256_add_epi16(s0_r1, _mm256_maddubs_epi16(lo0, a_lo1));
                                    s1_r0 = _mm256_add_epi16(s1_r0, _mm256_maddubs_epi16(lo1, a_lo0));
                                    s1_r1 = _mm256_add_epi16(s1_r1, _mm256_maddubs_epi16(lo1, a_lo1));
                                }
                                {
                                    const __m256i a_hi0 = std::bit_cast<__m256i>(activationWord<I>(a0, g + 4));
                                    const __m256i a_hi1 = std::bit_cast<__m256i>(activationWord<I>(a1, g + 4));
                                    const __m256i hi0 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), mask0f);
                                    const __m256i hi1 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), mask0f);
                                    s0_r0 = _mm256_add_epi16(s0_r0, _mm256_maddubs_epi16(hi0, a_hi0));
                                    s0_r1 = _mm256_add_epi16(s0_r1, _mm256_maddubs_epi16(hi0, a_hi1));
                                    s1_r0 = _mm256_add_epi16(s1_r0, _mm256_maddubs_epi16(hi1, a_hi0));
                                    s1_r1 = _mm256_add_epi16(s1_r1, _mm256_maddubs_epi16(hi1, a_hi1));
                                }
                            }
                            const __m256i dots_pair[2][2] = {
                                {_mm256_madd_epi16(s0_r0, ones16), _mm256_madd_epi16(s0_r1, ones16)},
                                {_mm256_madd_epi16(s1_r0, ones16), _mm256_madd_epi16(s1_r1, ones16)}
                            };
#pragma GCC unroll 2
                            for (int idx = 0; idx < 2; ++idx)
                            {
                                const int s = s0 + idx;
                                const coded_metadata::Q4KBaseFactors<F> q4k{load<F>(sb_d[s]), load<F>(sb_dmin[s])};
                                const auto factors = coded_metadata::reconstruct<5, Ops>(q4kCodes<8>(planes, s * 8), q4k);
                                const __m256 sc = std::bit_cast<__m256>(factors.primary);
                                const __m256 mn = std::bit_cast<__m256>(factors.secondary);
                                _mm256_store_ps(acc_buf[0][s], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(acc_buf[0][s]), dots_pair[idx][0], sc, a0.sum_qs, mn, scale_a0));
                                _mm256_store_ps(acc_buf[1][s], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(acc_buf[1][s]), dots_pair[idx][1], sc, a1.sum_qs, mn, scale_a1));
                            }
                        }
                    }
                }
                if constexpr (Tree == Reduction::OrderedPartitions)
                {
                    for (int r = 0; r < 2; ++r)
                        for (int s = 0; s < 8; ++s)
                        {
                            const __m256 v = _mm256_load_ps(acc_buf[r][s]);
                            _mm256_store_ps(reduced_buf[r][s],
                                partition == 0 ? v : addOrderedAVX2(_mm256_load_ps(reduced_buf[r][s]), v));
                        }
                }
                else
                {
                    for (int r = 0; r < 2; ++r)
                        for (int s = 0; s < 8; ++s)
                            _mm256_storeu_ps(output[r] + s * 8, _mm256_load_ps(acc_buf[r][s]));
                }
            }
            if constexpr (Tree == Reduction::OrderedPartitions)
            {
                for (int r = 0; r < 2; ++r)
                    for (int s = 0; s < 8; ++s)
                        _mm256_storeu_ps(output[r] + s * 8, _mm256_load_ps(reduced_buf[r][s]));
            }
            return;
        }

        if constexpr (Codebook == 4 && Rows == 1)
        {
            // Two-half interleaved IQ4_XS M=1 AVX2 kernel (0-ULP bit-exact):
            // eliminates dot_buf spills and bursty prefetches, hoists 6-bit scale decode constants,
            // and interleaves cache-adaptive dual-level 64B T1+T0 prefetches per 64B weight pair.
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);
            const __m128i m0f_128 = _mm_set1_epi8(0x0F);
            const __m256i m3_32 = _mm256_set1_epi32(3);
            const __m256i v32_32 = _mm256_set1_epi32(32);
            const __m256i sh_vec = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
            const int bpr = packed.blocks_per_row;
            const int pf_dist = avx2_cache_plan::decodeStreamPrefetchBlocksAVX2(block_stride);
            const int pf_l1 = avx2_cache_plan::decodeStreamL1PrefetchBlocksAVX2(block_stride);
            const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();

            auto run_iq4xs = [&]<bool UseT1>() LLAMINAR_MULTISCALE_EXACT {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
                alignas(32) float reduced_buf[8][8]{};
                alignas(32) float acc_buf[8][8];
                alignas(32) float sb_d[8][8];
                int cur_sb_end = -1;
                for (int partition = 0; partition < partition_count; ++partition)
                {
                    for (int s = 0; s < 8; ++s)
                        _mm256_store_ps(acc_buf[s],
                            (Tree == Reduction::Contiguous && accumulate)
                                ? _mm256_loadu_ps(output[0] + s * 8) : _mm256_setzero_ps());
                    const int first = Tree == Reduction::OrderedPartitions ? begin + partition * blocks_per_partition : begin;
                    const int last = Tree == Reduction::OrderedPartitions ? std::min(first + blocks_per_partition, end) : end;
                    const std::uint8_t *const tail_next = next_chunk_data;
                    for (int kb = first; kb < last;)
                    {
                        if (kb >= cur_sb_end)
                        {
                            cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                            const std::uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                            for (int s = 0; s < 8; ++s)
                                _mm256_store_ps(sb_d[s], _mm256_cvtph_ps(
                                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(header + s * 16))));
                        }
                        const int sub_end = std::min(last, cur_sb_end);
                        const std::uint8_t *unit = row_base + geometry.blockOffset(0, kb);
                        for (; kb < sub_end; ++kb, unit += block_stride)
                        {
                            const char *const unit_c = reinterpret_cast<const char *>(unit);
                            const char *const raw_t1 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                                row_base, tail_next, geometry, kb, end, bpr, pf_dist);
                            const char *const pf_t1 = raw_t1 ? raw_t1 : unit_c;
                            [[maybe_unused]] const char *pf_t0 = unit_c;
                            if constexpr (UseT1)
                            {
                                const char *const raw_t0 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                                    row_base, tail_next, geometry, kb, end, bpr, pf_l1);
                                if (raw_t0)
                                    pf_t0 = raw_t0;
                            }
                            auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                                const char *nh = nullptr;
                                if (kb + dist < end)
                                {
                                    if (kb + dist == cur_sb_end)
                                        nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, cur_sb_end));
                                }
                                else if (tail_next != nullptr && kb + dist == end)
                                {
                                    nh = reinterpret_cast<const char *>(tail_next + geometry.headerOffset(0, 0));
                                }
                                if (nh != nullptr)
                                {
                                    if constexpr (IsT1)
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T1);
                                        _mm_prefetch(nh + 64, _MM_HINT_T1);
                                    }
                                    else
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T0);
                                        _mm_prefetch(nh + 64, _MM_HINT_T0);
                                    }
                                }
                            };
                            if constexpr (UseT1)
                            {
                                prefetch_sb_hdr.template operator()<true>(pf_dist);
                                prefetch_sb_hdr.template operator()<false>(pf_l1);
                            }
                            else
                            {
                                prefetch_sb_hdr.template operator()<false>(pf_dist);
                            }
                            auto pf_line = [&](std::size_t off) noexcept {
                                if constexpr (UseT1)
                                {
                                    _mm_prefetch(pf_t1 + off, _MM_HINT_T1);
                                    _mm_prefetch(pf_t0 + off, _MM_HINT_T0);
                                }
                                else
                                {
                                    _mm_prefetch(pf_t1 + off, _MM_HINT_T0);
                                }
                            };
                            const Q8_1Block &a = activation[0][kb];
                            const float scale_a = nativeQuantisedFP16ScaleToFP32(a.d);
                            std::int32_t act_words[8];
                            std::memcpy(act_words, a.qs, 32);
                            const std::uint8_t *const planes = unit + data_stride;
                            for (int half = 0; half < 2; ++half)
                            {
                                const int s0 = half * 4;
                                const std::size_t hoff = static_cast<std::size_t>(half) * 128u;
                                __m256i d0 = _mm256_setzero_si256(), d1 = _mm256_setzero_si256();
                                __m256i d2 = _mm256_setzero_si256(), d3 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g)
                                {
                                    const std::size_t goff = static_cast<std::size_t>(g) * 256u + hoff;
                                    const __m256i av_lo = _mm256_set1_epi32(act_words[g]);
                                    const __m256i aa_lo = _mm256_abs_epi8(av_lo);
                                    const __m256i av_hi = _mm256_set1_epi32(act_words[g + 4]);
                                    const __m256i aa_hi = _mm256_abs_epi8(av_hi);
                                    const std::uint8_t *const gp = unit + goff;
                                    auto step = [&](const std::uint8_t *ptr, __m256i &acc) noexcept {
                                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ptr));
                                        const __m256i wl = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(raw, mask0f));
                                        const __m256i wh = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
                                        acc = _mm256_add_epi32(acc, _mm256_add_epi32(
                                            _mm256_madd_epi16(_mm256_maddubs_epi16(aa_lo, _mm256_sign_epi8(wl, av_lo)), ones16),
                                            _mm256_madd_epi16(_mm256_maddubs_epi16(aa_hi, _mm256_sign_epi8(wh, av_hi)), ones16)));
                                    };
                                    pf_line(goff + 0u);  step(gp + 0, d0);  step(gp + 32, d1);
                                    pf_line(goff + 64u); step(gp + 64, d2); step(gp + 96, d3);
                                }
                                pf_line(data_stride + (half == 0 ? 0u : 47u));
                                const __m256i ds[4] = {d0, d1, d2, d3};
#pragma GCC unroll 4
                                for (int idx = 0; idx < 4; ++idx)
                                {
                                    const int s = s0 + idx;
                                    std::uint32_t low;
                                    std::uint16_t high;
                                    std::memcpy(&low, planes + s * 4, sizeof(low));
                                    std::memcpy(&high, planes + 32 + s * 2, sizeof(high));
                                    const __m128i lo_raw = _mm_cvtsi32_si128(static_cast<int>(low));
                                    const __m128i lo_nib = _mm_and_si128(
                                        _mm_unpacklo_epi8(lo_raw, _mm_srli_epi16(lo_raw, 4)), m0f_128);
                                    const __m256i code = _mm256_or_si256(_mm256_cvtepu8_epi32(lo_nib),
                                        _mm256_slli_epi32(_mm256_and_si256(
                                            _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(high)), sh_vec), m3_32), 4));
                                    const __m256 sc = _mm256_mul_ps(
                                        _mm256_load_ps(sb_d[s]),
                                        _mm256_cvtepi32_ps(_mm256_sub_epi32(code, v32_32)));
                                    _mm256_store_ps(acc_buf[s], accumulateSingleScaleBlockAVX2Static<Policy>(
                                        _mm256_load_ps(acc_buf[s]), ds[idx], sc, scale_a));
                                }
                            }
                        }
                    }
                    if constexpr (Tree == Reduction::OrderedPartitions)
                    {
                        for (int s = 0; s < 8; ++s)
                        {
                            const __m256 v = _mm256_load_ps(acc_buf[s]);
                            _mm256_store_ps(reduced_buf[s],
                                partition == 0 ? v : addOrderedAVX2(_mm256_load_ps(reduced_buf[s]), v));
                        }
                    }
                    else
                    {
                        for (int s = 0; s < 8; ++s)
                            _mm256_storeu_ps(output[0] + s * 8, _mm256_load_ps(acc_buf[s]));
                    }
                }
                if constexpr (Tree == Reduction::OrderedPartitions)
                {
                    for (int s = 0; s < 8; ++s)
                        _mm256_storeu_ps(output[0] + s * 8, _mm256_load_ps(reduced_buf[s]));
                }
            };
            if (use_t1)
                run_iq4xs.template operator()<true>();
            else
                run_iq4xs.template operator()<false>();
            return;
        }

        // Rows = 2..4 (Q4_K and IQ4_XS): single-linear-pass block-outer streaming.
        // Walks each 64-col chunk monotonically ONCE (instead of 8 strided 32B passes), computes
        // activation FP16->FP32 scales and int8_min checks once per 64-col block, hoists abs(w)
        // across all Rows for IQ4_XS when activations exclude -128, and stays <= 11 live YMMs.
        const __m256i mask0f = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        alignas(32) float reduced_buf[Rows][8][8]{};
        alignas(32) float acc_buf[Rows][8][8];
        alignas(32) float sb_d_buf[8][8], sb_dm_buf[8][8];
        int cur_sb_end = -1;
        for (int partition = 0; partition < partition_count; ++partition)
        {
#pragma GCC unroll 4
            for (std::size_t r = 0; r < Rows; ++r)
                for (int s = 0; s < 8; ++s)
                    _mm256_store_ps(acc_buf[r][s],
                        (Tree == Reduction::Contiguous && accumulate)
                            ? _mm256_loadu_ps(output[r] + s * 8) : _mm256_setzero_ps());
            const int first = Tree == Reduction::OrderedPartitions ? begin + partition * blocks_per_partition : begin;
            const int last = Tree == Reduction::OrderedPartitions ? std::min(first + blocks_per_partition, end) : end;
            for (int kb = first; kb < last;)
            {
                if (kb >= cur_sb_end)
                {
                    cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                    const std::uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                    for (int s = 0; s < 8; ++s)
                    {
                        const int col = s * 8;
                        if constexpr (Codebook == 5)
                        {
                            const I w = L::template superblockWords<5>(header, col);
                            const F d_v = L::half(w);
                            const F dm_v = L::half(w >> 16);
                            std::memcpy(sb_d_buf[s], &d_v, sizeof(F));
                            std::memcpy(sb_dm_buf[s], &dm_v, sizeof(F));
                        }
                        else
                        {
                            const F d_v = iq4xsBases<8>(header, col);
                            std::memcpy(sb_d_buf[s], &d_v, sizeof(F));
                        }
                    }
                }
                const int sub_end = std::min(last, cur_sb_end);
                const std::uint8_t *unit = row_base + geometry.blockOffset(0, kb);
                for (; kb < sub_end; ++kb, unit += block_stride)
                {
                    const char *const pf = reinterpret_cast<const char *>(
                        unit + ((kb + 1 < end) ? block_stride : 0u));
                    float act_scales[Rows];
                    [[maybe_unused]] bool any_min = false;
#pragma GCC unroll 4
                    for (std::size_t r = 0; r < Rows; ++r)
                    {
                        act_scales[r] = nativeQuantisedFP16ScaleToFP32(activation[r][kb].d);
                        if constexpr (Codebook == 4)
                        {
                            const __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(activation[r][kb].qs));
                            any_min = any_min || (_mm256_movemask_epi8(_mm256_cmpeq_epi8(qv, _mm256_set1_epi8(-128))) != 0);
                        }
                    }
                    const std::uint8_t *const planes = unit + data_stride;
                    for (int s = 0; s < 8; ++s)
                    {
                        const int col = s * 8;
                        if (s < 4)
                        {
                            _mm_prefetch(pf + s * 256 + 0, _MM_HINT_T0);
                            _mm_prefetch(pf + s * 256 + 128, _MM_HINT_T0);
                        }
                        else if (s == 4)
                        {
                            _mm_prefetch(pf + data_stride, _MM_HINT_T0);
                        }
                        __m256i dots[Rows];
                        if constexpr (Codebook == 5)
                        {
                            __m256i s16[Rows];
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col * 4));
                                const __m256i lo = _mm256_and_si256(raw, mask0f);
                                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < Rows; ++r)
                                {
                                    const __m256i a_lo = std::bit_cast<__m256i>(activationWord<I>(activation[r][kb], g));
                                    const __m256i a_hi = std::bit_cast<__m256i>(activationWord<I>(activation[r][kb], g + 4));
                                    s16[r] = _mm256_add_epi16(s16[r], _mm256_add_epi16(
                                        _mm256_maddubs_epi16(lo, a_lo), _mm256_maddubs_epi16(hi, a_hi)));
                                }
                            }
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                dots[r] = _mm256_madd_epi16(s16[r], ones16);
                            const coded_metadata::Q4KBaseFactors<F> q4k{load<F>(sb_d_buf[s]), load<F>(sb_dm_buf[s])};
                            const auto factors = coded_metadata::reconstruct<5, Ops>(q4kCodes<8>(planes, col), q4k);
                            const __m256 sc = std::bit_cast<__m256>(factors.primary);
                            const __m256 mn = std::bit_cast<__m256>(factors.secondary);
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                _mm256_store_ps(acc_buf[r][s], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(acc_buf[r][s]), dots[r], sc, activation[r][kb].sum_qs, mn, act_scales[r]));
                        }
                        else
                        {
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                dots[r] = _mm256_setzero_si256();
                            if (__builtin_expect(!any_min, 1))
                            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g)
                                {
                                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col * 4));
                                    const __m256i wl = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(raw, mask0f));
                                    const __m256i wl_abs = _mm256_abs_epi8(wl);
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        const __m256i a_lo = std::bit_cast<__m256i>(activationWord<I>(activation[r][kb], g));
                                        const __m256i p = _mm256_maddubs_epi16(wl_abs, _mm256_sign_epi8(a_lo, wl));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(p, ones16));
                                    }
                                    const __m256i wh = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
                                    const __m256i wh_abs = _mm256_abs_epi8(wh);
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        const __m256i a_hi = std::bit_cast<__m256i>(activationWord<I>(activation[r][kb], g + 4));
                                        const __m256i p = _mm256_maddubs_epi16(wh_abs, _mm256_sign_epi8(a_hi, wh));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(p, ones16));
                                    }
                                }
                            }
                            else
                            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g)
                                {
                                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col * 4));
                                    const __m256i wl = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(raw, mask0f));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        const __m256i a_lo = std::bit_cast<__m256i>(activationWord<I>(activation[r][kb], g));
                                        const __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(a_lo), _mm256_sign_epi8(wl, a_lo));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(p, ones16));
                                    }
                                    const __m256i wh = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        const __m256i a_hi = std::bit_cast<__m256i>(activationWord<I>(activation[r][kb], g + 4));
                                        const __m256i p = _mm256_maddubs_epi16(_mm256_abs_epi8(a_hi), _mm256_sign_epi8(wh, a_hi));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(p, ones16));
                                    }
                                }
                            }
                            const __m256 sc = std::bit_cast<__m256>(
                                coded_metadata::sourceScaleFactors<kNativeQuantisedIQ4XSSourceScaleCodebook, Ops>(
                                    iq4xsCodes<8>(planes, col), load<F>(sb_d_buf[s])).primary);
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                _mm256_store_ps(acc_buf[r][s], accumulateSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(acc_buf[r][s]), dots[r], sc, act_scales[r]));
                        }
                    }
                }
            }
            if constexpr (Tree == Reduction::OrderedPartitions)
            {
#pragma GCC unroll 4
                for (std::size_t r = 0; r < Rows; ++r)
                    for (int s = 0; s < 8; ++s)
                    {
                        const __m256 v = _mm256_load_ps(acc_buf[r][s]);
                        _mm256_store_ps(reduced_buf[r][s],
                            partition == 0 ? v : addOrderedAVX2(_mm256_load_ps(reduced_buf[r][s]), v));
                    }
            }
            else
            {
#pragma GCC unroll 4
                for (std::size_t r = 0; r < Rows; ++r)
                    for (int s = 0; s < 8; ++s)
                        _mm256_storeu_ps(output[r] + s * 8, _mm256_load_ps(acc_buf[r][s]));
            }
        }
        if constexpr (Tree == Reduction::OrderedPartitions)
        {
#pragma GCC unroll 4
            for (std::size_t r = 0; r < Rows; ++r)
                for (int s = 0; s < 8; ++s)
                    _mm256_storeu_ps(output[r] + s * 8, _mm256_load_ps(reduced_buf[r][s]));
        }
    }

    /** @brief AVX2 Q4_K (5) or IQ4_XS (4) superblock-coded nibble tile (Rows = 1..4). */
    template <int Codebook, std::size_t Rows, Reduction Tree = Reduction::Contiguous, typename Packed>
    inline void nibbleSingleScaleRowsAVX2(
        const Packed &packed,
        const std::array<const Q8_1Block *, Rows> &activation,
        const std::array<float *, Rows> &output,
        int chunk,
        int begin,
        int end,
        bool accumulate,
        __m256i decode_lut,
        int partitions = 1,
        int blocks_per_partition = 0,
        const std::uint8_t *next_chunk_data = nullptr)
    {
        static_assert(Codebook == 4 || Codebook == 5);
        static_assert(Rows >= 1 && Rows <= 4);
        if (packed.encoding != SingleScaleLayout<Codebook>::encoding || packed.is_asymmetric != (Codebook == 5))
            throw std::invalid_argument("AVX2 coded nibble tile requires its admitted encoding and asymmetry");
        requireSingleScaleTile<Tree>(packed, chunk, begin, end, partitions, blocks_per_partition);
        // Preserve packed.numerical_policy identically to accumulateNibbleSegmentAVX2 /
        // gemvAVX2OrderedPartitions (0-ULP bit-exact for both BackendNative and GPUAlignedExpert).
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            return nibblePolicyAVX2<Codebook, Rows, Tree, CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition, decode_lut, next_chunk_data);
        return nibblePolicyAVX2<Codebook, Rows, Tree, CPUProjectionNumericalPolicy::BackendNative>(
            packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition, decode_lut, next_chunk_data);
    }

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    /**
     * @brief AVX-512 Q4_K (5) or IQ4_XS (4) superblock-coded nibble tile.
     * @tparam Tree Contiguous K or the admitted ordered partition tree.
     * @param packed Admitted Q4KSuperblockCoded or NibbleLUTSourceScale matrix.
     * @param activation One persistent Q8_1 row per tile row.
     * @param output Sixty-four writable FP32 columns per row.
     * @param chunk Output-column chunk.
     * @param begin,end Logical K-block interval.
     * @param accumulate Start from the existing output instead of positive zero (Contiguous only).
     * @param partitions,blocks_per_partition Exact ordered tree; one and zero for Contiguous.
     * @param decode_lut The caller's broadcast nibble table, biased by @p lut_bias.
     * @param lut_bias Unsigned zero point of @p decode_lut, removed via the activation sum.
     * @throws std::invalid_argument For a mismatched encoding or asymmetry bit, geometry or tree.
     *
     * Contiguous tiles follow the prepared policy; the ordered tree always
     * applies the GPU-aligned expert program, as the generic ordered kernels do.
     */
    template <int Codebook, std::size_t Rows, Reduction Tree = Reduction::Contiguous, typename Packed>
    inline void nibbleSingleScaleRows(const Packed &packed, const std::array<const Q8_1Block *, Rows> &activation,
                                      const std::array<float *, Rows> &output, int chunk, int begin, int end,
                                      bool accumulate, __m512i decode_lut, int lut_bias, int partitions = 1,
                                      int blocks_per_partition = 0, const std::uint8_t *next_chunk_data = nullptr)
    {
        static_assert(Codebook == 4 || Codebook == 5);
        static_assert(Rows >= 1 && Rows <= 12);
        // Q4_K carries a minimum, IQ4_XS does not: a prepared owner whose
        // asymmetry bit disagrees with its encoding is malformed and is
        // rejected before any weight read or output store.
        if (packed.encoding != SingleScaleLayout<Codebook>::encoding || packed.is_asymmetric != (Codebook == 5))
            throw std::invalid_argument("x86 coded nibble tile requires its admitted encoding and asymmetry");
        requireSingleScaleTile<Tree>(packed, chunk, begin, end, partitions, blocks_per_partition);
        // The ordered nibble tree is by definition the GPU-aligned expert
        // program, exactly like gemv_native_avx512_ordered_partitions().
        if (Tree == Reduction::OrderedPartitions ||
            packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            return nibblePolicy<Codebook, Rows, Tree, CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition,
                decode_lut, lut_bias, 0, next_chunk_data);
        return nibblePolicy<Codebook, Rows, Tree, CPUProjectionNumericalPolicy::BackendNative>(
            packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition,
            decode_lut, lut_bias, 0, next_chunk_data);
    }

    /**
     * @brief Single 16-column AVX-512 subchunk (`z_sub` in [0,3]) for fine-grained low-M decode parallelism.
     * Writes 16 FP32 values directly to `output[row][0..15]` with 0-ULP identical arithmetic to nibbleSingleScaleRows.
     */
    template <int Codebook, std::size_t Rows, Reduction Tree = Reduction::Contiguous, typename Packed>
    inline void nibbleSingleScaleSubchunk16(const Packed &packed, const std::array<const Q8_1Block *, Rows> &activation,
                                            const std::array<float *, Rows> &output, int chunk, int z_sub, int begin,
                                            int end, bool accumulate, __m512i decode_lut, int lut_bias,
                                            int partitions = 1, int blocks_per_partition = 0)
    {
        static_assert(Codebook == 4 || Codebook == 5);
        static_assert(Rows >= 1 && Rows <= 4);
        if (packed.encoding != SingleScaleLayout<Codebook>::encoding || packed.is_asymmetric != (Codebook == 5) ||
            z_sub < 0 || z_sub >= 4)
            throw std::invalid_argument("x86 coded nibble subchunk16 requires admitted encoding, asymmetry, and z_sub");
        requireSingleScaleTile<Tree>(packed, chunk, begin, end, partitions, blocks_per_partition);
        if (Tree == Reduction::OrderedPartitions ||
            packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            return nibblePolicy<Codebook, Rows, Tree, CPUProjectionNumericalPolicy::GPUAlignedExpert, Packed, true>(
                packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition,
                decode_lut, lut_bias, z_sub);
        return nibblePolicy<Codebook, Rows, Tree, CPUProjectionNumericalPolicy::BackendNative, Packed, true>(
            packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition,
            decode_lut, lut_bias, z_sub);
    }
    /**
     * @brief Materialize an unfolded partition range `[p_start, p_end)` for M=1 AVX-512 Q4_K (5)
     *        or Q5_K (7) in one superblock-hoisted pass with continuous cross-partition prefetch.
     *
     * Eliminates repeated per-partition validation, duplicate superblock header reloads when a
     * superblock spans multiple partitions (e.g. `bpt = 4` -> 2 partitions per 8-block superblock),
     * and prefetch breaks at partition boundaries, with 0-ULP bit-identical per-partition outputs.
     */
    template <int Codebook, CPUProjectionNumericalPolicy Policy, bool FoldIntoDst = false, typename Packed>
    LLAMINAR_MULTISCALE_EXACT inline void singleScalePartitionRangeUnfoldedPolicyAVX512(
        const Packed &packed,
        const Q8_1Block *activation,
        float *dst,
        int chunk,
        int blocks,
        int p_start,
        int p_end,
        int bpt,
        const std::uint8_t *next_chunk_data = nullptr,
        const std::uint8_t *next_chunk_header = nullptr)
    {
        static_assert(Codebook == 5 || Codebook == 7);
        using Layout = SingleScaleLayout<Codebook>;
        using Ops = SIMD<16>;
        using I = typename Ops::I;
        using F = typename Ops::F;
        using L = coded_metadata::Lanes<Ops>;
        constexpr auto encoding = Layout::encoding;
        constexpr std::size_t data_stride = preparedDataStride(encoding, Codebook);
        constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, Layout::affine, Codebook);
        const auto geometry = preparedBlockGeometry(encoding, Layout::affine, Codebook,
                                                    static_cast<std::size_t>(packed.blocks_per_row),
                                                    static_cast<std::size_t>(packed.superblock_phase));
        const int bpr = packed.blocks_per_row;
        const int kb_total_begin = std::min(p_start * bpt, blocks);
        const int kb_total_end = std::min(p_end * bpt, blocks);
        requireSuperblockWalk(kb_total_begin, kb_total_end, geometry.blocks_per_row, geometry.phase);
        const std::uint8_t *const row_base = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        auto emit_pf = [&](const char *p1, const char *p0, std::size_t off) noexcept {
            if (use_t1)
            {
                if (p1 != nullptr) _mm_prefetch(p1 + off, _MM_HINT_T1);
                if (p0 != nullptr) _mm_prefetch(p0 + off, _MM_HINT_T0);
            }
            else if (p1 != nullptr)
            {
                _mm_prefetch(p1 + off, _MM_HINT_T0);
            }
        };

        F sb_d[4]{}, sb_dmin[4]{};
        int cur_sb_end = -1;
        const __m512i z15 = _mm512_set1_epi8(15);
        [[maybe_unused]] const __m512i z16 = _mm512_set1_epi8(16);

        for (int p = p_start; p < p_end; ++p)
        {
            const int kb_start = p * bpt;
            const int kb_end = std::min(kb_start + bpt, blocks);
            if (kb_start >= kb_end)
            {
                if constexpr (FoldIntoDst)
                {
                    if (p == p_start)
                        std::fill_n(dst, 64, 0.0f);
                }
                else
                {
                    std::fill_n(dst + static_cast<std::size_t>(p - p_start) * 64u, 64, 0.0f);
                }
                continue;
            }
            F acc[4]{};
            for (int kb = kb_start; kb < kb_end;)
            {
                if (kb >= cur_sb_end)
                {
                    cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                    const std::uint8_t *const header = row_base + geometry.headerOffset(0, kb);
#pragma GCC unroll 4
                    for (int si = 0; si < 4; ++si)
                    {
                        const I word = L::template superblockWords<Codebook>(header, si * 16);
                        sb_d[si] = L::half(word);
                        sb_dmin[si] = L::half(word >> 16);
                    }
                }
                const int sub_end = std::min(kb_end, cur_sb_end);
                const std::uint8_t *unit = row_base + geometry.blockOffset(0, kb);
                for (; kb < sub_end; ++kb, unit += block_stride)
                {
                    const char *const pf_t1 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                        row_base, next_chunk_data, geometry, kb, kb_total_end, bpr, pf_dist);
                    const char *const pf_t0 = use_t1
                        ? avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                              row_base, next_chunk_data, geometry, kb, kb_total_end, bpr, pf_l1)
                        : nullptr;
                    auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                        const char *nh = nullptr;
                        if (kb + dist < kb_total_end)
                        {
                            if (kb + dist == cur_sb_end)
                                nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, cur_sb_end));
                        }
                        else if (kb + dist == kb_total_end)
                        {
                            if (next_chunk_header != nullptr)
                                nh = reinterpret_cast<const char *>(next_chunk_header);
                            else if (next_chunk_data != nullptr)
                                nh = reinterpret_cast<const char *>(next_chunk_data + geometry.headerOffset(0, 0));
                        }
                        if (nh != nullptr)
                        {
                            if constexpr (IsT1)
                            {
                                _mm_prefetch(nh, _MM_HINT_T1);
                                _mm_prefetch(nh + 64, _MM_HINT_T1);
                                _mm_prefetch(nh + 128, _MM_HINT_T1);
                                _mm_prefetch(nh + 192, _MM_HINT_T1);
                            }
                            else
                            {
                                _mm_prefetch(nh, _MM_HINT_T0);
                                _mm_prefetch(nh + 64, _MM_HINT_T0);
                                _mm_prefetch(nh + 128, _MM_HINT_T0);
                                _mm_prefetch(nh + 192, _MM_HINT_T0);
                            }
                        }
                    };
                    if (use_t1)
                    {
                        prefetch_sb_hdr.template operator()<true>(pf_dist);
                        prefetch_sb_hdr.template operator()<false>(pf_l1);
                    }
                    else
                    {
                        prefetch_sb_hdr.template operator()<false>(pf_dist);
                    }
                    const Q8_1Block &a = activation[kb];
                    I dots[4]{};
                    if constexpr (Codebook == 5)
                    {
                        const auto dot_pair = [&]<int G>() {
                            const std::size_t goff = static_cast<std::size_t>(G) * 256u;
                            emit_pf(pf_t1, pf_t0, goff + 0u);
                            emit_pf(pf_t1, pf_t0, goff + 64u);
                            emit_pf(pf_t1, pf_t0, goff + 128u);
                            emit_pf(pf_t1, pf_t0, goff + 192u);
                            const I a_lo = activationWord<I>(a, G);
                            const I a_hi = activationWord<I>(a, G + 4);
                            const std::uint8_t *const nib_base = unit + G * 256;
#pragma GCC unroll 4
                            for (int si = 0; si < 4; ++si)
                            {
                                const __m512i raw = _mm512_loadu_si512(nib_base + si * 64);
                                const __m512i w_lo = _mm512_and_si512(raw, z15);
                                const __m512i w_hi = _mm512_and_si512(_mm512_srli_epi32(raw, 4), z15);
                                dots[si] = SIMD<16>::dot(dots[si], std::bit_cast<I>(w_lo), a_lo);
                                dots[si] = SIMD<16>::dot(dots[si], std::bit_cast<I>(w_hi), a_hi);
                            }
                        };
                        dot_pair.template operator()<0>();
                        dot_pair.template operator()<1>();
                        dot_pair.template operator()<2>();
                        dot_pair.template operator()<3>();
                        emit_pf(pf_t1, pf_t0, data_stride + 0u);
                        emit_pf(pf_t1, pf_t0, data_stride + 64u);
                        emit_pf(pf_t1, pf_t0, block_stride - 1u);
                        const std::uint8_t *const planes = unit + data_stride;
                        const float scale_a = nativeQuantisedFP16ScaleToFP32(a.d);
#pragma GCC unroll 4
                        for (int si = 0; si < 4; ++si)
                        {
                            const coded_metadata::Q4KBaseFactors<F> q4k{sb_d[si], sb_dmin[si]};
                            const auto factors = coded_metadata::reconstruct<5, Ops>(
                                q4kCodes<16>(planes, si * 16), q4k);
                            acc[si] = std::bit_cast<F>(accumulateCorrectedSingleScaleBlockAVX512(
                                std::bit_cast<__m512>(acc[si]), std::bit_cast<__m512i>(dots[si]),
                                std::bit_cast<__m512>(factors.primary), a.sum_qs,
                                std::bit_cast<__m512>(factors.secondary), scale_a, Policy));
                        }
                    }
                    else
                    {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int g = 0; g < 4; ++g)
                        {
                            const std::size_t goff = static_cast<std::size_t>(g) * 256u;
                            emit_pf(pf_t1, pf_t0, goff + 0u);
                            emit_pf(pf_t1, pf_t0, goff + 64u);
                            emit_pf(pf_t1, pf_t0, goff + 128u);
                            emit_pf(pf_t1, pf_t0, goff + 192u);
                            emit_pf(pf_t1, pf_t0, 1024u + static_cast<std::size_t>(g) * 64u);
                            const I a_lo = activationWord<I>(a, g);
                            const I a_hi = activationWord<I>(a, g + 4);
                            const std::uint8_t *const nib_base = unit + g * 256;
                            const std::uint8_t *const f_lo = unit + 1024 + 32 * g;
                            const std::uint8_t *const f_hi = unit + 1024 + 32 * (g + 4);
#pragma GCC unroll 4
                            for (int si = 0; si < 4; ++si)
                            {
                                const __m512i raw = _mm512_loadu_si512(nib_base + si * 64);
                                std::uint64_t m_lo, m_hi;
                                std::memcpy(&m_lo, f_lo + si * 8, sizeof(m_lo));
                                std::memcpy(&m_hi, f_hi + si * 8, sizeof(m_hi));
                                const __m512i lo4 = _mm512_and_si512(raw, z15);
                                const __m512i w_lo = _mm512_mask_add_epi8(
                                    lo4, static_cast<__mmask64>(m_lo), lo4, z16);
                                const __m512i hi4 = _mm512_and_si512(_mm512_srli_epi32(raw, 4), z15);
                                const __m512i w_hi = _mm512_mask_add_epi8(
                                    hi4, static_cast<__mmask64>(m_hi), hi4, z16);
                                dots[si] = SIMD<16>::dot(dots[si], std::bit_cast<I>(w_lo), a_lo);
                                dots[si] = SIMD<16>::dot(dots[si], std::bit_cast<I>(w_hi), a_hi);
                            }
                        }
                        emit_pf(pf_t1, pf_t0, data_stride + 0u);
                        emit_pf(pf_t1, pf_t0, data_stride + 64u);
                        const float scale_a = nativeQuantisedFP16ScaleToFP32(a.d);
#pragma GCC unroll 4
                        for (int si = 0; si < 4; ++si)
                        {
                            const int col = si * 16;
                            const I code = zeroExtendBytes<16>(unit + data_stride + col) |
                                           (L::nibbles(unit + data_stride + 64, col) << 8);
                            const F scale0 = L::staged(sb_d[si] * L::toFloat(code & 63));
                            const F scale1 = L::staged(-sb_dmin[si] * L::toFloat((code >> 6) & 63));
                            acc[si] = std::bit_cast<F>(accumulateCorrectedSingleScaleBlockAVX512(
                                std::bit_cast<__m512>(acc[si]), std::bit_cast<__m512i>(dots[si]),
                                std::bit_cast<__m512>(scale0), a.sum_qs,
                                std::bit_cast<__m512>(scale1), scale_a, Policy));
                        }
                    }
                }
            }
            if constexpr (FoldIntoDst)
            {
                // Fold directly into L1d-hot `dst` once per partition (0 ZMM spills).
                // Keep `is_first_p` opaque to GCC loop-peeling so GCC emits ONE compact
                // inner K-loop (~460 insts) instead of cloning it 2x-4x into L1i bloat.
                int is_first_p = (p == p_start) ? 1 : 0;
                asm("" : "+r"(is_first_p));
                if (is_first_p)
                {
#pragma GCC unroll 4
                    for (int si = 0; si < 4; ++si)
                        _mm512_storeu_ps(dst + si * 16, std::bit_cast<__m512>(acc[si]));
                }
                else
                {
#pragma GCC unroll 4
                    for (int si = 0; si < 4; ++si)
                    {
                        const __m512 prev = _mm512_loadu_ps(dst + si * 16);
                        const __m512 cur = std::bit_cast<__m512>(acc[si]);
                        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            _mm512_storeu_ps(dst + si * 16, addOrderedAVX512(prev, cur));
                        else
                            _mm512_storeu_ps(dst + si * 16, _mm512_add_ps(prev, cur));
                    }
                }
            }
            else
            {
                float *const out_p = dst + static_cast<std::size_t>(p - p_start) * 64u;
#pragma GCC unroll 4
                for (int si = 0; si < 4; ++si)
                    std::memcpy(out_p + si * 16, &acc[si], sizeof(F));
            }
        }
    }

    template <int Codebook, bool FoldIntoDst = false, typename Packed>
    inline void singleScalePartitionRangeUnfoldedAVX512(
        const Packed &packed,
        const Q8_1Block *activation,
        float *dst,
        int chunk,
        int blocks,
        int p_start,
        int p_end,
        int bpt,
        const std::uint8_t *next_chunk_data = nullptr,
        const std::uint8_t *next_chunk_header = nullptr)
    {
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            singleScalePartitionRangeUnfoldedPolicyAVX512<Codebook, CPUProjectionNumericalPolicy::GPUAlignedExpert, FoldIntoDst>(
                packed, activation, dst, chunk, blocks, p_start, p_end, bpt, next_chunk_data, next_chunk_header);
        else
            singleScalePartitionRangeUnfoldedPolicyAVX512<Codebook, CPUProjectionNumericalPolicy::BackendNative, FoldIntoDst>(
                packed, activation, dst, chunk, blocks, p_start, p_end, bpt, next_chunk_data, next_chunk_header);
    }
#endif

    /**
     * @brief x86 Q5_K (7) or IQ3_S (11) tile; fixes the policy before the traversal.
     * @tparam Tree Contiguous K or the admitted ordered partition tree.
     * @param partitions,blocks_per_partition Exact ordered tree; one and zero for Contiguous.
     * @throws std::invalid_argument For a chunk, a reversed or out-of-row K interval, or a tree outside the matrix.
     */
    template <int Codebook, int Lanes, std::size_t Rows, Reduction Tree, typename Packed>
    inline void singleScaleRowsWithPrefetch(const Packed &packed, const std::array<const Q8_1Block *, Rows> &activation,
                                            const std::array<float *, Rows> &output, int chunk, int begin, int end,
                                            bool accumulate, int partitions, int blocks_per_partition,
                                            const std::uint8_t *next_chunk_data = nullptr,
                                            const avx2_cache_plan::Activation4BitLutAVX2 *act_lut = nullptr)
    {
        static_assert(Rows >= 1 && Rows <= 4);
        requireSingleScaleTile<Tree>(packed, chunk, begin, end, partitions, blocks_per_partition);
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            return singleScalePolicy<Codebook, Lanes, Rows, Tree, CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition, 0, next_chunk_data, act_lut);
        return singleScalePolicy<Codebook, Lanes, Rows, Tree, CPUProjectionNumericalPolicy::BackendNative>(
            packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition, 0, next_chunk_data, act_lut);
    }

    template <int Codebook, int Lanes, std::size_t Rows, Reduction Tree, typename Packed>
    inline void singleScaleRows(const Packed &packed, const std::array<const Q8_1Block *, Rows> &activation,
                                const std::array<float *, Rows> &output, int chunk, int begin, int end, bool accumulate,
                                int partitions, int blocks_per_partition)
    {
        singleScaleRowsWithPrefetch<Codebook, Lanes, Rows, Tree>(
            packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition, nullptr, nullptr);
    }
}

#endif // __AVX2__

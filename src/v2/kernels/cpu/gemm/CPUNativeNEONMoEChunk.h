/**
 * @file CPUNativeNEONMoEChunk.h
 * @brief Native AArch64 64-column tiles for the single-OpenMP CPU MoE megakernels.
 *
 * The standalone one-row MoE, the fused grouped MoE FFN and the retained CPU
 * megakernels schedule their own (projection, 64-column chunk) tasks inside an
 * already active worker team. On AArch64 every such task executes the
 * production native tile (CPUNativeNEONProjectionTile) of the prepared matrix:
 * the same integer decode, FP32 block program and canonical K tree as native
 * serial decode, so a megakernel publishes exactly the bytes of the serial
 * projection it replaces.
 *
 * Expert (GPU-aligned) matrices own the ordered partition tree of
 * MoEProjectionNumericalContract. A split-K owner runs a contiguous range of
 * that tree; ranges folded in partition order with foldOrdered64() reproduce
 * the complete tile bit for bit. Backend-native matrices own one increasing-K
 * accumulator and therefore one partition.
 *
 * Admission (readView(), requireExecutable(), instruction family) happens once
 * on the owner before workers start; the per-task entries cannot fail.
 */
#pragma once

#if defined(__aarch64__) && defined(__ARM_NEON)

#include "CPUNativeNEONContributionContract.h"
#include "CPUNativeNEONPreparedProjection.h"
#include "CPUNativeQuantisedPackedWeights.h"

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <span>
#include <type_traits>

namespace llaminar2::cpu::native_quantised
{
    /** @brief Native AArch64 chunk entries used by the CPU MoE megakernels. */
    struct CPUNativeNEONMoEChunk final
    {
        using Dot = multi_scale::NEONByteDot;
        using View = CPUNativeQuantisedWeightView;

        static_assert(std::is_trivially_copyable_v<View>,
                      "An admitted native view must be storable in assignable megakernel plan entries");

        /**
         * @brief Admitted view stored in trivially assignable plan entries.
         * @details The view's members are const, so plan entries that are
         * copy-assigned (cached retained-megakernel entries) carry its bytes.
         * The prepared owner retains the storage the view borrows.
         */
        struct AdmittedView
        {
            alignas(View) std::array<std::byte, sizeof(View)> bytes{};

            /** @return The stored admitted view. */
            [[nodiscard, gnu::always_inline]] inline View get() const noexcept { return std::bit_cast<View>(bytes); }
        };

        /**
         * @brief Admit one prepared matrix for native megakernel tiles.
         * @param weights Resident prepared owner.
         * @return Stored view of the sealed current publication.
         * @throws std::logic_error / std::invalid_argument For an unsealed or stale
         *         publication, or a source/encoding without a native tile.
         */
        [[nodiscard]] static AdmittedView admit(const CPUNativeQuantisedPackedWeights &weights)
        {
            const View view = weights.readView();
            CPUNativeNEONProjectionTile<1>::requireExecutable(view);
            return AdmittedView{std::bit_cast<std::array<std::byte, sizeof(View)>>(view)};
        }

        /** @return Canonical partition count of the native tile: the ordered expert tree or one. */
        [[nodiscard]] static int partitions(const View &view) noexcept
        {
            return CPUNativeNEONProjectionTile<1>::partitionsFor(view);
        }

        /**
         * @brief Complete-K native tile for up to four rows sharing one decoded chunk.
         * @tparam Rows Physical rows in [1,4].
         * @param dot Admitted native integer family.
         * @param view Admitted matrix view.
         * @param input Complete Q8_1 K row per tile row.
         * @param output Exclusive output per row, with room for the chunk's live columns.
         * @param chunk Physical 64-column chunk.
         */
        template <std::size_t Rows>
        static void rows(Dot dot, const View &view, const std::array<const Q8_1Block *, Rows> &input,
                         const std::array<float *, Rows> &output, int chunk) noexcept
        {
            run(CPUNativeNEONProjectionTile<Rows>::admitted(view, activation<Rows>(view, input),
                                                            outputs<Rows>(view, output, chunk), chunk), dot);
        }

        /**
         * @brief Native tile over the canonical partitions [first, first + count) of one row.
         * @param dot Admitted native integer family.
         * @param view Admitted matrix view.
         * @param input Complete Q8_1 K row.
         * @param output Exclusive live columns of the chunk.
         * @param chunk Physical 64-column chunk.
         * @param first First canonical partition.
         * @param count Consecutive partitions; first + count <= partitions(view).
         */
        static void range(Dot dot, const View &view, const Q8_1Block *input, float *output, int chunk,
                          int first, int count) noexcept
        {
            // Shared compact multi-scale matrices run the tile's own compact
            // ordered program (multi_scale::rows) over the range's K interval.
            // Backend-native matrices own one partition: their only range is the complete tile.
            if (view.numerical_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert)
                return rows<1>(dot, view, {input}, {output}, chunk);
            if (view.usesCompactMultiScale() && view.codebook_id != 7 && view.codebook_id != 11)
                return compactRange(dot, view, input, output, chunk, first, count);
            const auto tile = rangeTile(view, input, output, chunk, first, count);
            const int first_block = tile.rangeFirstBlock(first);
#if LLAMINAR_COMPILED_WITH_NEON_I8MM
            if (dot == Dot::I8MM)
                return tile.template executeRangeAdmitted<Dot::I8MM>(first_block);
#endif
#if defined(__ARM_FEATURE_DOTPROD)
            if (dot == Dot::DotProd)
                return tile.template executeRangeAdmitted<Dot::DotProd>(first_block);
#endif
            tile.template executeRangeAdmitted<Dot::ASIMD>(first_block);
        }

        /**
         * @brief Rows of one strip, executed as native four-row tiles plus one exact tail tile.
         * @param dot Admitted native integer family.
         * @param view Admitted matrix view.
         * @param input One complete Q8_1 K row per strip row.
         * @param output One exclusive 64-float row per strip row.
         * @param rows Positive strip rows.
         * @param chunk Physical 64-column chunk.
         */
        static void strip(Dot dot, const View &view, const Q8_1Block *const *input, float (*output)[64],
                          int rows, int chunk) noexcept
        {
            int row = 0;
            for (; row + 4 <= rows; row += 4)
                CPUNativeNEONMoEChunk::rows<4>(dot, view,
                    {input[row], input[row + 1], input[row + 2], input[row + 3]},
                    {output[row], output[row + 1], output[row + 2], output[row + 3]}, chunk);
            switch (rows - row)
            {
            case 3:
                CPUNativeNEONMoEChunk::rows<3>(dot, view, {input[row], input[row + 1], input[row + 2]},
                    {output[row], output[row + 1], output[row + 2]}, chunk);
                break;
            case 2:
                CPUNativeNEONMoEChunk::rows<2>(dot, view, {input[row], input[row + 1]},
                    {output[row], output[row + 1]}, chunk);
                break;
            case 1:
                CPUNativeNEONMoEChunk::rows<1>(dot, view, {input[row]}, {output[row]}, chunk);
                break;
            default:
                break;
            }
        }

        /**
         * @brief Fold a later partition range into the earlier ranges' total.
         * @param destination Earlier ranges' 64-float total, updated in place.
         * @param later Later range's 64-float total.
         * @details addOrderedNEON() is the fold of the tile's ordered tree, so
         * in-order folds of split ranges reproduce the complete tile.
         */
        static void foldOrdered64(float *destination, const float *later) noexcept
        {
            for (int column = 0; column < 64; column += 4)
                vst1q_f32(destination + column,
                          addOrderedNEON(vld1q_f32(destination + column), vld1q_f32(later + column)));
        }

    private:
        /** @brief One-row range tile of a GPU-aligned non-compact (or 7/11 coded) publication. */
        [[gnu::always_inline]] static inline CPUNativeNEONProjectionTile<1> rangeTile(
            const View &view, const Q8_1Block *input, float *output, int chunk, int first, int count) noexcept
        {
            return CPUNativeNEONProjectionTile<1>::admittedPartitionRange(view, activation<1>(view, {input}),
                outputs<1>(view, {output}, chunk), chunk, first, count);
        }

        /** @brief Ordered compact partitions [first, first + count) with the single-row leaf family. */
        static void compactRange(Dot dot, const View &view, const Q8_1Block *input, float *output, int chunk,
                                 int first, int count) noexcept
        {
            // A lone row's I8MM leaf is the DotProd program (leafInstruction()).
#if defined(__ARM_FEATURE_DOTPROD)
            if (dot == Dot::I8MM || dot == Dot::DotProd)
                return compactRangeWith<multi_scale::NEONMultiScaleOps<Dot::DotProd>>(view, input, output, chunk,
                                                                                     first, count);
#endif
            (void)dot;
            compactRangeWith<multi_scale::NEONMultiScaleOps<Dot::ASIMD>>(view, input, output, chunk, first, count);
        }

        /** @brief Dispatch the compact codebook once, outside the range's K traversal. */
        template <typename Ops>
        static void compactRangeWith(const View &view, const Q8_1Block *input, float *output, int chunk,
                                     int first, int count) noexcept
        {
            using multi_scale::Reduction;
            const int blocks = view.blocks_per_row;
            const int partitions = CPUNativeNEONProjectionTile<1>::partitionsFor(view);
            const int per_partition = (blocks + partitions - 1) / partitions;
            const int begin = std::min(first * per_partition, blocks);
            const int end = std::min((first + count) * per_partition, blocks);
            const int columns = std::min(64, view.N - chunk * 64);
            const std::array<const Q8_1Block *, 1> in{input};
            const std::array<float *, 1> out{output};
            switch (view.codebook_id)
            {
#define LLAMINAR_NEON_MOE_COMPACT_RANGE(C) \
            case C: return multi_scale::rows<C, 4, 1, Reduction::OrderedPartitions, View, Ops>( \
                view, in, out, chunk, begin, end, false, count, per_partition, columns)
            LLAMINAR_NEON_MOE_COMPACT_RANGE(9);
            LLAMINAR_NEON_MOE_COMPACT_RANGE(10);
            LLAMINAR_NEON_MOE_COMPACT_RANGE(12);
            LLAMINAR_NEON_MOE_COMPACT_RANGE(13);
            LLAMINAR_NEON_MOE_COMPACT_RANGE(14);
            LLAMINAR_NEON_MOE_COMPACT_RANGE(15);
            LLAMINAR_NEON_MOE_COMPACT_RANGE(16);
            LLAMINAR_NEON_MOE_COMPACT_RANGE(17);
#undef LLAMINAR_NEON_MOE_COMPACT_RANGE
            }
            // requireExecutable() admitted only implemented compact codebooks.
            __builtin_unreachable();
        }

        /** @return Complete activation spans of each tile row. */
        template <std::size_t Rows>
        [[gnu::always_inline]] static inline std::array<std::span<const Q8_1Block>, Rows> activation(
            const View &view, const std::array<const Q8_1Block *, Rows> &input) noexcept
        {
            std::array<std::span<const Q8_1Block>, Rows> spans;
            for (std::size_t row = 0; row < Rows; ++row)
                spans[row] = {input[row], static_cast<std::size_t>(view.blocks_per_row)};
            return spans;
        }

        /** @return Exact live output spans of each tile row. */
        template <std::size_t Rows>
        [[gnu::always_inline]] static inline std::array<std::span<float>, Rows> outputs(
            const View &view, const std::array<float *, Rows> &output, int chunk) noexcept
        {
            const auto columns = static_cast<std::size_t>(std::min(64, view.N - chunk * 64));
            std::array<std::span<float>, Rows> spans;
            for (std::size_t row = 0; row < Rows; ++row)
                spans[row] = {output[row], columns};
            return spans;
        }

        /** @brief Run an admitted tile with the selected compiled integer family. */
        template <typename Tile>
        [[gnu::always_inline]] static inline void run(const Tile &tile, Dot dot) noexcept
        {
#if LLAMINAR_COMPILED_WITH_NEON_I8MM
            if (dot == Dot::I8MM)
                return tile.template executeAdmitted<Dot::I8MM>();
#endif
#if defined(__ARM_FEATURE_DOTPROD)
            if (dot == Dot::DotProd)
                return tile.template executeAdmitted<Dot::DotProd>();
#endif
            (void)dot;
            tile.template executeAdmitted<Dot::ASIMD>();
        }
    };
} // namespace llaminar2::cpu::native_quantised

#endif // __aarch64__ && __ARM_NEON

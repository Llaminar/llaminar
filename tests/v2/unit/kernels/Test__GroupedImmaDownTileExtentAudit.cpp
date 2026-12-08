/**
 * @file Test__GroupedImmaDownTileExtentAudit.cpp
 * @brief Device-free coverage for the grouped-IMMA Down tile extent audit.
 *
 * The B1 comparison reports the exact live directory extent of a submitted
 * grouped-IMMA Down launch separately from its capacity grid. These helpers
 * mirror the arithmetic of the device directory builder (ceil per owner),
 * distinguish partial (owner tail) live tiles, and quantify the wholly
 * inactive compute CTAs the fixed capacity grid submits. This file is also
 * the device-free oracle for the audit semantics: idle capacity slots are
 * NOT protocol requirements (the launch never needs them to make progress),
 * and the inactive-CTA count must include the grid.x column-tile factor.
 */
#include <gtest/gtest.h>

#include "kernels/cuda/gemm/CUDAMoEGroupedPrefillKernels.h"
#include "utils/DebugEnv.h"

#include <cstddef>
#include <cstdlib>
#include <string>
#include <vector>

namespace
{
    using llaminar2::cuda::moe::groupedImmaDirectoryEntries;
    using llaminar2::cuda::moe::groupedImmaInactiveComputeCtAs;
    using llaminar2::cuda::moe::groupedImmaLiveDirectoryEntries;
    using llaminar2::cuda::moe::groupedImmaPaddedRows;
    using llaminar2::cuda::moe::groupedImmaPartialLiveTiles;

    /** One fixture experts with skewed and balanced route counts. */
    std::vector<int> makeCounts(std::initializer_list<int> values)
    {
        return std::vector<int>(values);
    }

    TEST(GroupedImmaDownTileExtentAudit, LiveEntriesMatchDeviceCeilPerOwner)
    {
        const auto counts = makeCounts({13, 12, 13, 0, 25, 37});
        EXPECT_EQ(groupedImmaLiveDirectoryEntries(counts.data(), counts.size(), 16), 8u);
        EXPECT_EQ(groupedImmaLiveDirectoryEntries(counts.data(), counts.size(), 32), 6u);
        EXPECT_EQ(groupedImmaLiveDirectoryEntries(counts.data(), counts.size(), 64), 5u);
        // One active owner with exactly one full tile.
        EXPECT_EQ(groupedImmaLiveDirectoryEntries(counts.data(), 1, 16), 1u);
        // No owner with work yields zero live tiles.
        EXPECT_EQ(groupedImmaLiveDirectoryEntries(nullptr, 4, 16), 0u);
    }

    TEST(GroupedImmaDownTileExtentAudit, PartialLiveTilesAreOwnerTailsOnly)
    {
        const auto exact = makeCounts({16, 32, 64, 15, 33, 0});
        // 16/32/64 are exact multiples; 15 and 33 leave partial tails.
        EXPECT_EQ(groupedImmaPartialLiveTiles(exact.data(), exact.size(), 16), 2u);
        EXPECT_EQ(groupedImmaPartialLiveTiles(exact.data(), exact.size(), 32), 3u);
        // The zero owner is inert and never partial.
        const auto zeroes = makeCounts({0, 0, 0});
        EXPECT_EQ(groupedImmaPartialLiveTiles(zeroes.data(), zeroes.size(), 16), 0u);
        EXPECT_EQ(groupedImmaPartialLiveTiles(nullptr, 2, 16), 0u);
    }

    TEST(GroupedImmaDownTileExtentAudit, PaddedRowsAreInsideLiveTiles)
    {
        const auto counts = makeCounts({13, 16, 31});
        // 13 -> 1 tile -> 3 padded; 16 -> 1 -> 0; 31 -> 2 -> 1.
        EXPECT_EQ(groupedImmaPaddedRows(counts.data(), counts.size(), 16), 4u);
        // 13 -> 1x32 -> 19; 16 -> 1x32 -> 16; 31 -> 1x32 -> 1.
        EXPECT_EQ(groupedImmaPaddedRows(counts.data(), counts.size(), 32), 36u);
        EXPECT_EQ(groupedImmaPaddedRows(nullptr, 3, 16), 0u);
    }

    TEST(GroupedImmaDownTileExtentAudit, InactiveCtAsScaleWithGridX)
    {
        // Capacity grid: 128 column tiles x 449 directory slots.
        // 256 live entries => 193 idle slots => 193*128 wholly inactive CTAs.
        EXPECT_EQ(groupedImmaInactiveComputeCtAs(128, 449, 1, 256), 24704u);
        // Fully live grid => no inactive CTAs.
        EXPECT_EQ(groupedImmaInactiveComputeCtAs(128, 449, 1, 449), 0u);
        // Grid.z partitions directory slots; total slots = y*z. A grid that
        // is exactly full (live == y*z) has no inactive CTAs even with z>1.
        EXPECT_EQ(groupedImmaInactiveComputeCtAs(128, 2, 2, 4), 0u);
        EXPECT_EQ(groupedImmaInactiveComputeCtAs(128, 2, 2, 3), 128u);
        // Zero extents are degenerate inputs, never negative.
        EXPECT_EQ(groupedImmaInactiveComputeCtAs(0, 449, 1, 256), 0u);
        EXPECT_EQ(groupedImmaInactiveComputeCtAs(128, 0, 0, 0), 0u);
    }

    TEST(GroupedImmaDownTileExtentAudit, B1CellKnownValues)
    {
        // Exact B1 cell: M=1025 uniform, 256 experts, 6 routes/token
        // (6150 slots; 24/25 per expert), tile rows 16/32/64.
        const int per_expert[256] = {24};
        std::vector<int> counts(256, 24);
        for (int i = 0; i < 6; ++i)
            counts[i] = 25;
        EXPECT_EQ(groupedImmaLiveDirectoryEntries(counts.data(), counts.size(), 16), 512u);
        EXPECT_EQ(groupedImmaLiveDirectoryEntries(counts.data(), counts.size(), 32), 256u);
        EXPECT_EQ(groupedImmaLiveDirectoryEntries(counts.data(), counts.size(), 64), 256u);
        EXPECT_EQ(groupedImmaPartialLiveTiles(counts.data(), counts.size(), 16), 256u);
        EXPECT_EQ(groupedImmaPaddedRows(counts.data(), counts.size(), 16), 2042u);
        EXPECT_EQ(groupedImmaPaddedRows(counts.data(), counts.size(), 32), 2042u);
        EXPECT_EQ(groupedImmaPaddedRows(counts.data(), counts.size(), 64), 10234u);
        // Capacity grid for 6150 slots is 641 entries; 512 live => 129 idle
        // slots => 129*128 = 16512 wholly inactive CTAs (M=1025 r16).
        EXPECT_EQ(groupedImmaDirectoryEntries(6150, 256, 16), 641u);
        EXPECT_EQ(groupedImmaInactiveComputeCtAs(128, 641, 1, 512), 16512u);
    }

    TEST(GroupedImmaDownTileExtentAudit, IdleSlotsAreNotRequiredProtocol)
    {
        // Semantics guard: a launch with zero idle slots is valid and must not
        // require any extra control CTA; the sentinel exit exists only to keep
        // a fixed capacity grid correct when route loads shrink.
        const auto counts = makeCounts({16, 16, 16});
        const std::size_t live = groupedImmaLiveDirectoryEntries(
            counts.data(), counts.size(), 16);
        const std::size_t capacity =
            groupedImmaDirectoryEntries(48, counts.size(), 16);
        EXPECT_EQ(live, 3u);
        EXPECT_GE(capacity, live);
        EXPECT_EQ(groupedImmaInactiveComputeCtAs(128, capacity, 1, live),
                  (capacity - live) * 128u);
    }

    TEST(GroupedImmaDownTileExtentAudit, TileRowsAreNotEnvironmentSelectable)
    {
        // Ordinary inference must never reach the 32/64-row specializations.
        // The legacy env name must be inert: reload keeps the production 16
        // and does not activate the geometry override for the tile-row axis.
        // (The pre-B1 column/schedule overrides remain active on their own.)
        constexpr const char *kEnv = "LLAMINAR_CUDA_MOE_IMMA_DOWN_TILE_ROWS";
        constexpr const char *kGateCols = "LLAMINAR_CUDA_MOE_IMMA_GATEUP_COLUMNS";
        struct EnvGuard
        {
            std::string tile_rows_old, gate_cols_old;
            bool tile_rows_was_set = false, gate_cols_was_set = false;
            EnvGuard()
            {
                if (const char *v = std::getenv(kEnv))
                {
                    tile_rows_old = v;
                    tile_rows_was_set = true;
                }
                if (const char *v = std::getenv(kGateCols))
                {
                    gate_cols_old = v;
                    gate_cols_was_set = true;
                }
            }
            ~EnvGuard()
            {
                if (tile_rows_was_set)
                    setenv(kEnv, tile_rows_old.c_str(), 1);
                else
                    unsetenv(kEnv);
                if (gate_cols_was_set)
                    setenv(kGateCols, gate_cols_old.c_str(), 1);
                else
                    unsetenv(kGateCols);
                llaminar2::mutableDebugEnv().gemm.reload();
            }
        } guard;

        setenv(kEnv, "32", 1);
        unsetenv(kGateCols);
        llaminar2::mutableDebugEnv().gemm.reload();
        EXPECT_EQ(llaminar2::debugEnv().gemm.cuda_moe_imma_down_tile_rows, 16);
        EXPECT_FALSE(
            llaminar2::debugEnv().gemm.cuda_moe_imma_geometry_override_active);

        // Pre-B1 override surface is preserved: setting the gate columns env
        // still activates the existing explicit geometry override, but the
        // tile-row axis stays at production 16 regardless of its env value.
        setenv(kGateCols, "64", 1);
        llaminar2::mutableDebugEnv().gemm.reload();
        EXPECT_TRUE(
            llaminar2::debugEnv().gemm.cuda_moe_imma_geometry_override_active);
        EXPECT_EQ(
            llaminar2::debugEnv().gemm.cuda_moe_imma_gateup_columns, 64);
        EXPECT_EQ(llaminar2::debugEnv().gemm.cuda_moe_imma_down_tile_rows, 16);
    }
} // namespace

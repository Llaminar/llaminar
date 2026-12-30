/**
 * @file Test__CPUFlashAttentionLaunchPolicy.cpp
 * @brief Totality and cache-footprint tests for CPU FlashAttention2 dispatch.
 *
 * These tests deliberately avoid running attention or creating an OpenMP team.
 * They authenticate the typed production policy over dense ranges of M, K/V
 * context, local head geometry, compiler/runtime architecture, cache observations
 * and positive worker counts. ARM's canonical span must not consume fabricated
 * private-cache data or x86 measured bands. Metadata-only integer/byte extremes
 * reject overflow without pretending to own enormous tensor allocations.
 */

#include <gtest/gtest.h>

#include "v2/kernels/cpu/attention/CPUFlashAttentionLaunchPolicy.h"
#include "v2/tensors/BlockStructures.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace
{
    using namespace llaminar2;
    using namespace llaminar2::cpu::fa2_policy;

    /** Cascade Lake cache geometry used to lock in the measured policy band. */
    inline constexpr CPUFA2CacheGeometry kOneMiBPrivateL2{
        .private_l1d_bytes = 32 * 1024,
        .private_l2_bytes = 1024 * 1024,
        .shared_l3_bytes = 38ULL * 1024 * 1024,
        .cache_line_bytes = 64,
    };

    /** @brief Select the exact synthetic compiler family for a policy-only query.
     * @param isa Explicit fixture identity; no process capability is changed.
     * @return Smallest code-generation profile that can expose the runtime ISA.
     */
    [[nodiscard]] constexpr CPUFA2CodegenISA codegenFor(
        CPUFA2VectorISA isa) noexcept
    {
        switch (isa)
        {
        case CPUFA2VectorISA::Scalar:
            return CPUFA2CodegenISA::Scalar;
        case CPUFA2VectorISA::AVX2:
            return CPUFA2CodegenISA::AVX2;
        case CPUFA2VectorISA::AVX512:
            return CPUFA2CodegenISA::AVX512;
        case CPUFA2VectorISA::NEON:
            return CPUFA2CodegenISA::NEON;
        case CPUFA2VectorISA::NEONDotProd:
            return CPUFA2CodegenISA::NEONDotProd;
        case CPUFA2VectorISA::Invalid:
            return CPUFA2CodegenISA::Invalid;
        }
        return CPUFA2CodegenISA::Invalid;
    }

    /** Build exact FP32 per-head row geometry for one policy query. */
    [[nodiscard]] constexpr CPUFA2KVTileGeometry fp32TileGeometry(
        int head_dim,
        int kv_rows,
        CPUFA2CacheGeometry cache = kOneMiBPrivateL2)
    {
        return {
            .storage_pair = CPUFA2KVStoragePair::FP32,
            .vector_isa = CPUFA2VectorISA::AVX2,
            .codegen_isa = CPUFA2CodegenISA::AVX2,
            .head_dim = head_dim,
            .kv_rows = kv_rows,
            .key_head_row_bytes =
                static_cast<std::size_t>(head_dim) * sizeof(float),
            .value_head_row_bytes =
                static_cast<std::size_t>(head_dim) * sizeof(float),
            .cache = cache,
        };
    }

    /** @return Exact stored bytes for one TurboQuant head row. */
    [[nodiscard]] constexpr std::size_t turboQuantRowBytes(
        bool tq8,
        int head_dim) noexcept
    {
        return tq8 ? 8ULL + static_cast<std::size_t>(head_dim)
                   : 8ULL + static_cast<std::size_t>(head_dim) / 2ULL;
    }

    /** Build one native TurboQuant pair geometry for policy-only tests. */
    [[nodiscard]] constexpr CPUFA2KVTileGeometry turboQuantTileGeometry(
        CPUFA2KVStoragePair pair,
        CPUFA2VectorISA isa,
        int head_dim,
        CPUFA2CacheGeometry cache = kOneMiBPrivateL2)
    {
        const bool key_is_tq8 =
            pair == CPUFA2KVStoragePair::TQ8_TQ4 ||
            pair == CPUFA2KVStoragePair::TQ8_TQ8;
        const bool value_is_tq8 =
            pair == CPUFA2KVStoragePair::TQ4_TQ8 ||
            pair == CPUFA2KVStoragePair::TQ8_TQ8;
        return {
            .storage_pair = pair,
            .vector_isa = isa,
            .codegen_isa = codegenFor(isa),
            .head_dim = head_dim,
            .kv_rows = 8192,
            .key_head_row_bytes = turboQuantRowBytes(key_is_tq8, head_dim),
            .value_head_row_bytes = turboQuantRowBytes(value_is_tq8, head_dim),
            .cache = cache,
        };
    }

    /** @brief Build physical Q8_1 row geometry for one policy query.
     * @param isa Explicit synthetic runtime identity.
     * @param head_dim Logical elements in the original head.
     * @param cache Named observed/synthetic private-cache fixture.
     * @return Complete block-storage byte geometry, not a decoded FP32 width.
     */
    [[nodiscard]] constexpr CPUFA2KVTileGeometry q8TileGeometry(
        CPUFA2VectorISA isa,
        int head_dim,
        CPUFA2CacheGeometry cache = kOneMiBPrivateL2)
    {
        const std::size_t row_bytes =
            ((static_cast<std::size_t>(head_dim) + 31) / 32) * sizeof(Q8_1Block);
        return {
            .storage_pair = CPUFA2KVStoragePair::Q8_1,
            .vector_isa = isa,
            .codegen_isa = codegenFor(isa),
            .head_dim = head_dim,
            .kv_rows = 8192,
            .key_head_row_bytes = row_bytes,
            .value_head_row_bytes = row_bytes,
            .cache = cache,
        };
    }
} // namespace

TEST(Test__CPUFlashAttentionLaunchPolicy,
     TileWorkingSetModelsOneStreamingOperandPerPhase)
{
    const CPUFA2KVTileGeometry geometry =
        fp32TileGeometry(/*head_dim=*/128, /*kv_rows=*/4096);

    const std::size_t expected =
        2ULL * 128 * sizeof(float) + // resident Q and output vectors
        128ULL * sizeof(float) +     // online-softmax scores
        128ULL * 128 * sizeof(float) + // one streaming K or V phase
        2ULL * 64;                   // loop metadata/cache-line allowance
    EXPECT_EQ(cpuFA2TileWorkingSetBytes(geometry, 128), expected);
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     MeasuredOneMiBL2PolicySelectsOneBatchInvariantTilePerGeometry)
{
    EXPECT_EQ(selectCPUFA2KVTile(
                  fp32TileGeometry(64, 4096)),
              256);
    EXPECT_EQ(selectCPUFA2KVTile(
                  fp32TileGeometry(128, 4096)),
              256);
    EXPECT_EQ(selectCPUFA2KVTile(
                  fp32TileGeometry(256, 4096)),
              128);
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     EmpiricalNativeCodecBandsAreCodecAndISASpecific)
{
    struct ExpectedBand
    {
        CPUFA2KVStoragePair pair = CPUFA2KVStoragePair::Invalid;
        CPUFA2VectorISA isa = CPUFA2VectorISA::Invalid;
        std::array<int, 3> tiles{};
    };
    constexpr std::array<int, 3> head_dims{64, 128, 256};
    constexpr std::array<ExpectedBand, 8> expected{{
        {CPUFA2KVStoragePair::TQ4_TQ4, CPUFA2VectorISA::AVX2, {128, 64, 128}},
        {CPUFA2KVStoragePair::TQ4_TQ8, CPUFA2VectorISA::AVX2, {256, 256, 32}},
        {CPUFA2KVStoragePair::TQ8_TQ4, CPUFA2VectorISA::AVX2, {128, 128, 128}},
        {CPUFA2KVStoragePair::TQ8_TQ8, CPUFA2VectorISA::AVX2, {256, 256, 64}},
        {CPUFA2KVStoragePair::TQ4_TQ4, CPUFA2VectorISA::AVX512, {256, 64, 128}},
        {CPUFA2KVStoragePair::TQ4_TQ8, CPUFA2VectorISA::AVX512, {256, 256, 64}},
        {CPUFA2KVStoragePair::TQ8_TQ4, CPUFA2VectorISA::AVX512, {256, 128, 64}},
        {CPUFA2KVStoragePair::TQ8_TQ8, CPUFA2VectorISA::AVX512, {128, 128, 128}},
    }};

    for (const ExpectedBand &band : expected)
    {
        for (std::size_t index = 0; index < head_dims.size(); ++index)
        {
            EXPECT_EQ(
                selectCPUFA2KVTile(turboQuantTileGeometry(
                    band.pair,
                    band.isa,
                    head_dims[index])),
                band.tiles[index])
                << cpuFA2KVStoragePairName(band.pair) << ' '
                << cpuFA2VectorISAName(band.isa)
                << " head_dim=" << head_dims[index];
        }
    }

    constexpr std::array<int, 3> q8_tiles{256, 256, 256};
    for (std::size_t index = 0; index < head_dims.size(); ++index)
    {
        EXPECT_EQ(
            selectCPUFA2KVTile(q8TileGeometry(
                CPUFA2VectorISA::AVX512,
                head_dims[index])),
            q8_tiles[index])
            << "q8_1 avx512 head_dim=" << head_dims[index];
    }

    CPUFA2KVTileGeometry fp32_avx512 = fp32TileGeometry(256, 8192);
    fp32_avx512.vector_isa = CPUFA2VectorISA::AVX512;
    fp32_avx512.codegen_isa = CPUFA2CodegenISA::AVX512;
    EXPECT_EQ(selectCPUFA2KVTile(fp32_avx512), 256);
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     AVX512CodegenWithAVX2RuntimeUsesItsOwnMeasuredBands)
{
    struct ExpectedBand
    {
        CPUFA2KVStoragePair pair = CPUFA2KVStoragePair::Invalid;
        std::array<int, 3> tiles{};
    };
    constexpr std::array<int, 3> head_dims{64, 128, 256};
    constexpr std::array<ExpectedBand, 4> expected{{
        {CPUFA2KVStoragePair::TQ4_TQ4, {128, 64, 128}},
        {CPUFA2KVStoragePair::TQ4_TQ8, {256, 256, 32}},
        {CPUFA2KVStoragePair::TQ8_TQ4, {128, 16, 32}},
        {CPUFA2KVStoragePair::TQ8_TQ8, {4, 256, 64}},
    }};

    for (const ExpectedBand &band : expected)
    {
        for (std::size_t index = 0; index < head_dims.size(); ++index)
        {
            CPUFA2KVTileGeometry geometry = turboQuantTileGeometry(
                band.pair,
                CPUFA2VectorISA::AVX2,
                head_dims[index]);
            geometry.codegen_isa = CPUFA2CodegenISA::AVX512;
            EXPECT_EQ(selectCPUFA2KVTile(geometry), band.tiles[index])
                << cpuFA2KVStoragePairName(band.pair)
                << " head_dim=" << head_dims[index];
        }
    }

    CPUFA2KVTileGeometry q16 = fp32TileGeometry(64, 8192);
    q16.storage_pair = CPUFA2KVStoragePair::Q16_1;
    q16.codegen_isa = CPUFA2CodegenISA::AVX512;
    q16.key_head_row_bytes = 136;
    q16.value_head_row_bytes = 136;
    EXPECT_EQ(selectCPUFA2KVTile(q16), 32);

    CPUFA2KVTileGeometry native_avx2 = turboQuantTileGeometry(
        CPUFA2KVStoragePair::TQ8_TQ8,
        CPUFA2VectorISA::AVX2,
        64);
    EXPECT_EQ(selectCPUFA2KVTile(native_avx2), 256);
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     EmpiricalTileNeverExceedsDetectedCacheCapacity)
{
    constexpr CPUFA2CacheGeometry tiny_private_l2{
        .private_l1d_bytes = 32 * 1024,
        .private_l2_bytes = 32 * 1024,
        .shared_l3_bytes = 8 * 1024 * 1024,
        .cache_line_bytes = 64,
    };
    EXPECT_EQ(
        selectCPUFA2KVTile(turboQuantTileGeometry(
            CPUFA2KVStoragePair::TQ8_TQ4,
            CPUFA2VectorISA::AVX2,
            256,
            tiny_private_l2)),
        8);
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     ExplicitTournamentTilesRejectUncompiledValuesInsteadOfRounding)
{
    const CPUFA2KVTileGeometry geometry =
        fp32TileGeometry(128, 4096);
    for (const int candidate : kCompiledKVTiles)
        EXPECT_EQ(selectCPUFA2KVTile(geometry, candidate), candidate);

    EXPECT_EQ(selectCPUFA2KVTile(geometry, -1), 0);
    EXPECT_EQ(selectCPUFA2KVTile(geometry, 3), 0);
    EXPECT_EQ(selectCPUFA2KVTile(geometry, 12), 0);
    EXPECT_EQ(selectCPUFA2KVTile(geometry, 2048), 0);
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     TileChoiceIsInvariantAcrossEveryPositiveKVLength)
{
    const int expected = selectCPUFA2KVTile(fp32TileGeometry(64, 1));
    ASSERT_EQ(expected, kInstalledMaximumKVTile);
    for (const int kv_rows : {1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32,
                              255, 256, 257, 8192, 131072, 1048576})
    {
        EXPECT_EQ(selectCPUFA2KVTile(fp32TileGeometry(64, kv_rows)), expected)
            << "K/V history growth must not select another reduction tree at "
            << kv_rows << " rows";
    }

    const CPUFA2KVTileGeometry geometry = fp32TileGeometry(64, 16384);
    EXPECT_EQ(selectCPUFA2KVTile(geometry, 512), 0);
    EXPECT_EQ(selectCPUFA2KVTile(geometry, 1024), 0);
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     CodecISAAndKVLengthDispatchAreTotalAndInvariant)
{
    constexpr std::array<CPUFA2KVStoragePair, 9> pairs{
        CPUFA2KVStoragePair::FP32,
        CPUFA2KVStoragePair::FP16,
        CPUFA2KVStoragePair::BF16,
        CPUFA2KVStoragePair::Q16_1,
        CPUFA2KVStoragePair::Q8_1,
        CPUFA2KVStoragePair::TQ4_TQ4,
        CPUFA2KVStoragePair::TQ4_TQ8,
        CPUFA2KVStoragePair::TQ8_TQ4,
        CPUFA2KVStoragePair::TQ8_TQ8,
    };
    constexpr std::array<CPUFA2VectorISA, 5> isas{
        CPUFA2VectorISA::Scalar, CPUFA2VectorISA::AVX2, CPUFA2VectorISA::AVX512,
        CPUFA2VectorISA::NEON, CPUFA2VectorISA::NEONDotProd,
    };
    constexpr std::array<CPUFA2CodegenISA, 5> codegen_isas{
        CPUFA2CodegenISA::Scalar, CPUFA2CodegenISA::AVX2, CPUFA2CodegenISA::AVX512,
        CPUFA2CodegenISA::NEON, CPUFA2CodegenISA::NEONDotProd,
    };
    constexpr std::array<int, 3> head_dims{64, 128, 256};
    constexpr std::array<int, 18> kv_rows{
        1, 2, 3, 4, 15, 16, 31, 32, 255,
        256, 257, 511, 512, 8192, 131072, 262144, 1048576, 2147483647};

    for (const CPUFA2KVStoragePair pair : pairs)
    {
        for (const CPUFA2VectorISA isa : isas)
        {
            for (const CPUFA2CodegenISA codegen_isa : codegen_isas)
            {
                if (!cpuFA2CodegenSupportsRuntimeISA(codegen_isa, isa))
                {
                    continue;
                }
                for (const int head_dim : head_dims)
                {
                    CPUFA2KVTileGeometry geometry =
                        pair >= CPUFA2KVStoragePair::TQ4_TQ4
                            ? turboQuantTileGeometry(pair, isa, head_dim)
                            : fp32TileGeometry(head_dim, 1);
                    geometry.storage_pair = pair;
                    geometry.vector_isa = isa;
                    geometry.codegen_isa = codegen_isa;
                    if (pair == CPUFA2KVStoragePair::FP16 ||
                        pair == CPUFA2KVStoragePair::BF16)
                    {
                        geometry.key_head_row_bytes =
                            static_cast<std::size_t>(head_dim) * 2;
                        geometry.value_head_row_bytes =
                            geometry.key_head_row_bytes;
                    }
                    else if (pair == CPUFA2KVStoragePair::Q16_1)
                    {
                        geometry.key_head_row_bytes =
                            static_cast<std::size_t>(head_dim) * 2 + 16;
                        geometry.value_head_row_bytes =
                            geometry.key_head_row_bytes;
                    }
                    else if (pair == CPUFA2KVStoragePair::Q8_1)
                    {
                        geometry.key_head_row_bytes =
                            static_cast<std::size_t>(head_dim) * 9 / 8;
                        geometry.value_head_row_bytes =
                            geometry.key_head_row_bytes;
                    }

                    geometry.kv_rows = kv_rows.front();
                    const int expected = selectCPUFA2KVTile(geometry);
                    ASSERT_TRUE(std::find(
                                    kCompiledKVTiles.begin(),
                                    kCompiledKVTiles.end(),
                                    expected) != kCompiledKVTiles.end())
                        << cpuFA2KVStoragePairName(pair) << ' '
                        << cpuFA2VectorISAName(isa)
                        << " codegen=" << cpuFA2CodegenISAName(codegen_isa)
                        << " head_dim=" << head_dim;
                    for (const int rows : kv_rows)
                    {
                        geometry.kv_rows = rows;
                        EXPECT_EQ(selectCPUFA2KVTile(geometry), expected)
                            << cpuFA2KVStoragePairName(pair) << ' '
                            << cpuFA2VectorISAName(isa)
                            << " codegen="
                            << cpuFA2CodegenISAName(codegen_isa)
                            << " head_dim=" << head_dim
                            << " kv_rows=" << rows;
                    }
                }
            }
        }
    }

    EXPECT_EQ(selectCPUFA2KVTile({}), 0);
    CPUFA2KVTileGeometry invalid = fp32TileGeometry(128, 4096);
    invalid.storage_pair = static_cast<CPUFA2KVStoragePair>(255);
    EXPECT_EQ(selectCPUFA2KVTile(invalid), 0);
    invalid = fp32TileGeometry(128, 4096);
    invalid.vector_isa = static_cast<CPUFA2VectorISA>(255);
    EXPECT_EQ(selectCPUFA2KVTile(invalid), 0);
    invalid = fp32TileGeometry(128, 4096);
    invalid.codegen_isa = CPUFA2CodegenISA::Invalid;
    EXPECT_EQ(selectCPUFA2KVTile(invalid), 0);
    invalid = fp32TileGeometry(128, 4096);
    invalid.vector_isa = CPUFA2VectorISA::AVX512;
    invalid.codegen_isa = CPUFA2CodegenISA::AVX2;
    EXPECT_EQ(selectCPUFA2KVTile(invalid), 0);
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     CacheAndGeometryTotalityCoversUnseenHeadContextAndStorageWidths)
{
    constexpr std::array<int, 9> head_dims{
        1, 32, 64, 80, 96, 128, 192, 256, 512};
    constexpr std::array<int, 10> kv_rows{
        1, 2, 15, 16, 255, 256, 511, 512, 131072, 1048576};
    constexpr std::array<std::size_t, 4> storage_bytes{
        1, 2, 4, 8};
    constexpr std::array<std::size_t, 5> l2_sizes{
        128 * 1024,
        256 * 1024,
        512 * 1024,
        1024 * 1024,
        2 * 1024 * 1024};

    for (const int head_dim : head_dims)
    {
        for (const int rows : kv_rows)
        {
            for (const std::size_t bytes : storage_bytes)
            {
                for (const std::size_t l2 : l2_sizes)
                {
                    const CPUFA2KVTileGeometry geometry{
                        .storage_pair = CPUFA2KVStoragePair::FP32,
                        .vector_isa = CPUFA2VectorISA::AVX2,
                        .codegen_isa = CPUFA2CodegenISA::AVX2,
                        .head_dim = head_dim,
                        .kv_rows = rows,
                        .key_head_row_bytes =
                            static_cast<std::size_t>(head_dim) * bytes,
                        .value_head_row_bytes =
                            static_cast<std::size_t>(head_dim) * bytes,
                        .cache = {
                            .private_l1d_bytes = 32 * 1024,
                            .private_l2_bytes = l2,
                            .shared_l3_bytes = 64 * 1024 * 1024,
                            .cache_line_bytes = 64,
                        },
                    };
                    const int tile = selectCPUFA2KVTile(geometry);
                    EXPECT_GE(tile, kMinimumKVTile);
                    EXPECT_LE(tile, kMaximumKVTile);
                }
            }
        }
    }
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     RequestedPhysicalAxesAreHonoredAndGeometrySelectionUsesSurplusWorkers)
{
    const CPUFA2ParallelGeometry base{
        .batch_size = 1,
        .query_rows = 1,
        .local_query_heads = 4,
        .kv_rows = 8192,
        .physical_workers = 28,
        .requested_axis =
            attention::AttentionPrefillParallelAxis::GeometrySelected,
    };

    CPUFA2ParallelPlan plan = selectCPUFA2ParallelPlan(base);
    ASSERT_TRUE(plan.valid);
    EXPECT_EQ(plan.mode, CPUFA2PhysicalMode::KeyValueContext);
    EXPECT_EQ(plan.context_partitions, 7);
    EXPECT_EQ(plan.arithmetic_partitions, 32);
    EXPECT_EQ(plan.partial_slots, 32);

    plan = selectCPUFA2ParallelPlan({
        .batch_size = 1,
        .query_rows = 128,
        .local_query_heads = 4,
        .kv_rows = 8192,
        .physical_workers = 28,
        .requested_axis =
            attention::AttentionPrefillParallelAxis::GeometrySelected,
    });
    ASSERT_TRUE(plan.valid);
    EXPECT_EQ(plan.mode, CPUFA2PhysicalMode::QuerySequence);
    EXPECT_EQ(plan.context_partitions, 1);

    plan = selectCPUFA2ParallelPlan({
        .batch_size = 1,
        .query_rows = 1,
        .local_query_heads = 4,
        .kv_rows = 8192,
        .physical_workers = 28,
        .requested_axis =
            attention::AttentionPrefillParallelAxis::QuerySequence,
    });
    ASSERT_TRUE(plan.valid);
    EXPECT_EQ(plan.mode, CPUFA2PhysicalMode::QuerySequence);

    plan = selectCPUFA2ParallelPlan({
        .batch_size = 1,
        .query_rows = 128,
        .local_query_heads = 4,
        .kv_rows = 8192,
        .physical_workers = 28,
        .requested_axis =
            attention::AttentionPrefillParallelAxis::KeyValueContext,
    });
    ASSERT_TRUE(plan.valid);
    EXPECT_EQ(plan.mode, CPUFA2PhysicalMode::KeyValueContext);
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     ContextPartitionCountIsInvariantAcrossGroupedM)
{
    int reference_partitions = 0;
    for (const int query_rows : {1, 2, 4, 8, 16})
    {
        const CPUFA2ParallelPlan plan = selectCPUFA2ParallelPlan({
            .batch_size = 1,
            .query_rows = query_rows,
            .local_query_heads = 4,
            .kv_rows = 8192,
            .physical_workers = 28,
            .requested_axis =
                attention::AttentionPrefillParallelAxis::KeyValueContext,
        });
        ASSERT_TRUE(plan.valid);
        ASSERT_TRUE(plan.usesContextParallelism());
        if (reference_partitions == 0)
            reference_partitions = plan.context_partitions;
        EXPECT_EQ(plan.context_partitions, reference_partitions);
        EXPECT_EQ(plan.arithmetic_partitions, 32);
        EXPECT_EQ(plan.context_partitions, 7);
    }
}

TEST(Test__CPUFlashAttentionLaunchPolicy,
     MContextHeadAndPositiveWorkerCountDispatchAreTotal)
{
    constexpr std::array<int, 78> query_row_samples{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
        47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
        62, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513,
        1023, 1024, 4096, 65536};
    constexpr std::array<int, 8> contexts{
        1, 16, 255, 256, 511, 512, 131072, 1048576};
    constexpr std::array<int, 9> heads{
        1, 2, 4, 7, 8, 14, 16, 32, 128};
    constexpr std::array<int, 15> worker_samples{
        1, 2, 3, 4, 7, 8, 14, 27, 28, 56, 64, 127, 128, 255, 256};
    constexpr std::array<attention::AttentionPrefillParallelAxis, 3> axes{
        attention::AttentionPrefillParallelAxis::QuerySequence,
        attention::AttentionPrefillParallelAxis::KeyValueContext,
        attention::AttentionPrefillParallelAxis::GeometrySelected};

    std::size_t checked = 0;
    for (const int query_rows : query_row_samples)
    {
        for (const int kv_rows : contexts)
        {
            for (const int local_heads : heads)
            {
                for (const int workers : worker_samples)
                {
                    for (const auto axis : axes)
                    {
                        const CPUFA2ParallelPlan plan =
                            selectCPUFA2ParallelPlan({
                                .batch_size = 1,
                                .query_rows = query_rows,
                                .local_query_heads = local_heads,
                                .kv_rows = kv_rows,
                                .physical_workers = workers,
                                .requested_axis = axis,
                            });
                        ++checked;
                        if (!plan.valid || plan.output_rows <= 0 ||
                            plan.context_partitions < 1 ||
                            plan.partial_slots < plan.output_rows ||
                            static_cast<std::int64_t>(plan.partial_slots) >
                                static_cast<std::int64_t>(plan.output_rows) *
                                    (workers + 1LL))
                        {
                            ADD_FAILURE()
                                << "dispatch hole at M=" << query_rows
                                << " K/V=" << kv_rows
                                << " heads=" << local_heads
                                << " workers=" << workers
                                << " axis=" << static_cast<int>(axis);
                            return;
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(checked,
              query_row_samples.size() * contexts.size() * heads.size() *
                  worker_samples.size() * axes.size());
}

/** @test Compiler/runtime identities cannot cross architectures or silently become scalar. */
TEST(Test__CPUFlashAttentionLaunchPolicy, NativeISAIdentityRejectsForeignEnvelopes)
{
    EXPECT_EQ(compiledCPUFA2CodegenISA(), codegenFor(cpuFA2VectorISAFor(compiledCPUISALevel())));
    EXPECT_EQ(cpuFA2VectorISAFor(static_cast<ISALevel>(255)), CPUFA2VectorISA::Invalid);
    for (auto runtime : {CPUFA2VectorISA::NEON, CPUFA2VectorISA::NEONDotProd})
        for (auto codegen : {CPUFA2CodegenISA::Scalar, CPUFA2CodegenISA::AVX2, CPUFA2CodegenISA::AVX512})
            EXPECT_FALSE(cpuFA2CodegenSupportsRuntimeISA(codegen, runtime));
    for (auto codegen : {CPUFA2CodegenISA::NEON, CPUFA2CodegenISA::NEONDotProd})
        for (auto runtime : {CPUFA2VectorISA::Scalar, CPUFA2VectorISA::AVX2, CPUFA2VectorISA::AVX512})
            EXPECT_FALSE(cpuFA2CodegenSupportsRuntimeISA(codegen, runtime));
    EXPECT_TRUE(cpuFA2CodegenSupportsRuntimeISA(CPUFA2CodegenISA::NEON, CPUFA2VectorISA::NEON));
    EXPECT_FALSE(cpuFA2CodegenSupportsRuntimeISA(CPUFA2CodegenISA::NEON, CPUFA2VectorISA::NEONDotProd));
    EXPECT_TRUE(cpuFA2CodegenSupportsRuntimeISA(CPUFA2CodegenISA::NEONDotProd, CPUFA2VectorISA::NEON));
    EXPECT_TRUE(cpuFA2CodegenSupportsRuntimeISA(CPUFA2CodegenISA::NEONDotProd, CPUFA2VectorISA::NEONDotProd));
    EXPECT_STREQ(cpuFA2VectorISAName(CPUFA2VectorISA::NEON), "neon");
    EXPECT_STREQ(cpuFA2CodegenISAName(CPUFA2CodegenISA::NEONDotProd), "neon-dotprod");
    const auto observed = observedCPUFA2PolicyCache();
    if (cpuFA2UsesCanonicalSpanPolicy(compiledCPUFA2CodegenISA()))
    {
        EXPECT_EQ(observed.private_l1d_bytes, 0u);
        EXPECT_EQ(observed.private_l2_bytes, 0u);
        EXPECT_EQ(observed.shared_l3_bytes, 0u);
        EXPECT_EQ(observed.cache_line_bytes, 0u);
    }
    else
    {
        const auto &cache = cpu_cache_observation();
        EXPECT_EQ(observed.private_l2_bytes, cache.private_l2_bytes);
        EXPECT_EQ(observed.cache_line_bytes, cache.cache_line_bytes);
    }
}

/** @test Native ARM policy is total over every storage pair without invented cache or x86 timings. */
TEST(Test__CPUFlashAttentionLaunchPolicy, ARMCanonicalSpanDoesNotBorrowX86CacheEvidence)
{
    constexpr std::array<CPUFA2KVStoragePair, 12> pairs{
        CPUFA2KVStoragePair::FP32, CPUFA2KVStoragePair::FP16, CPUFA2KVStoragePair::BF16,
        CPUFA2KVStoragePair::Q16_1, CPUFA2KVStoragePair::Q8_1, CPUFA2KVStoragePair::AQ8_Q8_1,
        CPUFA2KVStoragePair::AQ8_TQ4, CPUFA2KVStoragePair::AQ8_TQ8,
        CPUFA2KVStoragePair::TQ4_TQ4, CPUFA2KVStoragePair::TQ4_TQ8,
        CPUFA2KVStoragePair::TQ8_TQ4, CPUFA2KVStoragePair::TQ8_TQ8};
    const auto row_bytes = [](CPUFA2KVStoragePair pair, int head) -> std::pair<std::size_t, std::size_t>
    {
        const auto width = static_cast<std::size_t>(head);
        const auto q8 = ((width + 31) / 32) * sizeof(Q8_1Block);
        const auto q16 = ((width + 31) / 32) * sizeof(Q16_1Block);
        const auto tq4 = 8 + width / 2;
        const auto tq8 = 8 + width;
        const auto aq8 = 4 + width;
        switch (pair)
        {
        case CPUFA2KVStoragePair::FP32: return {width * 4, width * 4};
        case CPUFA2KVStoragePair::FP16:
        case CPUFA2KVStoragePair::BF16: return {width * 2, width * 2};
        case CPUFA2KVStoragePair::Q16_1: return {q16, q16};
        case CPUFA2KVStoragePair::Q8_1: return {q8, q8};
        case CPUFA2KVStoragePair::AQ8_Q8_1: return {aq8, q8};
        case CPUFA2KVStoragePair::AQ8_TQ4: return {aq8, tq4};
        case CPUFA2KVStoragePair::AQ8_TQ8: return {aq8, tq8};
        case CPUFA2KVStoragePair::TQ4_TQ4: return {tq4, tq4};
        case CPUFA2KVStoragePair::TQ4_TQ8: return {tq4, tq8};
        case CPUFA2KVStoragePair::TQ8_TQ4: return {tq8, tq4};
        case CPUFA2KVStoragePair::TQ8_TQ8: return {tq8, tq8};
        case CPUFA2KVStoragePair::Invalid: return {0, 0};
        }
        return {0, 0};
    };
    for (auto codegen : {CPUFA2CodegenISA::NEON, CPUFA2CodegenISA::NEONDotProd})
        for (auto runtime : {CPUFA2VectorISA::NEON, CPUFA2VectorISA::NEONDotProd})
        {
            if (!cpuFA2CodegenSupportsRuntimeISA(codegen, runtime)) continue;
            for (auto pair : pairs)
                for (int head : {64, 128, 256})
                    for (int rows : {1, 4, 31, 256, 257, 8192, std::numeric_limits<int>::max()})
                    {
                        const auto [key_bytes, value_bytes] = row_bytes(pair, head);
                        CPUFA2KVTileGeometry geometry{
                            .storage_pair = pair, .vector_isa = runtime, .codegen_isa = codegen,
                            .head_dim = head, .kv_rows = rows,
                            .key_head_row_bytes = key_bytes, .value_head_row_bytes = value_bytes,
                            .cache = {.cache_line_bytes = 0}};
                        ASSERT_TRUE(geometry.valid());
                        EXPECT_FALSE(geometry.cache.valid());
                        EXPECT_EQ(cpuFA2EmpiricalTile(pair, runtime, codegen, head), 0);
                        EXPECT_EQ(selectCPUFA2KVTile(geometry), kCanonicalContextPartitionRows);
                        EXPECT_EQ(cpuFA2TileWorkingSetBytes(geometry, 256),
                            std::size_t(head) * sizeof(float) * 2 + 256 * sizeof(float) +
                            256 * std::max(key_bytes, value_bytes));
                        for (int tile : kCompiledKVTiles) EXPECT_EQ(selectCPUFA2KVTile(geometry, tile), tile);
                        // Supplying a named synthetic x86 cache cannot turn
                        // the ARM policy into a measurement from that socket.
                        geometry.cache = kOneMiBPrivateL2;
                        EXPECT_EQ(selectCPUFA2KVTile(geometry), kCanonicalContextPartitionRows);
                    }
        }
}

/** @test Byte-footprint wrap is rejected rather than admitted as a small tile. */
TEST(Test__CPUFlashAttentionLaunchPolicy, WorkingSetOverflowRejectsWithoutNarrowing)
{
    auto geometry = fp32TileGeometry(128, 1024);
    geometry.key_head_row_bytes = std::numeric_limits<std::size_t>::max();
    EXPECT_EQ(cpuFA2TileWorkingSetBytes(geometry, 4), 0);
    EXPECT_EQ(selectCPUFA2KVTile(geometry), 0);
    EXPECT_EQ(selectCPUFA2KVTile(geometry, 4), 0);
    geometry.vector_isa = CPUFA2VectorISA::NEON;
    geometry.codegen_isa = CPUFA2CodegenISA::NEON;
    geometry.cache = {.cache_line_bytes = 0};
    EXPECT_EQ(selectCPUFA2KVTile(geometry), 0);
    geometry.key_head_row_bytes = std::numeric_limits<std::size_t>::max() / 256;
    EXPECT_GT(cpuFA2TileWorkingSetBytes(geometry, 4), 0);
    EXPECT_EQ(cpuFA2TileWorkingSetBytes(geometry, 256), 0);
    EXPECT_EQ(selectCPUFA2KVTile(geometry), 0);
    EXPECT_EQ(selectCPUFA2KVTile(geometry, 256), 0);
}

/** @test Shared tiles cannot silently realign a row or consume its partial tail. */
TEST(Test__CPUFlashAttentionLaunchPolicy, KVTraversalRetainsRowLocalFourTokenGroups)
{
    const CPUFA2VisibleTokenGroups left{253, 256};
    EXPECT_EQ(left.tailBegin(), 253);
    EXPECT_FALSE(left.usesTileAt(253));
    const CPUFA2VisibleTokenGroups right{257, 267};
    EXPECT_FALSE(right.usesTileAt(256));
    EXPECT_TRUE(right.usesTileAt(257));
    EXPECT_FALSE(right.usesTileAt(258));
    EXPECT_TRUE(right.usesTileAt(261));
    EXPECT_FALSE(right.usesTileAt(265));
    EXPECT_EQ(right.tailBegin(), 265);

    const std::array groups{left, right, CPUFA2VisibleTokenGroups{257, 265}, CPUFA2VisibleTokenGroups{258, 263}};
    std::array<int, 4> next{253, 257, 257, 258};
    int loads = 0;
    visitCPUFA2VisibleTokenGroups(253, 267, static_cast<int>(groups.size()),
        [&](int row) { return groups[row]; },
        [&](int token) { ++loads; return token; },
        [&](int row, int token, int loaded) {
            EXPECT_EQ(token, next[row]);
            EXPECT_EQ(token, loaded);
            next[row] += 4;
        },
        [&](int row, int token) { EXPECT_EQ(token, next[row]++); });
    EXPECT_EQ(loads, 3); // Tiles 257 and 261 are shared; 258 is not.
    EXPECT_EQ(next, (std::array{256, 267, 265, 263}));
}

/** @test Identical visibility shares one tile per group and preserves every row's tail. */
TEST(Test__CPUFlashAttentionLaunchPolicy, UniformVisibleSpanVisitsEachTileOnce)
{
    std::array<int, 3> next{258, 258, 258};
    int loads = 0;
    visitCPUFA2VisibleTokenGroups(256, 512, static_cast<int>(next.size()),
        [&](int) { return CPUFA2VisibleTokenGroups{258, 269}; },
        [&](int token) { ++loads; return token; },
        [&](int row, int token, int loaded) {
            EXPECT_EQ(token, next[row]);
            EXPECT_EQ(token, loaded);
            next[row] += 4;
        },
        [&](int row, int token) { EXPECT_EQ(token, next[row]++); });
    EXPECT_EQ(loads, 2);
    EXPECT_EQ(next, (std::array{269, 269, 269}));
}

/**
 * @test Uniform and mixed row visibility take the same code path.
 *
 * Each callback has one call site, so a row's arithmetic is the same compiled
 * code whether its batch neighbours share its visibility or not. Splitting the
 * same rows into different batches must therefore produce identical per-row
 * operation sequences.
 */
TEST(Test__CPUFlashAttentionLaunchPolicy, RowBatchingDoesNotChangeAnyRowSequence)
{
    const std::array rows{CPUFA2VisibleTokenGroups{256, 263}, CPUFA2VisibleTokenGroups{256, 263},
        CPUFA2VisibleTokenGroups{256, 266}, CPUFA2VisibleTokenGroups{258, 269}};
    const auto sequences = [&](int first_row, int count) {
        std::array<std::vector<int>, rows.size()> events;
        visitCPUFA2VisibleTokenGroups(256, 512, count,
            [&](int local) { return rows[first_row + local]; },
            [](int token) { return token; },
            [&](int local, int token, int) { events[first_row + local].push_back(token); },
            [&](int local, int token) { events[first_row + local].push_back(-token); });
        return events;
    };
    const auto together = sequences(0, 4);
    for (int row = 0; row < 4; ++row)
        EXPECT_EQ(sequences(row, 1)[row], together[row]) << "row " << row;
    const auto pair = sequences(0, 2);
    EXPECT_EQ(pair[0], together[0]);
    EXPECT_EQ(pair[1], together[1]);
}

/** @test A fully hidden canonical span performs no K/V traffic or row updates. */
TEST(Test__CPUFlashAttentionLaunchPolicy, FullyHiddenSpanDoesNotVisitTokens)
{
    int visibility_calls = 0;
    visitCPUFA2VisibleTokenGroups(256, 512, 3,
        [&](int row) {
            ++visibility_calls;
            return row == 0 ? CPUFA2VisibleTokenGroups{512, 512} :
                CPUFA2VisibleTokenGroups{512, 256};
        },
        [](int token) { ADD_FAILURE() << "Unexpected load " << token; return token; },
        [](int, int, int) { ADD_FAILURE() << "Unexpected tile update"; },
        [](int, int) { ADD_FAILURE() << "Unexpected scalar update"; });
    EXPECT_EQ(visibility_calls, 3);
}

/** @test KV reuse preserves head ownership on clipped TP edges and canonical span identity. */
TEST(Test__CPUFlashAttentionLaunchPolicy, KVTraversalOwnsEachClippedLocalHeadOnce)
{
    CPUFA2KVTraversalGeometry geometry{
        .query_heads = 10,
        .kv_heads = 4,
        .head_start = 3,
        .query_heads_per_kv = 4,
        .kv_rows = 257,
        .workers = 8,
        .native_key_head_bytes = 256,
        .native_value_head_bytes = 256,
        .private_l2_bytes = 2u << 20,
    };
    const auto grouped = selectCPUFA2KVTraversal(geometry);
    ASSERT_TRUE(grouped.valid());
    EXPECT_EQ(grouped.mode, CPUFA2KVTraversal::HeadGroup);
    EXPECT_EQ(grouped.head_group_count, 4);
    EXPECT_EQ(grouped.head_group_width, 1);
    EXPECT_EQ(grouped.span_count, 2);
    ASSERT_EQ(grouped.itemCount(), 8u);
    EXPECT_EQ(grouped.item(7).first_head, 3);
    EXPECT_EQ(grouped.item(7).end_head, 4);
    EXPECT_EQ(grouped.item(7).first_token, 256);
    EXPECT_EQ(grouped.item(7).end_token, 257);
    EXPECT_EQ(grouped.queriesFor(0).first, 0);
    EXPECT_EQ(grouped.queriesFor(0).end, 1);
    EXPECT_EQ(grouped.queriesFor(3).first, 9);
    EXPECT_EQ(grouped.queriesFor(3).end, 10);

    geometry.kv_rows = 4097;
    const auto streamed = selectCPUFA2KVTraversal(geometry);
    ASSERT_TRUE(streamed.valid());
    EXPECT_EQ(streamed.mode, CPUFA2KVTraversal::TokenRowSpan);
    EXPECT_EQ(streamed.span_count, 17);
    EXPECT_EQ(streamed.head_group_count, 1);
    EXPECT_EQ(streamed.head_group_width, 4);
    ASSERT_EQ(streamed.itemCount(), 17u);
    EXPECT_EQ(streamed.item(16).first_head, 0);
    EXPECT_EQ(streamed.item(16).end_head, 4);
    EXPECT_EQ(streamed.item(16).first_token, 4096);
    EXPECT_EQ(streamed.item(16).end_token, 4097);
    EXPECT_EQ(streamed.item(17).end_token, 0);
    for (int head = 0; head < 4; ++head)
    {
        EXPECT_EQ(streamed.queriesFor(head).first, grouped.queriesFor(head).first);
        EXPECT_EQ(streamed.queriesFor(head).end, grouped.queriesFor(head).end);
    }

    geometry.workers = 32;
    EXPECT_EQ(selectCPUFA2KVTraversal(geometry).mode, CPUFA2KVTraversal::HeadGroup);
    geometry.native_value_head_bytes = std::numeric_limits<std::size_t>::max();
    EXPECT_FALSE(selectCPUFA2KVTraversal(geometry).valid());
    geometry.native_value_head_bytes = 256;
    geometry.head_start = std::numeric_limits<int>::max();
    EXPECT_FALSE(selectCPUFA2KVTraversal(geometry).valid());
}

/** @test Original integer geometry is bounded before products and ceiling divisions. */
TEST(Test__CPUFlashAttentionLaunchPolicy, ParallelGeometryBoundsPrecedeMultiplication)
{
    constexpr int limit = std::numeric_limits<int>::max();
    CPUFA2ParallelGeometry geometry{
        .batch_size = limit, .query_rows = limit, .local_query_heads = limit,
        .kv_rows = limit, .physical_workers = limit,
        .requested_axis = attention::AttentionPrefillParallelAxis::KeyValueContext};
    EXPECT_FALSE(geometry.valid());
    EXPECT_FALSE(selectCPUFA2ParallelPlan(geometry).valid);
    geometry.batch_size = 1;
    geometry.query_rows = 1;
    geometry.local_query_heads = 1;
    auto plan = selectCPUFA2ParallelPlan(geometry);
    ASSERT_TRUE(plan.valid);
    EXPECT_EQ(plan.arithmetic_partitions, 8388608);
    EXPECT_EQ(plan.context_partitions, 8388608);
    EXPECT_EQ(plan.partial_slots, 8388609);
    geometry.batch_size = limit;
    geometry.kv_rows = 512;
    EXPECT_TRUE(geometry.valid());
    EXPECT_FALSE(selectCPUFA2ParallelPlan(geometry).valid);
    geometry.requested_axis = attention::AttentionPrefillParallelAxis::QuerySequence;
    plan = selectCPUFA2ParallelPlan(geometry);
    ASSERT_TRUE(plan.valid);
    EXPECT_EQ(plan.output_rows, limit);
    EXPECT_EQ(plan.partial_slots, limit);
}

/**
 * @test Context rows split only until spans, head groups and chunks give every worker an item.
 *
 * Qwen2.5-0.5B decode (14/2 heads, 4 spans at 1k context) on 32 workers has
 * only eight span x KV-head items; four chunks of each head's seven rows give
 * every worker work. Long histories and full teams keep whole heads.
 */
TEST(Test__CPUFlashAttentionLaunchPolicy, ContextRowChunksReachWorkerCountWithoutSplittingFurther)
{
    EXPECT_EQ(selectCPUFA2ContextRowChunks(4, 2, 7, 32), 4);
    EXPECT_EQ(selectCPUFA2ContextRowChunks(64, 1, 7, 32), 1);
    EXPECT_EQ(selectCPUFA2ContextRowChunks(16, 2, 7, 32), 1);
    // Never more chunks than rows; one row per item is the finest split.
    EXPECT_EQ(selectCPUFA2ContextRowChunks(2, 1, 3, 64), 3);
    EXPECT_EQ(selectCPUFA2ContextRowChunks(1, 1, 1, 128), 1);
    // Odd and non-power-of-two teams and span counts.
    EXPECT_EQ(selectCPUFA2ContextRowChunks(3, 1, 10, 5), 2);
    EXPECT_EQ(selectCPUFA2ContextRowChunks(5, 3, 9, 7), 1);
    EXPECT_EQ(selectCPUFA2ContextRowChunks(1, 1, 16, 1), 1);
    for (const int workers : {1, 2, 5, 7, 8, 31, 32, 64, 96})
        for (const int spans : {1, 3, 4, 17})
            for (const int groups : {1, 2, 5})
                for (const int rows : {1, 4, 7, 15})
                {
                    const int chunks = selectCPUFA2ContextRowChunks(spans, groups, rows, workers);
                    ASSERT_GE(chunks, 1);
                    ASSERT_LE(chunks, rows);
                    const std::int64_t items = std::int64_t{spans} * groups * chunks;
                    // Either every worker gets an item or every row is its own chunk.
                    EXPECT_TRUE(items >= workers || chunks == rows);
                    // The split is minimal: one chunk fewer would starve a worker.
                    if (chunks > 1)
                        EXPECT_LT(std::int64_t{spans} * groups * (chunks - 1), workers);
                }
    EXPECT_EQ(selectCPUFA2ContextRowChunks(0, 1, 1, 1), 0);
    EXPECT_EQ(selectCPUFA2ContextRowChunks(1, 0, 1, 1), 0);
    EXPECT_EQ(selectCPUFA2ContextRowChunks(1, 1, 0, 1), 0);
    EXPECT_EQ(selectCPUFA2ContextRowChunks(1, 1, 1, 0), 0);
}

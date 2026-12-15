/**
 * @file Test__QwenSparseAttention.cpp
 * @brief Device-free regressions for QSA causal pooling, selection, and rollback.
 *
 * Tests exercise production CPU entrypoints with dirty persistent scratch, every
 * tail length, the 2048-token threshold, nonzero RoPE origins, and acceptance
 * across a complete-block boundary. Grouped results are compared byte-for-byte
 * with serial transactions, including the native selected-index attention path.
 * Canonical consumer-local compact KV slices additionally cover every logical
 * degree1..8; these are CPU operation tests, not multi-device model certification.
 */
#include "kernels/cpu/attention/CPUQwenSparseFP32Program.h"
#include "kernels/cpu/rotation/ActivationRotation.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "kernels/qwen4exp/QwenSparseMath.h"
#include "kernels/qwen4exp/QwenSparseQueryRowWork.h"
#include "../../integration/kernels/qwen4exp/QwenSparseNativeCodecFixture.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <limits>
#include <omp.h>
#include "utils/OpenMPUtils.h"

namespace llaminar2::qwen4exp
{
namespace
{
/** @brief Restore the caller's OpenMP worker policy after explicit thread-count regressions. */
struct ThreadPolicy
{
    int prior = omp_get_max_threads();
    /** @brief Restore setup-owned worker count after the focused test. */
    ~ThreadPolicy() { omp_set_num_threads(prior); }
};
/** @brief Compact CPU fixture with independent mutable cache and transaction state. */
struct SparseFixture
{
    QwenSparseReplay replay;
    std::vector<float> query, raw, partial, pools, norm, cosine, sine, prepared, scores;
    std::vector<std::int32_t> selected, count;
    QwenSparseIndexer p;
    /** @brief Bind admitted storage and deterministic nonzero input/cache values. */
    SparseFixture(int prefix, int rows, int capacity, int origin = 0)
        : replay{prefix, rows, origin}, query(rows * 4 * 128), raw(rows * 128), partial(4 * 128),
          pools(((capacity + 3) / 4) * 128), norm(128, 1.0f),
          cosine((capacity + origin) * 32, 1.0f), sine((capacity + origin) * 32, 0.0f),
          prepared(rows * 4 * 128, NAN), scores(rows * ((capacity + 3) / 4), NAN),
          selected(rows * QwenSparseSelected, -77), count(rows, -77)
    {
        for (std::size_t i = 0; i < query.size(); ++i) query[i] = std::sin(float(i + 1) * 0.13f);
        for (std::size_t i = 0; i < raw.size(); ++i) raw[i] = std::cos(float(i + 1) * 0.073f);
        for (std::size_t i = 0; i < partial.size(); ++i) partial[i] = std::sin(float(i + 2) * 0.033f);
        for (std::size_t i = 0; i < pools.size(); ++i) pools[i] = std::cos(float(i + 2) * 0.041f);
        p = {.replay = &replay, .query = query.data(), .raw_keys = raw.data(), .partial_keys = partial.data(),
             .pooled_keys = pools.data(), .query_norm = norm.data(), .key_norm = norm.data(),
             .cosine = cosine.data(), .sine = sine.data(), .prepared_query = prepared.data(),
             .scores = scores.data(), .selected = selected.data(), .selected_count = count.data(),
             .row_capacity = rows, .token_capacity = capacity, .block_capacity = (capacity + 3) / 4,
             .position_capacity = capacity + origin};
    }
};

/** @test Combined CTA capacity is checked independently of live replay counts. */
TEST(QwenSparseAttention, FusedPreparationGridAndCrossRoleAliases)
{
    for(const int rows:{1,16,33,2048})
    {
        const auto grid=qwenSparsePreparationGrid(rows);
        EXPECT_EQ(grid.pool_blocks,(rows+6)/4);EXPECT_EQ(grid.query_blocks,rows*4);
        EXPECT_EQ(grid.total_blocks,grid.pool_blocks+grid.query_blocks);
    }
    EXPECT_THROW((void)qwenSparsePreparationGrid(0),std::invalid_argument);
    EXPECT_THROW((void)qwenSparsePreparationGrid(std::numeric_limits<int>::max()),std::invalid_argument);
    for (int rows : {1,16})
        EXPECT_EQ(qwenSparsePreparationGrid(rows).program,QwenSparsePreparationProgram::FusedGrouped);
    for (int rows : {17,33,512,65536})
        EXPECT_EQ(qwenSparsePreparationGrid(rows).program,QwenSparsePreparationProgram::SeparatePrefill);
    EXPECT_NO_THROW((void)qwenSparsePreparationGrid(505290269));
    EXPECT_THROW((void)qwenSparsePreparationGrid(505290270),std::invalid_argument);
    SparseFixture f(3,16,4096);
    const auto original=f.p;
    EXPECT_NO_THROW(validateQwenSparseIndexer(f.p)); // Shared immutable norm is legal.
    const auto reject=[&](QwenSparseIndexer p){EXPECT_THROW(validateQwenSparseIndexer(p),std::invalid_argument);};
    f.p.pooled_keys=const_cast<float*>(f.p.query)+1;reject(f.p);
    f.p=original;f.p.pooled_keys=const_cast<float*>(f.p.query_norm);reject(f.p);
    f.p=original;f.p.prepared_query=const_cast<float*>(f.p.raw_keys)+1;reject(f.p);
    f.p=original;f.p.prepared_query=const_cast<float*>(f.p.partial_keys);reject(f.p);
    f.p=original;f.p.prepared_query=const_cast<float*>(f.p.key_norm);reject(f.p);
    f.p=original;f.p.prepared_query=f.p.pooled_keys+1;reject(f.p);
    f.p=original;f.p.prepared_query=const_cast<float*>(f.p.cosine);reject(f.p);
    f.p=original;f.p.pooled_keys=reinterpret_cast<float*>(const_cast<QwenSparseReplay*>(f.p.replay));reject(f.p);
    f.p=original;f.p.raw_keys=f.p.query;EXPECT_NO_THROW(validateQwenSparseIndexer(f.p)); // Read/read alias.
    f.p=original;f.p.prepared_query=const_cast<float*>(f.p.query);EXPECT_NO_THROW(validateQwenSparseIndexer(f.p)); // Same-head in-place query preparation.
    QwenSparseTransactionPrior codec{};codec.row_capacity=16;
    f.p=original;f.p.transaction_prior=&codec;f.p.replay=&codec.replay;f.p.partial_keys=codec.partial;
    EXPECT_NO_THROW(validateQwenSparseIndexer(f.p)); // Canonical prior-header/tail owner.
    f.p=original;f.p.prepared_query=reinterpret_cast<float*>(UINTPTR_MAX-3);reject(f.p);
    f.p=original;EXPECT_NO_THROW(validateQwenSparseIndexer(f.p));
}

TEST(QwenSparseAttention, ExplicitRepresentationAndStaticBindingValidation)
{
    for (unsigned bits = 0; bits <= 65535; ++bits)
    {
        const float value = detail::decodeHalf(static_cast<std::uint16_t>(bits));
        if (std::isnan(value)) continue;
        ASSERT_EQ(detail::encodeHalf(value), bits);
    }
    EXPECT_EQ(detail::roundRepresentation(1.00390625f, QwenSparseScalar::BF16), 1.0f);
    EXPECT_EQ(detail::roundRepresentation(1.01171875f, QwenSparseScalar::BF16), 1.015625f);
    SparseFixture f(0, 1, 16);
    EXPECT_NO_THROW(validateQwenSparseIndexer(f.p));
    f.p.block_capacity = 1;
    EXPECT_THROW(validateQwenSparseIndexer(f.p), std::invalid_argument);
    f.p.block_capacity = 4;
    f.p.representation = static_cast<QwenSparseScalar>(99);
    EXPECT_THROW(validateQwenSparseIndexer(f.p), std::invalid_argument);
}

TEST(QwenSparseAttention, PoolBeforeNormAndFirstTokenRotaryPosition)
{
    SparseFixture f(3, 2, 16, 7);
    std::fill(f.query.begin(), f.query.end(), 0.0f);
    for (int member = 0; member < 3; ++member)
        for (int d = 0; d < 128; ++d) f.partial[member * 128 + d] = float(member + 1) * float(d + 1) * 0.001f;
    for (int d = 0; d < 128; ++d) f.raw[d] = float(d + 1) * 0.004f;
    // Only absolute position seven is rotated by ninety degrees. A block-end
    // or transaction-local position silently produces a different pool here.
    std::fill_n(f.cosine.data() + 7 * 32, 32, 0.0f);
    std::fill_n(f.sine.data() + 7 * 32, 32, 1.0f);
    for (auto representation : {QwenSparseScalar::FP32, QwenSparseScalar::FP16, QwenSparseScalar::BF16})
    {
        f.p.representation = representation;
        cpuQwenSparseIndexer(f.p);
        float pooled[128], sum = 0;
        for (int d = 0; d < 128; ++d)
        {
            float value = detail::roundRepresentation(f.partial[d], representation);
            value += detail::roundRepresentation(f.partial[128 + d], representation);
            value += detail::roundRepresentation(f.partial[256 + d], representation);
            value += detail::roundRepresentation(f.raw[d], representation);
            pooled[d] = detail::roundRepresentation(value * 0.25f, representation);
            sum += pooled[d] * pooled[d];
        }
        const float inverse = 1.0f / std::sqrt(sum / 128.0f + 1e-6f);
        for (int d = 0; d < 128; ++d)
        {
            const int source = d < 32 ? d + 32 : d < 64 ? d - 32 : d;
            const float expected = detail::roundRepresentation(pooled[source] * inverse, representation) * (d < 32 ? -1 : 1);
            EXPECT_NEAR(f.pools[d], expected, representation == QwenSparseScalar::FP32 ? 2e-6f : 0.0f);
        }
    }
}

TEST(QwenSparseAttention, EveryTailThresholdTiesAndDirtyLargeToSmallReplay)
{
    SparseFixture f(2047, 9, 4096);
    std::fill(f.query.begin(), f.query.end(), 0.0f);
    cpuQwenSparseIndexer(f.p);
    for (int row = 0; row < 9; ++row)
    {
        const int visible = 2048 + row;
        const int expected = std::min(visible / 4, 512) * 4 + visible % 4;
        ASSERT_EQ(f.count[row], expected);
        for (int i = 0; i < 2048; ++i) EXPECT_EQ(f.selected[row * QwenSparseSelected + i], i);
        for (int i = 2048; i < expected; ++i)
            EXPECT_EQ(f.selected[row * QwenSparseSelected + i], visible / 4 * 4 + i - 2048);
    }
    f.replay.prefix_tokens = 0;
    f.replay.live_rows = 1;
    cpuQwenSparseIndexer(f.p);
    EXPECT_EQ(f.count[0], 1);
    EXPECT_EQ(f.selected[0], 0);
    for (int row = 1; row < 9; ++row) EXPECT_EQ(f.count[row], 0);
    f.replay.live_rows = 0;
    cpuQwenSparseIndexer(f.p);
    EXPECT_TRUE(std::all_of(f.count.begin(), f.count.end(), [](int n) { return n == 0; }));
}

TEST(QwenSparseAttention, GroupedIndexerMatchesSerialTransactionsEveryRepresentation)
{
    ThreadPolicy thread_policy;
    for (auto representation : {QwenSparseScalar::FP32, QwenSparseScalar::FP16, QwenSparseScalar::BF16})
    for (int prefix : {3, 2047, 2050})
    {
        SparseFixture grouped(prefix, 15, 4096, 11);
        SparseFixture serial(prefix, 15, 4096, 11);
        grouped.p.representation = serial.p.representation = representation;
        omp_set_num_threads(3);
        cpuQwenSparseIndexer(grouped.p);
        for (int row = 0; row < 15; ++row)
        {
            serial.replay.live_rows = 1;
            serial.p.row_capacity = 1;
            serial.p.query = serial.query.data() + row * 4 * 128;
            serial.p.raw_keys = serial.raw.data() + row * 128;
            cpuQwenSparseIndexer(serial.p);
            ASSERT_EQ(grouped.count[row], serial.count[0]);
            EXPECT_EQ(std::memcmp(grouped.selected.data() + row * QwenSparseSelected, serial.selected.data(),
                                  serial.count[0] * sizeof(std::int32_t)), 0);
            EXPECT_EQ(std::memcmp(grouped.prepared.data() + row * 4 * 128, serial.prepared.data(), 4 * 128 * sizeof(float)), 0);
            const int accepted = 1;
            cpuQwenSparseCommitPartial({.replay = &serial.replay, .prior_partial = serial.partial.data(),
                .raw_keys = serial.p.raw_keys, .acceptance = AcceptedRequestPrefixes::counted(DeviceRequestRowRanges::deviceCounted(1,1,&serial.replay.live_rows),&accepted),
                .partial_keys = serial.partial.data()});
            ++serial.replay.prefix_tokens;
        }
        EXPECT_EQ(std::memcmp(grouped.pools.data(), serial.pools.data(),
                              ((prefix + 15) / 4) * 128 * sizeof(float)), 0);
    }
}

TEST(QwenSparseAttention, RollbackAcrossBlockBoundaryOverwritesRejectedPools)
{
    SparseFixture f(3, 6, 32);
    const auto original_partial = f.partial;
    cpuQwenSparseIndexer(f.p);
    const int accepted = 2;
    cpuQwenSparseCommitPartial({.replay = &f.replay, .prior_partial = f.partial.data(), .raw_keys = f.raw.data(),
        .acceptance = AcceptedRequestPrefixes::counted(DeviceRequestRowRanges::deviceCounted(1,6,&f.replay.live_rows),&accepted), .partial_keys = f.partial.data()});
    EXPECT_EQ(std::memcmp(f.partial.data(), f.raw.data() + 128, 128 * sizeof(float)), 0);
    f.replay.prefix_tokens = 5;
    f.replay.live_rows = 3;
    std::fill(f.raw.begin(), f.raw.end(), 3.0f);
    cpuQwenSparseIndexer(f.p);
    SparseFixture clean(5, 3, 32);
    clean.partial = f.partial;
    std::fill(clean.raw.begin(), clean.raw.end(), 3.0f);
    cpuQwenSparseIndexer(clean.p);
    EXPECT_EQ(std::memcmp(f.pools.data() + 128, clean.pools.data() + 128, 128 * sizeof(float)), 0);
    const int rejected = 0;
    f.replay.prefix_tokens = 3;
    std::copy(original_partial.begin(), original_partial.end(), f.partial.begin());
    cpuQwenSparseCommitPartial({.replay = &f.replay, .prior_partial = f.partial.data(), .raw_keys = f.raw.data(),
        .acceptance = AcceptedRequestPrefixes::counted(DeviceRequestRowRanges::deviceCounted(1,6,&f.replay.live_rows),&rejected), .partial_keys = f.partial.data()});
    EXPECT_EQ(f.partial, original_partial);
}

/** @test Ordinary zero acceptance is a no-op on a distinct dirty destination, not prior restoration. */
TEST(QwenSparseAttention, OrdinaryTailNoOpAndExactAcceptedPrefix)
{
    ThreadPolicy restore;omp_set_num_threads(1);
    constexpr int capacity=3,width=128;
    for(int prefix : {0,1,2,3,5,7})for(int live : {3,1,0,2,3})for(int accepted=0;accepted<=live;++accepted)
    {
        SCOPED_TRACE(prefix);
        SCOPED_TRACE(live);
        SCOPED_TRACE(accepted);
        SparseFixture f(prefix,capacity,16);f.replay.live_rows=live;
        for(std::size_t i=0;i<f.partial.size();++i)f.partial[i]=-float(i+1);
        for(std::size_t i=0;i<f.raw.size();++i)f.raw[i]=float(i+1001);
        const auto prior=f.partial,raw=f.raw;
        std::vector<float> destination(4*width,-24680.0f),expected=destination;
        if(live>0 && accepted>0)
        {
            std::vector<float> suffix(prior.begin(),prior.begin()+(prefix%4)*width);
            suffix.insert(suffix.end(),raw.begin(),raw.begin()+accepted*width);
            const auto complete=(suffix.size()/(4*width))*(4*width);
            std::copy(suffix.begin()+complete,suffix.end(),expected.begin());
        }
        cpuQwenSparseCommitPartial({.replay=&f.replay,.prior_partial=f.partial.data(),.raw_keys=f.raw.data(),
            .acceptance=AcceptedRequestPrefixes::counted(DeviceRequestRowRanges::deviceCounted(1,capacity,&f.replay.live_rows),&accepted),
            .partial_keys=destination.data()});
        EXPECT_EQ(std::memcmp(destination.data(),expected.data(),destination.size()*sizeof(float)),0);
        EXPECT_EQ(f.partial,prior);EXPECT_EQ(f.raw,raw);
        EXPECT_EQ(f.replay.prefix_tokens,prefix);EXPECT_EQ(f.replay.live_rows,live);
    }
}

TEST(QwenSparseAttention, NativeSelectedAttentionIsGroupedSerialByteEquivalent)
{
    constexpr int rows = 7, capacity = 16;
    SparseFixture f(3, rows, capacity);
    cpuQwenSparseIndexer(f.p);
    std::vector<float> query(rows * 24 * 256), gate(query.size()), output(query.size()), serial(query.size());
    std::vector<float> keys(capacity * 2 * 256), values(keys.size());
    for (std::size_t i = 0; i < query.size(); ++i) { query[i] = std::sin(float(i) * .01f); gate[i] = std::cos(float(i) * .02f); }
    for (std::size_t i = 0; i < keys.size(); ++i) { keys[i] = std::cos(float(i) * .01f); values[i] = std::sin(float(i) * .03f); }
    for (auto representation : {QwenSparseScalar::FP32, QwenSparseScalar::FP16, QwenSparseScalar::BF16})
    {
        std::vector<std::uint16_t> key16(keys.size()), value16(values.size());
        if (representation != QwenSparseScalar::FP32)
            for (std::size_t i = 0; i < keys.size(); ++i)
            {
                key16[i] = representation == QwenSparseScalar::FP16 ? detail::encodeHalf(keys[i]) : std::uint16_t(detail::floatBits(detail::roundRepresentation(keys[i], representation)) >> 16);
                value16[i] = representation == QwenSparseScalar::FP16 ? detail::encodeHalf(values[i]) : std::uint16_t(detail::floatBits(detail::roundRepresentation(values[i], representation)) >> 16);
            }
        const std::size_t scalar = representation == QwenSparseScalar::FP32 ? 4 : 2;
        QwenSparseAttention p{.replay = &f.replay, .query = query.data(),
            .kv = {.keys = {.data = representation == QwenSparseScalar::FP32 ? static_cast<void *>(keys.data()) : key16.data(),
                           .token_stride_bytes = 512 * scalar, .head_stride_bytes = 256 * scalar,
                           .codec = representation == QwenSparseScalar::FP32 ? TensorType::FP32 : representation == QwenSparseScalar::FP16 ? TensorType::FP16 : TensorType::BF16},
                   .values = {.data = representation == QwenSparseScalar::FP32 ? static_cast<void *>(values.data()) : value16.data(),
                           .token_stride_bytes = 512 * scalar, .head_stride_bytes = 256 * scalar,
                           .codec = representation == QwenSparseScalar::FP32 ? TensorType::FP32 : representation == QwenSparseScalar::FP16 ? TensorType::FP16 : TensorType::BF16}},
            .selected = f.selected.data(), .selected_count = f.count.data(), .gate = gate.data(), .output = output.data(),
            .row_capacity = rows, .token_capacity = capacity};
        cpuQwenSparseAttention(p);
        for (int row = 0; row < rows; ++row)
        {
            QwenSparseReplay state{3 + row, 1, 0};
            p.replay = &state; p.query = query.data() + row * 24 * 256; p.gate = gate.data() + row * 24 * 256;
            p.selected = f.selected.data() + row * QwenSparseSelected; p.selected_count = f.count.data() + row;
            p.output = serial.data() + row * 24 * 256; p.row_capacity = 1;
            cpuQwenSparseAttention(p);
        }
        EXPECT_EQ(std::memcmp(output.data(), serial.data(), output.size() * sizeof(float)), 0);
    }
}

/** @test Odd three-query shards retain every original global KV mapping and exact native decode. */
TEST(QwenSparseAttention, ReplicatedKVOddQueryIntervalsMatchFullOriginalHeads)
{
    ThreadPolicy thread_policy;
    omp_set_num_threads(3);
    constexpr int rows = 2, tokens = 8, local_heads = 3, dimension = 256;
    SparseFixture f(3, rows, tokens);
    cpuQwenSparseIndexer(f.p);
    std::vector<float> query(rows * 24 * dimension), gate(query.size()), full(query.size());
    for (std::size_t i = 0; i < query.size(); ++i)
    {
        query[i] = static_cast<float>(static_cast<int>(i % 113) - 56) / 64;
        gate[i] = static_cast<float>(static_cast<int>(i % 23) - 11) / 16;
    }
    for (const auto codec : {TensorType::FP32, TensorType::FP16, TensorType::BF16,
            TensorType::Q8_1, TensorType::Q16_1, TensorType::AQ8, TensorType::TQ4, TensorType::TQ8})
    {
        SCOPED_TRACE(static_cast<int>(codec));
        // AQ8 is a key-only codec; preserve its actual supported FP32 value pair.
        test::NativeCodecFixture keys(codec, tokens), values(codec == TensorType::AQ8 ? TensorType::FP32 : codec, tokens);
        QwenSparseAttention complete{.replay = &f.replay, .query = query.data(),
            .kv = {.keys = keys.bank(), .values = values.bank()}, .selected = f.selected.data(),
            .selected_count = f.count.data(), .gate = gate.data(), .output = full.data(),
            .row_capacity = rows, .token_capacity = tokens};
        ASSERT_NO_THROW(cpuQwenSparseAttention(complete));
        std::vector<float> local_query(rows * local_heads * dimension), local_gate(local_query.size()), actual(local_query.size());
        for (const int first : {0, 3, 6, 9, 12, 15, 18, 21})
        {
            SCOPED_TRACE(first);
            for (int row = 0; row < rows; ++row)
            {
                std::copy_n(query.data() + (row * 24 + first) * dimension, local_heads * dimension,
                    local_query.data() + row * local_heads * dimension);
                std::copy_n(gate.data() + (row * 24 + first) * dimension, local_heads * dimension,
                    local_gate.data() + row * local_heads * dimension);
            }
            auto local = complete;
            local.query = local_query.data(); local.gate = local_gate.data(); local.output = actual.data();
            local.query_heads = local_heads; local.query_head_start = first;
            std::fill(actual.begin(), actual.end(), -91.0f);
            ASSERT_NO_THROW(cpuQwenSparseAttention(local));
            for (int row = 0; row < rows; ++row)
                EXPECT_EQ(std::memcmp(actual.data() + row * local_heads * dimension,
                    full.data() + (row * 24 + first) * dimension, local_heads * dimension * sizeof(float)), 0);
            local.query_head_start = 22; // Global query interval would extend beyond original24.
            std::fill(actual.begin(), actual.end(), -91.0f);
            EXPECT_THROW(cpuQwenSparseAttention(local), std::invalid_argument);
            EXPECT_TRUE(std::all_of(actual.begin(), actual.end(), [](float v) { return v == -91.0f; }));
        }
    }
}

/** @test Compact bank fixture accepts only authenticated original-consumer assignment authority. */
TEST(QwenSparseAttention, CompactConsumerKVRejectsUndeclaredOrForeignGeometry)
{
    test::NativeCodecFixture source(TensorType::FP16,1,32,false);
    const auto legacy=TensorParallelConfig::equalSplit(4,24,2,10240,248320);
    EXPECT_THROW((test::ConsumerLocalCodecFixture(source,legacy,0)),std::invalid_argument);
    const auto undeclared=TensorParallelConfig::equalSplit(4,24,2,10240,248320,std::nullopt,KVHeadCoveragePolicy::QueryInterval);
    EXPECT_THROW((test::ConsumerLocalCodecFixture(source,undeclared,0)),std::invalid_argument);
    const auto grain=QueryHeadPartitionDeclaration::fromOriginalConsumers(24,{{16,48}});
    const auto actual=TensorParallelConfig::equalSplit(4,24,2,10240,248320,std::nullopt,KVHeadCoveragePolicy::QueryInterval,grain);
    EXPECT_THROW((test::ConsumerLocalCodecFixture(source,actual,-1)),std::out_of_range);
    EXPECT_THROW((test::ConsumerLocalCodecFixture(source,actual,4)),std::out_of_range);
}

/** @test Canonical consumer-local native KV bytes match full original heads for every degree1..8. */
TEST(QwenSparseAttention, CompactConsumerKVEveryDegreeMatchesFullOriginalBytes)
{
    ThreadPolicy thread_policy;omp_set_num_threads(3);
    constexpr int rows=3,tokens=8,dimension=256,full_width=24*dimension;
    QwenSparseReplay replay{5,rows,17};
    std::vector<float> query(rows*full_width),gate(query.size()),full(query.size());
    for(std::size_t i=0;i<query.size();++i)
    {query[i]=float(int(i%113)-56)/64.f;gate[i]=float(int(i%23)-11)/16.f;}
    std::vector<std::int32_t> selected(rows*QwenSparseSelected,-99),counts{3,4,5};
    for(int row=0;row<rows;++row)for(int i=0;i<counts[row];++i)selected[row*QwenSparseSelected+i]=i;
    const auto grain=QueryHeadPartitionDeclaration::fromOriginalConsumers(24,{{16,48}});
    for(const auto codec:{TensorType::FP32,TensorType::FP16,TensorType::BF16,TensorType::Q8_1,
            TensorType::Q16_1,TensorType::AQ8,TensorType::TQ4,TensorType::TQ8})
    for(int block:{32,64,128})
    {
        if(block!=32 && codec!=TensorType::Q16_1)continue;
        SCOPED_TRACE(::testing::Message()<<"codec="<<int(codec)<<" block="<<block);
        test::NativeCodecFixture keys(codec,tokens,block,false),values(codec==TensorType::AQ8?TensorType::FP32:codec,tokens,block,false);
        QwenSparseAttention original{.replay=&replay,.query=query.data(),
            .kv={.keys=keys.bank(),.values=values.bank(),.addressing=QwenSparseKVAddressing::FixedLogicalView,
                 .logical_view={.logical_row_origin=6,.physical_row_capacity=tokens}},
            .selected=selected.data(),.selected_count=counts.data(),.gate=gate.data(),.output=full.data(),
            .row_capacity=rows,.token_capacity=tokens};
        replay.live_rows=rows;for(int row=0;row<rows;++row)counts[row]=row+3;cpuQwenSparseAttention(original);
        for(int degree=1;degree<=8;++degree)
        {
            const auto config=TensorParallelConfig::equalSplit(degree,24,2,10240,248320,
                std::nullopt,KVHeadCoveragePolicy::QueryInterval,grain);
            for(int rank=0;rank<degree;++rank)
            {
                const auto &a=config.forRank(rank);const int width=a.head_count*dimension;
                SCOPED_TRACE(::testing::Message()<<"degree="<<degree<<" rank="<<rank);
                test::ConsumerLocalCodecFixture local_keys(keys,config,rank),local_values(values,config,rank);
                ASSERT_EQ(local_keys.storage.size(),std::size_t(tokens*a.kv_head_count)*keys.head_bytes);
                ASSERT_EQ(local_values.storage.size(),std::size_t(tokens*a.kv_head_count)*values.head_bytes);
                ASSERT_EQ(local_keys.bank().token_stride_bytes,std::size_t(a.kv_head_count)*keys.head_bytes);
                ASSERT_EQ(local_values.bank().token_stride_bytes,std::size_t(a.kv_head_count)*values.head_bytes);
                for(int token=0;token<tokens;++token)
                {
                    EXPECT_EQ(std::memcmp(local_keys.storage.data()+std::size_t(token*a.kv_head_count)*keys.head_bytes,
                        keys.storage.data()+std::size_t(token*2+a.kv_head_start)*keys.head_bytes,std::size_t(a.kv_head_count)*keys.head_bytes),0);
                    EXPECT_EQ(std::memcmp(local_values.storage.data()+std::size_t(token*a.kv_head_count)*values.head_bytes,
                        values.storage.data()+std::size_t(token*2+a.kv_head_start)*values.head_bytes,std::size_t(a.kv_head_count)*values.head_bytes),0);
                }
                std::vector<float> local_query(rows*width),local_gate(local_query.size()),actual(local_query.size()+16,-923.25f),expected=actual;
                for(int row=0;row<rows;++row)
                {
                    std::copy_n(query.data()+row*full_width+a.head_start*dimension,width,local_query.data()+row*width);
                    std::copy_n(gate.data()+row*full_width+a.head_start*dimension,width,local_gate.data()+row*width);
                }
                std::vector<QwenSparseAttentionObservation> observations(rows*a.head_count);
                std::memset(observations.data(),0xa5,observations.size()*sizeof(observations[0]));
                auto local=original;local.query=local_query.data();local.gate=local_gate.data();local.output=actual.data();
                local.kv.keys=local_keys.bank();local.kv.values=local_values.bank();local.observations=observations.data();
                local.query_heads=a.head_count;local.query_head_start=a.head_start;
                local.kv_heads=a.kv_head_count;local.kv_head_start=a.kv_head_start;
                for(int history=0;history<20;++history)
                {
                    const int live=std::array{1,3,1,0,2}[std::size_t(history)%5];replay.live_rows=live;
                    for(int row=0;row<rows;++row)counts[row]=row<live?row+3:-987;
                    const auto before=std::vector<unsigned char>(reinterpret_cast<const unsigned char*>(observations.data()),
                        reinterpret_cast<const unsigned char*>(observations.data()+observations.size()));
                    for(int row=0;row<live;++row)std::copy_n(full.data()+row*full_width+a.head_start*dimension,width,expected.data()+row*width);
                    ASSERT_NO_THROW(cpuQwenSparseAttention(local));
                    EXPECT_EQ(std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float)),0)<<"history="<<history;
                    const auto inactive=std::size_t(live*a.head_count)*sizeof(observations[0]);
                    EXPECT_EQ(std::memcmp(reinterpret_cast<const unsigned char*>(observations.data())+inactive,before.data()+inactive,before.size()-inactive),0);
                    for(int row=0;row<live;++row)for(int head=0;head<a.head_count;++head)
                    {
                        const auto &traffic=observations[row*a.head_count+head];
                        EXPECT_EQ(traffic.key_elements,std::uint64_t(counts[row])*dimension);
                        EXPECT_EQ(traffic.value_elements,std::uint64_t(counts[row])*dimension);
                        EXPECT_EQ(traffic.selected_tokens,counts[row]);
                    }
                }
            }
        }
    }
}

/** @test Partial/empty CPU launches preserve inactive output and actual-read counters byte for byte. */
TEST(QwenSparseAttention, InactiveRowsPreserveOutputAndTrafficAcrossDirtyReplays)
{
    ThreadPolicy thread_policy;
    constexpr int rows=3,tokens=8,heads=24,width=heads*256;
    SparseFixture f(3,rows,tokens);
    omp_set_num_threads(1);
    cpuQwenSparseIndexer(f.p);
    const auto selectedCounts=f.count;
    test::NativeCodecFixture keys(TensorType::FP16,tokens),values(TensorType::FP16,tokens);
    std::vector<float> query(rows*width),gate(query.size()),baseline(query.size()),actual(query.size());
    for(std::size_t i=0;i<query.size();++i) {
        query[i]=float(int(i%127)-63)/64.0f;
        gate[i]=float(int(i%31)-15)/16.0f;
    }
    std::vector<QwenSparseAttentionObservation> observations(rows*heads);
    QwenSparseAttention p{.replay=&f.replay,.query=query.data(),
        .kv={.keys=keys.bank(),.values=values.bank(),.addressing=QwenSparseKVAddressing::FixedLogicalView,
             .logical_view={.logical_row_origin=6,.physical_row_capacity=tokens}},
        .selected=f.selected.data(),.selected_count=f.count.data(),.output=baseline.data(),
        .row_capacity=rows,.token_capacity=tokens};
    for(bool gated:{false,true}) {
        p.gate=gated ? gate.data() : nullptr;
        p.output=baseline.data();p.observations=nullptr;
        f.replay.live_rows=rows;std::copy(selectedCounts.begin(),selectedCounts.end(),f.count.begin());
        cpuQwenSparseAttention(p);
        for(int workers:{1,3}) {
            omp_set_num_threads(workers);
            std::fill(actual.begin(),actual.end(),-923.25f);
            std::memset(observations.data(),0xa5,observations.size()*sizeof(observations[0]));
            p.output=actual.data();p.observations=observations.data();
            // Partial first use proves poison preservation; growth followed by
            // shrink/empty replay proves previous live values are retained too.
            for(int live:{1,rows,1,0,2,0}) {
                SCOPED_TRACE(::testing::Message()<<"gated="<<gated<<" workers="<<workers<<" live="<<live);
                auto expected=actual;
                const auto inactive=std::vector<unsigned char>(
                    reinterpret_cast<const unsigned char *>(observations.data()),
                    reinterpret_cast<const unsigned char *>(observations.data()+observations.size()));
                std::copy_n(baseline.data(),live*width,expected.data());
                f.replay.live_rows=live;
                for(int row=0;row<rows;++row)f.count[row]=row<live ? selectedCounts[row] : -987;
                ASSERT_NO_THROW(cpuQwenSparseAttention(p));
                EXPECT_EQ(std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float)),0);
                const auto offset=std::size_t(live)*heads*sizeof(observations[0]);
                EXPECT_EQ(std::memcmp(reinterpret_cast<const unsigned char *>(observations.data())+offset,
                    inactive.data()+offset,inactive.size()-offset),0);
                for(int row=0;row<live;++row)for(int head=0;head<heads;++head) {
                    const auto &traffic=observations[row*heads+head];
                    EXPECT_EQ(traffic.key_elements,std::uint64_t(selectedCounts[row])*256);
                    EXPECT_EQ(traffic.value_elements,std::uint64_t(selectedCounts[row])*256);
                    EXPECT_EQ(traffic.selected_tokens,selectedCounts[row]);
                }
            }
        }
    }
}

TEST(QwenSparseAttention, EveryNativeCodecAndQ16BlockUsesCanonicalRingAndBasis)
{
    ThreadPolicy thread_policy;
    constexpr int tokens = 8;
    SparseFixture f(5, 2, tokens);
    cpuQwenSparseIndexer(f.p);
    std::vector<float> query(2 * 6144), actual(query.size()), expected(query.size());
    for (std::size_t i = 0; i < query.size(); ++i) query[i] = float(int(i % 127) - 63) / 64;
    const auto codecs = {TensorType::FP32, TensorType::FP16, TensorType::BF16, TensorType::Q8_1,
                         TensorType::Q16_1, TensorType::AQ8, TensorType::TQ4, TensorType::TQ8};
    for (auto key_codec : codecs)
    for (auto value_codec : codecs)
    {
        if (value_codec == TensorType::AQ8) continue;
        for (int block_size : {32, 64, 128})
        {
            if (block_size != 32 && key_codec != TensorType::Q16_1 && value_codec != TensorType::Q16_1) continue;
            test::NativeCodecFixture keys(key_codec, tokens, block_size), values(value_codec, tokens, block_size);
            QwenSparseAttention p{.replay = &f.replay, .query = query.data(),
                .kv = {.keys = keys.bank(), .values = values.bank(), .addressing = QwenSparseKVAddressing::FixedLogicalView,
                       .logical_view = {.logical_row_origin = 6, .physical_row_capacity = tokens}},
                .selected = f.selected.data(), .selected_count = f.count.data(), .output = actual.data(),
                .row_capacity = 2, .token_capacity = tokens};
            omp_set_num_threads(4);
            cpuQwenSparseAttention(p);
            std::vector<float> serial(actual.size());
            omp_set_num_threads(1);
            for (int row = 0; row < 2; ++row)
            {
                QwenSparseReplay state{5 + row, 1, 0};
                auto one = p;
                one.replay = &state; one.query = query.data() + row * 6144;
                one.selected = f.selected.data() + row * QwenSparseSelected;
                one.selected_count = f.count.data() + row; one.output = serial.data() + row * 6144; one.row_capacity = 1;
                cpuQwenSparseAttention(one);
            }
            ASSERT_EQ(std::memcmp(actual.data(), serial.data(), actual.size() * sizeof(float)), 0);
            p.kv.keys = keys.reference(true); p.kv.values = values.reference(); p.output = expected.data();
            cpuQwenSparseAttention(p);
            for (std::size_t i = 0; i < actual.size(); ++i) ASSERT_NEAR(actual[i], expected[i], 2e-5f);
            // Every installed native codec/block geometry obeys the same live
            // write extent; no inactive read-counter reset may erase a sibling.
            p.kv.keys=keys.bank();p.kv.values=values.bank();p.output=actual.data();
            std::vector<QwenSparseAttentionObservation> observations(2*24);
            std::memset(observations.data(),0xa5,observations.size()*sizeof(observations[0]));
            const auto poisoned=std::vector<unsigned char>(
                reinterpret_cast<const unsigned char *>(observations.data()),
                reinterpret_cast<const unsigned char *>(observations.data()+observations.size()));
            p.observations=observations.data();f.replay.live_rows=1;
            ASSERT_NO_THROW(cpuQwenSparseAttention(p));
            EXPECT_EQ(std::memcmp(actual.data(),serial.data(),actual.size()*sizeof(float)),0);
            constexpr auto inactiveOffset=24*sizeof(QwenSparseAttentionObservation);
            EXPECT_EQ(std::memcmp(reinterpret_cast<const unsigned char *>(observations.data())+inactiveOffset,
                poisoned.data()+inactiveOffset,inactiveOffset),0);
            for(int head=0;head<24;++head) {
                EXPECT_EQ(observations[head].key_elements,std::uint64_t(f.count[0])*256);
                EXPECT_EQ(observations[head].value_elements,std::uint64_t(f.count[0])*256);
                EXPECT_EQ(observations[head].selected_tokens,f.count[0]);
            }
            const auto beforeEmpty=std::vector<unsigned char>(
                reinterpret_cast<const unsigned char *>(observations.data()),
                reinterpret_cast<const unsigned char *>(observations.data()+observations.size()));
            f.replay.live_rows=0;
            ASSERT_NO_THROW(cpuQwenSparseAttention(p));
            EXPECT_EQ(std::memcmp(actual.data(),serial.data(),actual.size()*sizeof(float)),0);
            EXPECT_EQ(std::memcmp(observations.data(),beforeEmpty.data(),beforeEmpty.size()),0);
            f.replay.live_rows=2;
        }
    }
}
} // namespace
} // namespace llaminar2::qwen4exp

namespace llaminar2::qwen4exp
{
/** @test Actual CPU producer score bytes and selection are unchanged by each explicit candidate. */
TEST(QwenSparseAttention, BoundedCandidateFullIndexerKeepsScoreBytes)
{
    ThreadPolicy workers; omp_set_num_threads(1);
    for (auto policy : {QwenSparsePoolSelection::Bounded256_512,
                       QwenSparsePoolSelection::Bounded512_512,
                       QwenSparsePoolSelection::Bounded1024_1024})
        for (auto representation : {QwenSparseScalar::FP32, QwenSparseScalar::FP16, QwenSparseScalar::BF16})
        {
            SparseFixture installed(4093, 9, 4102), candidate(4093, 9, 4102);
            installed.p.representation = representation; candidate.p.representation = representation;
            candidate.p.pool_selection = policy;
            cpuQwenSparseIndexer(installed.p); cpuQwenSparseIndexer(candidate.p);
            EXPECT_EQ(std::memcmp(installed.scores.data(), candidate.scores.data(),
                installed.scores.size() * sizeof(float)), 0);
            EXPECT_EQ(installed.selected, candidate.selected); EXPECT_EQ(installed.count, candidate.count);
            EXPECT_EQ(std::memcmp(installed.prepared.data(), candidate.prepared.data(),
                installed.prepared.size() * sizeof(float)), 0);
            // Compact head0 is sufficient to witness that actual candidate
            // membership feeds the unchanged real CPU attention consumer.
            test::NativeCodecFixture keys(TensorType::FP16,4102),values(TensorType::FP16,4102);
            std::vector<float> query(256,0.125f),a(query.size()),b(query.size());
            QwenSparseReplay coreReplay=installed.replay;coreReplay.live_rows=1;
            QwenSparseAttention attention{.replay=&coreReplay,.query=query.data(),
                .kv={.keys=keys.bank(),.values=values.bank()},.selected=installed.selected.data(),
                .selected_count=installed.count.data(),.output=a.data(),.row_capacity=1,.token_capacity=4102,.query_heads=1,.kv_heads=1};
            ASSERT_NO_THROW(validateQwenSparseAttention(attention));
            ASSERT_LE(coreReplay.prefix_tokens+attention.row_capacity,attention.token_capacity);
            for(int live:{9,1,0,9}){
                installed.replay.live_rows=candidate.replay.live_rows=live;
                cpuQwenSparseIndexer(installed.p);cpuQwenSparseIndexer(candidate.p);
                const int firstVisible=coreReplay.prefix_tokens+1;
                const int firstCount=live?std::min(firstVisible/4,512)*4+firstVisible%4:0;
                ASSERT_EQ(installed.count[0],firstCount);ASSERT_EQ(candidate.count[0],firstCount);
                std::fill(a.begin(),a.end(),-77.f);std::fill(b.begin(),b.end(),-77.f);
                coreReplay.live_rows=std::min(live,1);attention.selected=installed.selected.data();attention.selected_count=installed.count.data();attention.output=a.data();
                cpuQwenSparseAttention(attention);
                attention.selected=candidate.selected.data();attention.selected_count=candidate.count.data();attention.output=b.data();
                cpuQwenSparseAttention(attention);
                EXPECT_EQ(std::memcmp(a.data(),b.data(),a.size()*sizeof(float)),0);
                if(!live){EXPECT_TRUE(std::all_of(a.begin(),a.end(),[](float value){return value==-77.f;}));
                    EXPECT_TRUE(std::all_of(b.begin(),b.end(),[](float value){return value==-77.f;}));}
            }
        }
}
} // namespace llaminar2::qwen4exp

namespace llaminar2::qwen4exp
{
/**
 * @test Per-row query admission preserves actual CPU indexer and attention results.
 *
 * Every replay retains its original frontier and physical row capacity. The
 * ungated producer receives every live input row; the gated producer receives
 * NaN query poison whenever ranking is unnecessary. Its prepared-query poison
 * must survive byte-for-byte, while keys, selections and native attention agree
 * with the ordinary producer. Reusing both fixtures catches stale large/empty
 * state without changing the invocation's arithmetic or observation policy.
 * This substantial native CPU sweep is opt-in through its explicit Integration
 * preflight registration and does not execute in the ordinary Unit suite.
 */
TEST(QwenSparseAttention, DISABLED_RankingOnlyQueryPreparationPreservesNativeResults)
{
    ThreadPolicy workers;omp_set_num_threads(3);
    constexpr int tokens=2080,width=256;
    for(const auto selection:{QwenSparsePoolSelection::Installed,QwenSparsePoolSelection::Bounded1024_1024})
    for(const auto representation:{QwenSparseScalar::FP32,QwenSparseScalar::FP16,QwenSparseScalar::BF16})
    {
        const auto codec=representation==QwenSparseScalar::FP32 ? TensorType::FP32 :
            representation==QwenSparseScalar::FP16 ? TensorType::FP16 : TensorType::BF16;
        test::NativeCodecFixture keys(codec,tokens),values(codec,tokens);
        for(const int rows:{1,3,16})
        {
            SCOPED_TRACE(::testing::Message()<<"representation="<<int(representation)<<" M="<<rows);
            SparseFixture ordinary(2052-rows,rows,tokens,17),gated(2052-rows,rows,tokens,17),serial(2050,1,tokens,17);
            ordinary.p.pool_selection=gated.p.pool_selection=serial.p.pool_selection=selection;
            serial.p.representation=representation;
            ordinary.p.representation=gated.p.representation=representation;
            ordinary.p.query_demand=QwenSparseQueryDemand::AllLive;
            gated.p.query_demand=QwenSparseQueryDemand::RankingOnly;
            const auto originalQuery=ordinary.query;
            std::vector<float> coreQuery(size_t(rows)*width),coreGate(coreQuery.size());
            std::vector<float> expected(coreQuery.size()),actual(coreQuery.size());
            for(size_t i=0;i<coreQuery.size();++i) {
                coreQuery[i]=float(int(i%29)-14)/32.f;coreGate[i]=float(int(i%17)-8)/16.f;
            }
            auto attentionFor=[&](SparseFixture &f,std::vector<float> &output) {
                return QwenSparseAttention{.replay=&f.replay,.query=coreQuery.data(),
                    .kv={.keys=keys.bank(),.values=values.bank()},.selected=f.selected.data(),
                    .selected_count=f.count.data(),.gate=coreGate.data(),.output=output.data(),
                    .row_capacity=rows,.token_capacity=tokens,.query_heads=1};
            };
            const int partial=std::min(rows,2);
            int iteration=0;
            for(const auto replay:std::array{QwenSparseReplay{2060,rows,17},
                    QwenSparseReplay{2051-rows,rows,17},QwenSparseReplay{2060-rows,rows,17},
                    QwenSparseReplay{3,std::min(rows,3),17},QwenSparseReplay{2060,0,17},
                    QwenSparseReplay{2050,rows,17},QwenSparseReplay{2051,1,17},QwenSparseReplay{0,0,17},
                    QwenSparseReplay{2051-partial,partial,17},QwenSparseReplay{2052-partial,partial,17},
                    QwenSparseReplay{2060,rows,17}})
            {
                SCOPED_TRACE(::testing::Message()<<"prefix="<<replay.prefix_tokens<<" live="<<replay.live_rows);
                const auto needed=[&](int row){return row<replay.live_rows&&(replay.prefix_tokens+row+1)/4>512;};
                const size_t liveWords=size_t(replay.live_rows)*512;
                const std::uint32_t preparedBits=0x7fc12000u+static_cast<unsigned>(iteration++);
                float preparedPoison;std::memcpy(&preparedPoison,&preparedBits,sizeof(preparedPoison));
                const float outputPoison=-8123.25f;
                const auto priorPools=gated.pools;
                const auto readonlyRaw=gated.raw,readonlyPartial=gated.partial;
                ordinary.replay=gated.replay=replay;
                std::fill(ordinary.query.begin(),ordinary.query.end(),NAN);
                std::copy_n(originalQuery.begin(),liveWords,ordinary.query.begin());
                std::fill(gated.query.begin(),gated.query.end(),NAN);
                for(int row=0;row<replay.live_rows;++row)if(needed(row))
                    std::copy_n(originalQuery.begin()+std::size_t(row)*512,512,gated.query.begin()+std::size_t(row)*512);
                const auto readonlyQuery=gated.query;
                for(auto *f:{&ordinary,&gated}) {
                    std::fill(f->prepared.begin(),f->prepared.end(),preparedPoison);
                    std::fill(f->scores.begin(),f->scores.end(),-1357.f);
                    std::fill(f->selected.begin(),f->selected.end(),-77);
                    std::fill(f->count.begin(),f->count.end(),-77);
                }
                ASSERT_NO_THROW(cpuQwenSparseIndexer(ordinary.p));
                ASSERT_NO_THROW(cpuQwenSparseIndexer(gated.p));
                EXPECT_EQ(ordinary.replay.prefix_tokens,replay.prefix_tokens);
                EXPECT_EQ(gated.replay.prefix_tokens,replay.prefix_tokens);
                EXPECT_EQ(ordinary.replay.live_rows,replay.live_rows);EXPECT_EQ(gated.replay.live_rows,replay.live_rows);
                EXPECT_TRUE(std::all_of(ordinary.prepared.begin(),ordinary.prepared.begin()+liveWords,
                    [](float value){return std::isfinite(value);}));
                for(int row=0;row<rows;++row) {
                    const auto offset=std::size_t(row)*512;
                    if(needed(row))EXPECT_EQ(std::memcmp(ordinary.prepared.data()+offset,gated.prepared.data()+offset,512*sizeof(float)),0);
                    else for(int d=0;d<512;++d)EXPECT_EQ(detail::floatBits(gated.prepared[offset+d]),preparedBits);
                }
                EXPECT_EQ(std::memcmp(ordinary.pools.data(),gated.pools.data(),ordinary.pools.size()*sizeof(float)),0);
                for(int block=0;block<gated.p.block_capacity;++block)
                    if(block<replay.prefix_tokens/4||block>=(replay.prefix_tokens+replay.live_rows)/4)
                        EXPECT_EQ(std::memcmp(gated.pools.data()+std::size_t(block)*128,
                            priorPools.data()+std::size_t(block)*128,128*sizeof(float)),0);
                EXPECT_EQ(std::memcmp(gated.query.data(),readonlyQuery.data(),readonlyQuery.size()*sizeof(float)),0);
                EXPECT_EQ(std::memcmp(gated.raw.data(),readonlyRaw.data(),readonlyRaw.size()*sizeof(float)),0);
                EXPECT_EQ(std::memcmp(gated.partial.data(),readonlyPartial.data(),readonlyPartial.size()*sizeof(float)),0);
                EXPECT_EQ(std::memcmp(ordinary.scores.data(),gated.scores.data(),ordinary.scores.size()*sizeof(float)),0);
                EXPECT_EQ(ordinary.selected,gated.selected);EXPECT_EQ(ordinary.count,gated.count);
                for(int row=0;row<rows;++row) {
                    const int visible=replay.prefix_tokens+row+1;
                    EXPECT_EQ(gated.count[row],row<replay.live_rows ? std::min(visible/4,512)*4+visible%4 : 0);
                }
                std::fill(expected.begin(),expected.end(),outputPoison);std::fill(actual.begin(),actual.end(),outputPoison);
                ASSERT_NO_THROW(cpuQwenSparseAttention(attentionFor(ordinary,expected)));
                ASSERT_NO_THROW(cpuQwenSparseAttention(attentionFor(gated,actual)));
                EXPECT_EQ(std::memcmp(expected.data(),actual.data(),expected.size()*sizeof(float)),0);
                EXPECT_TRUE(std::all_of(actual.begin()+size_t(replay.live_rows)*width,actual.end(),
                    [&](float value){return value==outputPoison;}));
                std::copy(priorPools.begin(),priorPools.end(),serial.pools.begin());
                std::copy(readonlyPartial.begin(),readonlyPartial.end(),serial.partial.begin());
                for(int row=0;row<replay.live_rows;++row) {
                    serial.replay={replay.prefix_tokens+row,1,replay.position_origin};
                    std::copy_n(originalQuery.begin()+std::size_t(row)*512,512,serial.query.begin());
                    std::copy_n(ordinary.raw.begin()+std::size_t(row)*128,128,serial.raw.begin());
                    std::fill(serial.selected.begin(),serial.selected.end(),-77);
                    std::fill(serial.count.begin(),serial.count.end(),-77);
                    ASSERT_NO_THROW(cpuQwenSparseIndexer(serial.p));
                    if(needed(row))EXPECT_EQ(std::memcmp(gated.prepared.data()+std::size_t(row)*512,serial.prepared.data(),512*sizeof(float)),0);
                    EXPECT_EQ(gated.count[row],serial.count[0]);
                    EXPECT_EQ(std::memcmp(gated.selected.data()+std::size_t(row)*QwenSparseSelected,
                        serial.selected.data(),QwenSparseSelected*sizeof(std::int32_t)),0);
                    ASSERT_NO_THROW(cpuQwenSparseCommitPartial({.replay=&serial.replay,.prior_partial=serial.partial.data(),
                        .raw_keys=serial.raw.data(),.acceptance=AcceptedRequestPrefixes::fixed(
                            DeviceRequestRowRanges::deviceCounted(1,1,&serial.replay.live_rows),1),
                        .partial_keys=serial.partial.data()}));
                }
                EXPECT_EQ(std::memcmp(gated.pools.data(),serial.pools.data(),gated.pools.size()*sizeof(float)),0);
                ASSERT_FALSE(::testing::Test::HasFailure());
            }
        }
    }
}
/** @test Explicit omission needs no query binding and preserves every required short-context byte. */
TEST(QwenSparseAttention, ProvenNoRankingPreservesRequiredStateWithoutQueryBanks)
{
    ThreadPolicy workers;
    omp_set_num_threads(1);
    for (const auto policy : {QwenSparsePoolSelection::Installed, QwenSparsePoolSelection::Bounded256_512,
                              QwenSparsePoolSelection::Bounded512_512, QwenSparsePoolSelection::Bounded1024_1024})
    for (const auto representation : {QwenSparseScalar::FP32, QwenSparseScalar::FP16, QwenSparseScalar::BF16})
    for (const int rows : {1,3,16})
    {
        SparseFixture full(3,rows,2080,17), omitted(3,rows,2080,17);
        std::vector<QwenSparseSelectionObservation> fullWork(rows), omittedWork(rows);
        for (auto *fixture : {&full,&omitted}) {
            fixture->p.pool_selection=policy;
            fixture->p.representation=representation;
        }
        if (policy != QwenSparsePoolSelection::Installed) {
            full.p.selection_observations=fullWork.data();
            omitted.p.selection_observations=omittedWork.data();
        }
        omitted.p.query_demand=QwenSparseQueryDemand::ProvenNoRanking;
        omitted.p.query=nullptr; omitted.p.query_norm=nullptr;
        omitted.p.prepared_query=nullptr; omitted.p.scores=nullptr;
        ASSERT_NO_THROW(validateQwenSparseIndexer(omitted.p));
        EXPECT_THROW((void)qwenSparseIndexerQueryWork(omitted.p),std::invalid_argument);
        for (const auto replay : {QwenSparseReplay{3,rows,17}, QwenSparseReplay{2051-rows,rows,17},
                                  QwenSparseReplay{2051,0,17}, QwenSparseReplay{2,std::min(rows,2),17},
                                  QwenSparseReplay{3,rows,17}})
        {
            SCOPED_TRACE(::testing::Message()<<"M="<<rows<<" prefix="<<replay.prefix_tokens
                <<" live="<<replay.live_rows<<" policy="<<int(policy)<<" repr="<<int(representation));
            full.replay=omitted.replay=replay;
            std::fill(full.selected.begin(),full.selected.end(),-91);
            std::fill(omitted.selected.begin(),omitted.selected.end(),-91);
            std::fill(full.count.begin(),full.count.end(),-91);
            std::fill(omitted.count.begin(),omitted.count.end(),-91);
            const auto query=omitted.query, prepared=omitted.prepared, scores=omitted.scores;
            const auto raw=omitted.raw, prior=omitted.partial;
            ASSERT_NO_THROW(cpuQwenSparseIndexer(full.p));
            ASSERT_NO_THROW(cpuQwenSparseIndexer(omitted.p));
            EXPECT_EQ(std::memcmp(full.pools.data(),omitted.pools.data(),full.pools.size()*sizeof(float)),0);
            EXPECT_EQ(full.selected,omitted.selected); EXPECT_EQ(full.count,omitted.count);
            EXPECT_EQ(std::memcmp(omitted.query.data(),query.data(),query.size()*sizeof(float)),0);
            EXPECT_EQ(std::memcmp(omitted.prepared.data(),prepared.data(),prepared.size()*sizeof(float)),0);
            EXPECT_EQ(std::memcmp(omitted.scores.data(),scores.data(),scores.size()*sizeof(float)),0);
            EXPECT_EQ(omitted.raw,raw); EXPECT_EQ(omitted.partial,prior);
            if (policy != QwenSparsePoolSelection::Installed)
                EXPECT_EQ(std::memcmp(fullWork.data(),omittedWork.data(),rows*sizeof(QwenSparseSelectionObservation)),0);
            // Acceptance owns the tail independently; omission cannot change any accepted prefix.
            for (int accepted=0;accepted<=replay.live_rows;++accepted) {
                std::copy(prior.begin(),prior.end(),full.partial.begin());
                std::copy(prior.begin(),prior.end(),omitted.partial.begin());
                for (auto *fixture : {&full,&omitted})
                    ASSERT_NO_THROW(cpuQwenSparseCommitPartial({.replay=&fixture->replay,
                        .prior_partial=fixture->partial.data(),.raw_keys=fixture->raw.data(),
                        .acceptance=AcceptedRequestPrefixes::fixed(
                            DeviceRequestRowRanges::deviceCounted(1,rows,&fixture->replay.live_rows),accepted),
                        .partial_keys=fixture->partial.data()}));
                EXPECT_EQ(full.partial,omitted.partial);
            }
            std::copy(prior.begin(),prior.end(),full.partial.begin());
                std::copy(prior.begin(),prior.end(),omitted.partial.begin());
            ASSERT_FALSE(::testing::Test::HasFailure());
        }
    }
}

/** @test All selector implementations reject a wrong retained short program before any write. */
TEST(QwenSparseAttention, ProvenNoRankingRejectsCrossingReplayBeforePublication)
{
    ThreadPolicy workers;omp_set_num_threads(1);
    for (const auto policy : {QwenSparsePoolSelection::Installed,QwenSparsePoolSelection::Bounded256_512,
                              QwenSparsePoolSelection::Bounded512_512,QwenSparsePoolSelection::Bounded1024_1024})
    {
        SparseFixture f(2051,1,2080);
        f.p.pool_selection=policy;f.p.query_demand=QwenSparseQueryDemand::ProvenNoRanking;
        f.p.query=nullptr;f.p.query_norm=nullptr;f.p.prepared_query=nullptr;f.p.scores=nullptr;
        const auto pools=f.pools;const auto selected=f.selected;const auto count=f.count;
        EXPECT_THROW(cpuQwenSparseIndexer(f.p),std::invalid_argument);
        EXPECT_THROW(cpuQwenSparseSelectPools(f.p),std::invalid_argument);
        EXPECT_EQ(f.pools,pools);EXPECT_EQ(f.selected,selected);EXPECT_EQ(f.count,count);
        f.p.query_demand=static_cast<QwenSparseQueryDemand>(255);
        EXPECT_THROW(validateQwenSparseSelection(f.p),std::invalid_argument);
    }
}

/**
 * @test Formally proven IEEE-754 running-anchor skips and contractive-gate joint rounding-cell
 * certificates (`BF16`, `FP16`, and `SingleQ8` 32-coord dual scale+code certificate), including
 * every formally refuted adversarial boundary witness (`-9.7042`, `257/256 ± 2^-28`, `3/2 ± 2^-28`).
 */
TEST(QwenSparseAttention, RunningAnchorAndContractiveGateRoundingCertificates)
{
    using namespace detail;
    // 1. Running-anchor IEEE-754 thresholds + negative witness (-9.7042 -> 0x0400 minimum normal!).
    EXPECT_EQ(classifyRunningAnchorTileSkip(-9.7042f, 0.0f, 1.0f, 64, RunningAnchorFP16Mode::PostRoundFTZ),
              RunningAnchorTileSkip::None);
    EXPECT_EQ(encodeHalf(std::exp(-9.7042f)), 0x0400u);
    EXPECT_EQ(classifyRunningAnchorTileSkip(-9.71f, 0.0f, 1.0f, 64, RunningAnchorFP16Mode::PostRoundFTZ),
              RunningAnchorTileSkip::SkipPV);
    EXPECT_EQ(classifyRunningAnchorTileSkip(-17.33f, 0.0f, 1.0f, 64, RunningAnchorFP16Mode::GradualUnscaled),
              RunningAnchorTileSkip::SkipPV);
    EXPECT_EQ(encodeHalf(std::exp(-17.33f)), 0x0000u);
    EXPECT_EQ(classifyRunningAnchorTileSkip(-12.48f, 0.0f, 1.0f, 64, RunningAnchorFP16Mode::GradualClassic2m7),
              RunningAnchorTileSkip::SkipPV);
    EXPECT_EQ(encodeHalf(0.0078125f * std::exp(-12.48f)), 0x0000u);
    EXPECT_EQ(classifyRunningAnchorTileSkip(-21.5f, 0.0f, 1.0f, 64, RunningAnchorFP16Mode::GradualUnscaled),
              RunningAnchorTileSkip::SkipFull);
    // Rejects invalid L < 1.0f or tileTokens > 64 or nonfinite inputs.
    EXPECT_EQ(classifyRunningAnchorTileSkip(-30.0f, 0.0f, 0.5f, 64, RunningAnchorFP16Mode::GradualUnscaled),
              RunningAnchorTileSkip::None);
    EXPECT_EQ(classifyRunningAnchorTileSkip(-30.0f, 0.0f, 1.0f, 65, RunningAnchorFP16Mode::GradualUnscaled),
              RunningAnchorTileSkip::None);

    // 2. Refuted BF16 boundary witness: 257/256 sits on the exact BF16 midpoint (margin == 0),
    //    and adjacent FP32 values (257/256 +/- 2^-23) split across BF16 words 0x3f80 vs 0x3f81!
    const float bfMid = 257.0f / 256.0f;
    const float bfMidMinus = std::nextafterf(bfMid, 0.0f);
    const float bfMidPlus  = std::nextafterf(bfMid, 2.0f);
    EXPECT_EQ(openCellMarginBF16(bfMid), 0.0);
    EXPECT_NE(encodeBF16(bfMidMinus), encodeBF16(bfMidPlus));
    EXPECT_LE(openCellMarginBF16(bfMidMinus), std::ldexp(1.0, -22));

    // 3. Refuted unit-scale SingleQ8 boundary witness: 3/2 +/- 2^-22 crosses code 1 -> 2,
    //    AND scale-word shift when amax perturbation exceeds 0.5 ULP of amax*(1/127) rejects!
    {
        float x[32]{};
        float delta[32]{};
        x[0] = 127.0f; // fixes scale = 127 * (1/127) = 1.0f
        x[1] = std::nextafterf(1.5f, 0.0f);
        delta[1] = 1.0e-5f; // crosses 1.5!
        EXPECT_FALSE(certifySingleQ8Group32(x, delta));
        // Interior coordinate 1.25f with perturbation 1e-5 (>> FP32 half-ULP) MUST certify!
        x[1] = 1.25f;
        delta[1] = 1.0e-5f;
        EXPECT_TRUE(certifySingleQ8Group32(x, delta));
        // Perturbing amax enough to change the 32-bit scale word MUST fail Certificate 1!
        delta[0] = 1.0e-4f;
        EXPECT_FALSE(certifySingleQ8Group32(x, delta));
    }

    // 4. Multi-tile contractive-gate joint omission replay across BF16, FP16, and SingleQ8 (0 diff bits!).
    // 1 hot retained tile (Z_R = 64.0) + 3 cold omitted tiles (gaps -10, -12, -14, n=64 each, |V|<=2).
    const double zR = 64.0;
    const double wOmit = 64.0 * (std::exp(-10.0) + std::exp(-12.0) + std::exp(-14.0));
    float yRetained[32]{}, gate[32]{}, gatedRetained[32]{}, gatedFull[32]{}, radii[32]{};
    std::uint32_t rng = 0x2468ace1u;
    for (int d = 0; d < 32; ++d)
    {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        const double yr = (double(int(rng & 255u) - 128) / 64.0);
        const double vOmit = (double(int((rng >> 8) & 255u) - 128) / 128.0);
        const double g = (double(int((rng >> 16) & 255u) - 128) / 32.0); // gate in [-4, 4]
        const double sig = 1.0 / (1.0 + std::exp(-g));
        const double yFull = (zR * yr + wOmit * vOmit) / (zR + wOmit);
        yRetained[d] = static_cast<float>(yr);
        gate[d] = static_cast<float>(g);
        gatedRetained[d] = static_cast<float>(sig * yr);
        gatedFull[d] = static_cast<float>(sig * yFull);
        const double mDev = std::fabs(yr) + 1.0; // |V_omit| <= 1.0
        radii[d] = static_cast<float>(gatedMultiTileOmissionRadius(g, zR, wOmit, mDev) * (1.0 + 1e-6) + 1e-7);
    }
    // Verify BF16 & FP16 open-cell certificates match bit-for-bit whenever certified.
    int bfCert = 0, fp16Cert = 0;
    for (int d = 0; d < 32; ++d)
    {
        if (static_cast<double>(radii[d]) < openCellMarginBF16(gatedRetained[d]))
        {
            ++bfCert;
            EXPECT_EQ(encodeBF16(gatedRetained[d]), encodeBF16(gatedFull[d]));
        }
        if (static_cast<double>(radii[d]) < openCellMarginFP16(gatedRetained[d]))
        {
            ++fp16Cert;
            EXPECT_EQ(encodeHalf(gatedRetained[d]), encodeHalf(gatedFull[d]));
        }
    }
    EXPECT_GT(bfCert, 20);
    EXPECT_GT(fp16Cert, 15);

    // SingleQ8 32-coord dual certificate on a group where scale is anchored (amax = 2.0f, delta_amax small -> 0 diff bits!).
    float q8Ret[32]{}, q8Full[32]{}, q8Delta[32]{};
    const double wSmall = 64.0 * std::exp(-18.0);
    for (int d = 0; d < 32; ++d)
    {
        const double yr = (d == 0) ? 2.0 : (0.125 * double((d % 15) - 7));
        const double vOmit = (d & 1) ? 0.5 : -0.5;
        const double g = (d == 0) ? 0.0 : -1.0; // sigma(0)=0.5, sigma(-1)=0.2689
        const double sig = 1.0 / (1.0 + std::exp(-g));
        const double yFull = (zR * yr + wSmall * vOmit) / (zR + wSmall);
        q8Ret[d] = static_cast<float>(sig * yr);
        q8Full[d] = static_cast<float>(sig * yFull);
        q8Delta[d] = static_cast<float>(gatedMultiTileOmissionRadius(g, zR, wSmall, std::fabs(yr) + 0.5) * 1.01 + 1e-10);
    }
    ASSERT_TRUE(certifySingleQ8Group32(q8Ret, q8Delta));
    auto encodeQ8 = [](const float v[32], std::uint32_t &scaleBits, std::array<std::int8_t, 32> &codes) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
        scaleBits = floatBits(amax * (1.0f / 127.0f));
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        for (int i = 0; i < 32; ++i)
            codes[i] = static_cast<std::int8_t>(std::clamp(int(std::rintf(v[i] * inv)), -127, 127));
    };
    std::uint32_t sRet = 0, sFull = 0;
    std::array<std::int8_t, 32> cRet{}, cFull{};
    encodeQ8(q8Ret, sRet, cRet);
    encodeQ8(q8Full, sFull, cFull);
    EXPECT_EQ(sRet, sFull); // Exact 32-bit FP32 scale word match!
    EXPECT_EQ(cRet, cFull); // Exact all-32 int8 codes match!
}

/**
 * @test Straddling chunks across v=2051 skip dead R=max(0,2051-p) index-Q rows on CPU
 * while preserving mandatory K preparation and bit-exact selected IDs & pooled keys.
 */
TEST(QwenSparseAttention, DeadVLe2051StraddlingChunkRankingOnlyParity)
{
    ThreadPolicy workers;
    omp_set_num_threads(4);
    constexpr int rows = 64, tokens = 2560;
    for (const int prefix : {2048, 2049, 2050, 2051, 2052})
    {
        SCOPED_TRACE(::testing::Message() << "prefix=" << prefix);
        SparseFixture allLive(prefix, rows, tokens, 13);
        SparseFixture rankingOnly(prefix, rows, tokens, 13);
        allLive.p.query_demand = QwenSparseQueryDemand::AllLive;
        rankingOnly.p.query_demand = QwenSparseQueryDemand::RankingOnly;
        allLive.p.pool_selection = rankingOnly.p.pool_selection = QwenSparsePoolSelection::Bounded512_512;

        const int deadRows = std::max(0, std::min(rows, QwenSparseFirstRankingLogicalRow - prefix));
        const std::uint32_t poisonBits = 0x7fc44000u + static_cast<unsigned>(prefix);
        float poison{};
        std::memcpy(&poison, &poisonBits, sizeof(poison));
        for (int r = 0; r < deadRows; ++r)
            std::fill_n(rankingOnly.query.data() + std::size_t(r) * 512, 512, std::numeric_limits<float>::quiet_NaN());
        std::fill(rankingOnly.prepared.begin(), rankingOnly.prepared.end(), poison);

        ASSERT_NO_THROW(cpuQwenSparseIndexer(allLive.p));
        ASSERT_NO_THROW(cpuQwenSparseIndexer(rankingOnly.p));

        for (int r = 0; r < deadRows; ++r)
            for (int d = 0; d < 512; ++d)
                ASSERT_EQ(detail::floatBits(rankingOnly.prepared[std::size_t(r) * 512 + d]), poisonBits)
                    << "Dead row " << r << " touched at prefix=" << prefix;
        for (int r = deadRows; r < rows; ++r)
            ASSERT_EQ(std::memcmp(allLive.prepared.data() + std::size_t(r) * 512,
                                  rankingOnly.prepared.data() + std::size_t(r) * 512, 512 * sizeof(float)), 0);
        ASSERT_EQ(std::memcmp(allLive.pools.data(), rankingOnly.pools.data(), allLive.pools.size() * sizeof(float)), 0);
        ASSERT_EQ(allLive.selected, rankingOnly.selected);
        ASSERT_EQ(allLive.count, rankingOnly.count);
    }
}

/**
 * @test CPU explicit Q16_1 randomized Hadamard rotation exactness witness (seed=42, D=256).
 * @details Reproduces the Track 5 basis-mismatch witness (q = 16 e_19, k_0 = +q, k_1 = -q,
 * v_0 = +4 e_67, v_1 = -4 e_67, gate = 0.75f). Previously CPU QSA treated only TQ4/TQ8 as
 * rotated, causing a 17.0 logit error and 0.0625 cosine when KVCacheAppendStage rotated Q16_1
 * K/V via ActivationRotation(256, 256, 42). With symmetric query rotation before Q.K and
 * inverse value rotation before the coordinatewise sigmoid gate, BOTH rotated and unrotated
 * Q16_1 match the exact analytic FP32 output with 0.0 error and 1.0000 cosine, and unsupported
 * codecs/dimensions/GPU partials fail hard before execution.
 */
TEST(QwenSparseAttention, Q16RotationBasisSymmetricExactnessSeed42Witness)
{
    ThreadPolicy workers;
    omp_set_num_threads(2);
    const ActivationRotation rot(256, 256, 42);
    constexpr int blockSize = 32;
    constexpr std::size_t blocksPerHead = 256 / blockSize;
    constexpr std::size_t blockBytes = 8 + 2 * blockSize;
    constexpr std::size_t headBytes = blocksPerHead * blockBytes;

    auto packQ16 = [&](const float src[256], unsigned char *dst) {
        for (int b = 0; b < 256 / blockSize; ++b)
        {
            float amax = 0.0f;
            for (int i = 0; i < blockSize; ++i)
                amax = std::max(amax, std::fabs(src[b * blockSize + i]));
            // Exact binary scale when amax is a power of 2 or 0 -> zero quantization error on witness!
            const float d = amax > 0.0f ? (amax / 1024.0f) : 0.0f;
            const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
            auto *blk = dst + std::size_t(b) * blockBytes;
            float sum = 0.0f;
            auto *qs = reinterpret_cast<std::int16_t *>(blk + 8);
            for (int i = 0; i < blockSize; ++i)
            {
                const int q = static_cast<int>(std::lround(src[b * blockSize + i] * inv));
                qs[i] = static_cast<std::int16_t>(std::clamp(q, -32767, 32767));
                sum += static_cast<float>(qs[i]) * d;
            }
            std::memcpy(blk, &d, sizeof(float));
            std::memcpy(blk + 4, &sum, sizeof(float));
        }
    };

    std::array<float, 256> q{}, k0{}, k1{}, v0{}, v1{};
    q[19] = 16.0f;
    k0[19] = 16.0f;  k1[19] = -16.0f;
    v0[67] = 4.0f;   v1[67] = -4.0f;

    // Exact analytic FP32 output: logit_0 = +16, logit_1 = -16, gate = sigma(0.75)
    const double p0 = 1.0 / (1.0 + std::exp(-32.0));
    const double p1 = 1.0 - p0;
    const double sig = 1.0 / (1.0 + std::exp(-0.75));
    std::array<float, 256> expected{};
    expected[67] = static_cast<float>((p0 * 4.0 + p1 * (-4.0)) * sig);

    auto runCase = [&](bool rotated) -> std::vector<float> {
        std::vector<unsigned char> kStorage(2 * headBytes, 0), vStorage(2 * headBytes, 0);
        auto k0w = k0, k1w = k1, v0w = v0, v1w = v1;
        if (rotated)
        {
            rot.rotate_inplace(k0w.data(), 256);
            rot.rotate_inplace(k1w.data(), 256);
            rot.rotate_inplace(v0w.data(), 256);
            rot.rotate_inplace(v1w.data(), 256);
        }
        packQ16(k0w.data(), kStorage.data());
        packQ16(k1w.data(), kStorage.data() + headBytes);
        packQ16(v0w.data(), vStorage.data());
        packQ16(v1w.data(), vStorage.data() + headBytes);

        QwenSparseReplay replay{1, 1, 0};
        std::vector<std::int32_t> selected(QwenSparseSelected, 0);
        selected[0] = 0; selected[1] = 1;
        std::int32_t count = 2;
        std::vector<float> query(12 * 256, 0.0f), gate(12 * 256, 0.75f), output(12 * 256, -99.0f);
        for (int h = 0; h < 12; ++h)
            std::copy_n(q.data(), 256, query.data() + std::size_t(h) * 256);

        QwenSparseNativeBank kBank{kStorage.data(), headBytes, headBytes, TensorType::Q16_1, blockSize};
        QwenSparseNativeBank vBank{vStorage.data(), headBytes, headBytes, TensorType::Q16_1, blockSize};
        QwenSparseAttention attn{
            .replay = &replay, .query = query.data(),
            .kv = {.keys = kBank, .values = vBank},
            .selected = selected.data(), .selected_count = &count,
            .gate = gate.data(), .output = output.data(),
            .row_capacity = 1, .token_capacity = 2,
            .query_heads = 12, .kv_heads = 1,
            .kv_rotation = rotated ? &rot : nullptr
        };
        cpuQwenSparseAttention(attn);
        return output;
    };

    for (const bool rotated : {false, true})
    {
        SCOPED_TRACE(rotated ? "rotated_q16_1" : "unrotated_q16_1");
        const auto out = runCase(rotated);
        for (int h = 0; h < 12; ++h)
        {
            double maxErr = 0.0, dot = 0.0, nOut = 0.0, nExp = 0.0;
            for (int d = 0; d < 256; ++d)
            {
                const double a = out[std::size_t(h) * 256 + d];
                const double e = expected[d];
                maxErr = std::max(maxErr, std::fabs(a - e));
                dot += a * e;
                nOut += a * a;
                nExp += e * e;
            }
            const double cosine = dot / (std::sqrt(nOut) * std::sqrt(nExp));
            EXPECT_LT(maxErr, 1.0e-5) << "head=" << h;
            EXPECT_GT(cosine, 0.999999) << "head=" << h;
        }
    }

    // Hard-rejection checks: non-Q16_1 codec, wrong block dim, and GPU partials MUST throw!
    {
        QwenSparseReplay replay{1, 1, 0};
        std::vector<std::int32_t> selected(QwenSparseSelected, 0);
        selected[0] = 0; selected[1] = 1;
        std::int32_t count = 2;
        std::vector<float> query(256, 0.0f), out(256, 0.0f);
        test::NativeCodecFixture fp16(TensorType::FP16, 4);
        QwenSparseAttention badCodec{
            .replay = &replay, .query = query.data(),
            .kv = {.keys = fp16.bank(), .values = fp16.bank()},
            .selected = selected.data(), .selected_count = &count,
            .output = out.data(), .row_capacity = 1, .token_capacity = 4,
            .query_heads = 1, .kv_heads = 1, .kv_rotation = &rot
        };
        EXPECT_THROW(cpuQwenSparseAttention(badCodec), std::invalid_argument);

        test::NativeCodecFixture q16(TensorType::Q16_1, 4);
        const ActivationRotation wrongDim(256, 128, 42);
        QwenSparseAttention badDim{
            .replay = &replay, .query = query.data(),
            .kv = {.keys = q16.bank(), .values = q16.bank()},
            .selected = selected.data(), .selected_count = &count,
            .output = out.data(), .row_capacity = 1, .token_capacity = 4,
            .query_heads = 1, .kv_heads = 1, .kv_rotation = &wrongDim
        };
        EXPECT_THROW(cpuQwenSparseAttention(badDim), std::invalid_argument);

        QwenSparseAttentionPartial fakePartial{};
        QwenSparseAttention gpuRejected = badDim;
        gpuRejected.kv_rotation = &rot;
        gpuRejected.gpu_partials = &fakePartial;
        EXPECT_THROW(validateQwenSparseAttention(gpuRejected), std::invalid_argument);
    }
}

/**
 * @test M=1 CPU OpenMP pool sharding is 0/0 bit-exact across P in {1, 2, 3, 4, 8, 16}.
 * @details Covers cutoff ties (including the exact 0x3fb504f7/0x3fb504f8 * 0x3db504f3
 * tie witness), odd P, empty shards (blocks=513 with P=16), dirty padded capacity
 * (row_capacity=4, live_rows=1), all representations (FP32/FP16/BF16), standalone
 * cpuQwenSparseIndexer/cpuQwenSparseSelectPools, and retained OpenMP teams via
 * createCPUQwenSparseAttentionKernels()->indexer(...).
 */
TEST(QwenSparseAttention, CPUIndexerM1OpenMPPoolShardingBitExactAcrossWorkers)
{
    ThreadPolicy restoreWorkers;
    auto kernels = createCPUQwenSparseAttentionKernels();

    // 1. Full indexer sweep across representations, prefix lengths (513 blocks = empty shards, 1024 blocks),
    //    row_capacity=1 and padded row_capacity=4 with live_rows=1, standalone and inside retained team!
    for (const auto repr : {QwenSparseScalar::FP32, QwenSparseScalar::FP16, QwenSparseScalar::BF16})
    {
        for (const int prefix : {2052, 4101}) // blocks = 513 (empty shards for P=16) and 1025
        {
            for (const int rowCap : {1, 4})
            {
                SCOPED_TRACE(::testing::Message() << "repr=" << int(repr) << " prefix=" << prefix << " cap=" << rowCap);
                const int tokenCap = prefix + rowCap + 16;
                SparseFixture ref(prefix, rowCap, tokenCap, 11);
                ref.replay = {prefix, 1, 11};
                ref.p.representation = repr;
                std::fill(ref.scores.begin(), ref.scores.end(), -99.0f);
                std::fill(ref.selected.begin(), ref.selected.end(), -77);
                std::fill(ref.count.begin(), ref.count.end(), -88);
                omp_set_num_threads(1);
                cpuQwenSparseIndexer(ref.p);

                // Also compute attention output on P=1 reference for end-to-end 0-diff-bit check!
                test::NativeCodecFixture kvRef(TensorType::FP16, tokenCap);
                std::vector<float> qCore(std::size_t(rowCap) * 256, 0.125f), outRef(std::size_t(rowCap) * 256, -5.0f);
                QwenSparseAttention attnRef{
                    .replay = &ref.replay, .query = qCore.data(),
                    .kv = {.keys = kvRef.bank(), .values = kvRef.bank()},
                    .selected = ref.selected.data(), .selected_count = ref.count.data(),
                    .output = outRef.data(), .row_capacity = rowCap, .token_capacity = tokenCap,
                    .query_heads = 1, .kv_heads = 1
                };
                cpuQwenSparseAttention(attnRef);

                for (const int P : {2, 3, 4, 8, 16})
                {
                    for (const bool inTeam : {false, true})
                    {
                        SCOPED_TRACE(::testing::Message() << "P=" << P << " inTeam=" << inTeam);
                        SparseFixture got(prefix, rowCap, tokenCap, 11);
                        got.replay = {prefix, 1, 11};
                        got.p.representation = repr;
                        std::fill(got.scores.begin(), got.scores.end(), -123.0f);
                        std::fill(got.selected.begin(), got.selected.end(), -77);
                        std::fill(got.count.begin(), got.count.end(), -88);
                        omp_set_num_threads(P);
                        if (inTeam)
                        {
                            #pragma omp parallel num_threads(P)
                            {
                                kernels->indexer(got.p, nullptr);
                            }
                        }
                        else
                        {
                            cpuQwenSparseIndexer(got.p);
                        }
                        ASSERT_EQ(got.count, ref.count);
                        ASSERT_EQ(got.selected, ref.selected);
                        const int blocks = (prefix + 1) / QwenSparsePool;
                        ASSERT_EQ(std::memcmp(got.scores.data(), ref.scores.data(), std::size_t(blocks) * sizeof(float)), 0);
                        ASSERT_EQ(std::memcmp(got.pools.data(), ref.pools.data(), ref.pools.size() * sizeof(float)), 0);

                        std::vector<float> outGot(std::size_t(rowCap) * 256, -9.0f);
                        QwenSparseAttention attnGot = attnRef;
                        attnGot.replay = &got.replay;
                        attnGot.selected = got.selected.data();
                        attnGot.selected_count = got.count.data();
                        attnGot.output = outGot.data();
                        cpuQwenSparseAttention(attnGot);
                        ASSERT_EQ(std::memcmp(outGot.data(), outRef.data(), 256 * sizeof(float)), 0);
                    }
                }
            }
        }
    }

    // 2. Adversarial cutoff-tie witness on cpuQwenSparseSelectPools:
    //    Includes 0x3fb504f7 * 0x3db504f3 == 0x3fb504f8 * 0x3db504f3 exact tie cluster across shards!
    {
        constexpr int blocks = 2048, prefix = blocks * 4 + 2, tokenCap = prefix + 8;
        constexpr int blockCap = (tokenCap + 3) / 4;
        const float tieA = detail::bitsFloat(0x3fb504f7u) * detail::bitsFloat(0x3db504f3u);
        const float tieB = detail::bitsFloat(0x3fb504f8u) * detail::bitsFloat(0x3db504f3u);
        ASSERT_EQ(detail::floatBits(tieA), detail::floatBits(tieB)); // Confirmed tie witness!
        std::vector<float> scores(blockCap, 0.0f);
        for (int b = 0; b < blocks; ++b)
        {
            if (b % 7 == 0) scores[b] = tieA + 1.0f;       // ~293 strict winners
            else if (b % 2 == 0) scores[b] = tieA;         // ~877 tied at cutoff (tieA == tieB)
            else scores[b] = tieB;                         // interleaved exact tie across shards
        }
        QwenSparseReplay replay{prefix, 1, 0};
        std::vector<std::int32_t> selRef(QwenSparseSelected, -77), cntRef(1, -1);
        QwenSparseIndexer pRef{};
        pRef.replay = &replay; pRef.scores = scores.data();
        pRef.selected = selRef.data(); pRef.selected_count = cntRef.data();
        pRef.row_capacity = 1; pRef.token_capacity = tokenCap; pRef.block_capacity = blockCap;
        omp_set_num_threads(1);
        cpuQwenSparseSelectPools(pRef);

        for (const int P : {2, 3, 4, 8, 16})
        {
            std::vector<std::int32_t> selGot(QwenSparseSelected, -77), cntGot(1, -1);
            QwenSparseIndexer pGot = pRef;
            pGot.selected = selGot.data(); pGot.selected_count = cntGot.data();
            omp_set_num_threads(P);
            cpuQwenSparseSelectPools(pGot);
            ASSERT_EQ(cntGot, cntRef) << "P=" << P;
            ASSERT_EQ(selGot, selRef) << "P=" << P;
        }
    }
}

/** @test Release CPU M=1 64K indexer OpenMP pool-sharding scaling benchmark (P = 1, 2, 4, 8, 16). */
TEST(QwenSparseAttention, DISABLED_CPUIndexerM1Scaling64KPerf)
{
    ThreadPolicy restoreWorkers;
    auto kernels = createCPUQwenSparseAttentionKernels();
    constexpr int prefix = 65535, tokenCap = 65536;
    SparseFixture f(prefix, 1, tokenCap, 0);
    f.replay = {prefix, 1, 0};
    f.p.representation = QwenSparseScalar::FP32;
    f.p.pool_selection = QwenSparsePoolSelection::Installed;

    double baseUs = 0.0;
    for (const int P : {1, 2, 4, 8, 16})
    {
        omp_set_num_threads(P);
        // Warm up inside retained team (mirrors production CPU decode).
        #pragma omp parallel num_threads(P)
        {
            for (int w = 0; w < 5; ++w) kernels->indexer(f.p, nullptr);
        }
        constexpr int iters = 30;
        const auto t0 = std::chrono::steady_clock::now();
        #pragma omp parallel num_threads(P)
        {
            for (int it = 0; it < iters; ++it) kernels->indexer(f.p, nullptr);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
        if (P == 1) baseUs = us;
        std::printf("[CPU-Indexer-M1-64K] P=%2d: %.2f us (%.2fx vs P=1)\n", P, us, baseUs / us);
    }
}

/**
 * @test Multi-row shared-pool CPU QSA indexer (`M in {2, 4, 8, 12, 16}`) is 0/0 bit-exact
 *       across worker counts `P in {1, 3, 4, 8, 28}` and matches serial M=1 row replay.
 * @details Covers the 2051 ranking boundary straddle (`prefix=2044, live_rows=12`), long-context
 *          grouped decode (`prefix=4100, live_rows=8/16`), padded dirty `row_capacity > live_rows`,
 *          all representations (FP32/FP16/BF16), and multi-row cutoff ties under O(B) DeepSelect.
 */
TEST(QwenSparseAttention, CPUIndexerMultiRowSharedPoolBitExactAcrossWorkers)
{
    ThreadPolicy restoreWorkers;
    auto kernels = createCPUQwenSparseAttentionKernels();

    struct Case { int prefix; int liveRows; int rowCap; QwenSparseScalar repr; };
    const std::vector<Case> cases = {
        {2044, 12, 16, QwenSparseScalar::FP32}, // straddles 2051 boundary (rows 0..6 non-ranking, 7..11 ranking)
        {4100, 4, 8, QwenSparseScalar::FP16},   // grouped MTP M=4 with dirty padding
        {4100, 8, 8, QwenSparseScalar::BF16},   // grouped MTP f7 (M=8)
        {4101, 16, 16, QwenSparseScalar::FP32}, // grouped MTP f15 (M=16) with nonzero tail
    };

    for (const auto &c : cases)
    {
        SCOPED_TRACE(::testing::Message() << "prefix=" << c.prefix << " live=" << c.liveRows
                                          << " cap=" << c.rowCap << " repr=" << int(c.repr));
        const int tokenCap = c.prefix + c.rowCap + 16;
        SparseFixture ref(c.prefix, c.rowCap, tokenCap, 17);
        ref.replay = {c.prefix, c.liveRows, 17};
        ref.p.representation = c.repr;
        std::fill(ref.scores.begin(), ref.scores.end(), -99.0f);
        std::fill(ref.selected.begin(), ref.selected.end(), -77);
        std::fill(ref.count.begin(), ref.count.end(), -88);
        omp_set_num_threads(1);
        cpuQwenSparseIndexer(ref.p);

        for (const int P : {3, 4, 8, 28})
        {
            // Standalone multi-row call
            SparseFixture got(c.prefix, c.rowCap, tokenCap, 17);
            got.replay = ref.replay;
            got.p.representation = c.repr;
            std::fill(got.scores.begin(), got.scores.end(), -55.0f);
            std::fill(got.selected.begin(), got.selected.end(), -44);
            std::fill(got.count.begin(), got.count.end(), -33);
            omp_set_num_threads(P);
            cpuQwenSparseIndexer(got.p);

            ASSERT_EQ(got.count, ref.count) << "standalone P=" << P;
            for (int r = 0; r < c.liveRows; ++r)
            {
                const int blocks = (c.prefix + r + 1) / QwenSparsePool;
                if (blocks > QwenSparseBlocks)
                {
                    const auto off = std::size_t(r) * std::size_t(ref.p.block_capacity);
                    ASSERT_EQ(std::memcmp(got.scores.data() + off, ref.scores.data() + off,
                                          std::size_t(blocks) * sizeof(float)), 0)
                        << "scores mismatch standalone row=" << r << " P=" << P;
                }
                const auto selOff = std::size_t(r) * QwenSparseSelected;
                ASSERT_EQ(std::memcmp(got.selected.data() + selOff, ref.selected.data() + selOff,
                                      std::size_t(ref.count[r]) * sizeof(std::int32_t)), 0)
                    << "selected mismatch standalone row=" << r << " P=" << P;
            }

            // Inside retained OpenMP team via IQwenSparseAttentionKernels::indexer
            SparseFixture team(c.prefix, c.rowCap, tokenCap, 17);
            team.replay = ref.replay;
            team.p.representation = c.repr;
            std::fill(team.scores.begin(), team.scores.end(), -22.0f);
            std::fill(team.selected.begin(), team.selected.end(), -11);
            std::fill(team.count.begin(), team.count.end(), -66);
            OMP_LAYER_PARALLEL({ kernels->indexer(team.p, nullptr); });
            ASSERT_EQ(team.count, ref.count) << "retained team P=" << P;
            for (int r = 0; r < c.liveRows; ++r)
            {
                const int blocks = (c.prefix + r + 1) / QwenSparsePool;
                if (blocks > QwenSparseBlocks)
                {
                    const auto off = std::size_t(r) * std::size_t(ref.p.block_capacity);
                    ASSERT_EQ(std::memcmp(team.scores.data() + off, ref.scores.data() + off,
                                          std::size_t(blocks) * sizeof(float)), 0)
                        << "scores mismatch team row=" << r << " P=" << P;
                }
                const auto selOff = std::size_t(r) * QwenSparseSelected;
                ASSERT_EQ(std::memcmp(team.selected.data() + selOff, ref.selected.data() + selOff,
                                      std::size_t(ref.count[r]) * sizeof(std::int32_t)), 0)
                    << "selected mismatch team row=" << r << " P=" << P;
            }
        }
    }

    // Multi-row exact cutoff tie regression (0x3fb504f7/0x3fb504f8 * 0x3db504f3) under O(B) DeepSelect
    {
        constexpr int rows = 4, blocks = 2048, prefix = blocks * 4, tokenCap = prefix + rows + 4;
        constexpr int blockCap = (tokenCap + 3) / 4;
        const float tieA = detail::bitsFloat(0x3fb504f7u) * detail::bitsFloat(0x3db504f3u);
        const float tieB = detail::bitsFloat(0x3fb504f8u) * detail::bitsFloat(0x3db504f3u);
        ASSERT_EQ(detail::floatBits(tieA), detail::floatBits(tieB));
        std::vector<float> scores(std::size_t(rows) * blockCap, 0.0f);
        for (int r = 0; r < rows; ++r)
        {
            for (int b = 0; b < blocks + 1; ++b)
            {
                const float s = ((b + r) % 7 == 0) ? (tieA + 1.0f) : (((b + r) & 1) ? tieA : tieB);
                scores[std::size_t(r) * blockCap + b] = s;
            }
        }
        QwenSparseReplay replay{prefix, rows, 0};
        std::vector<std::int32_t> selRef(std::size_t(rows) * QwenSparseSelected, -1), cntRef(rows, -1);
        QwenSparseIndexer pRef{};
        pRef.replay = &replay; pRef.scores = scores.data();
        pRef.selected = selRef.data(); pRef.selected_count = cntRef.data();
        pRef.row_capacity = rows; pRef.token_capacity = tokenCap; pRef.block_capacity = blockCap;
        omp_set_num_threads(1);
        cpuQwenSparseSelectPools(pRef);

        // Verify lower IDs won every cutoff tie in strict ascending chronological order.
        for (int r = 0; r < rows; ++r)
        {
            const int vis = prefix + r + 1;
            const int blks = vis / QwenSparsePool;
            std::vector<int> expected;
            expected.reserve(blks);
            for (int b = 0; b < blks; ++b) expected.push_back(b);
            std::partial_sort(expected.begin(), expected.begin() + QwenSparseBlocks, expected.end(),
                              [&](int a, int b) {
                                  const float sa = scores[std::size_t(r) * blockCap + a];
                                  const float sb = scores[std::size_t(r) * blockCap + b];
                                  return sa > sb || (sa == sb && a < b);
                              });
            std::sort(expected.begin(), expected.begin() + QwenSparseBlocks);
            for (int i = 0; i < QwenSparseBlocks; ++i)
                EXPECT_EQ(selRef[std::size_t(r) * QwenSparseSelected + i * 4], expected[i] * 4)
                    << "tie winner mismatch row=" << r << " idx=" << i;
        }
    }
}

/**
 * @test CPU FP32 indexer rounding enclosures (`CPUQwenSparseFP32Program.h`) use exact ISA depth
 *       (17 for AVX-512, 24 for AVX2/NEON vs unsound GPU depth 14) and soundly enclose both
 *       adversarial cancellation dots and the Layer-47 `0x40e74af7` sub-ULP tie witness.
 */
TEST(QwenSparseAttention, CPUFP32IndexerEnclosuresSoundAcrossISAsAndL47TieWitness)
{
    using namespace ::llaminar2::cpu::qsa_native;

    // 1. Exact depth ordering matching QSACertifiedQuantizedIndex.lean (qfn_qsa_optimizations.md §2).
    EXPECT_EQ(fp32IndexerDotDepth(ISALevel::AVX512), 12);
    EXPECT_EQ(fp32IndexerTotalDepth(ISALevel::AVX512), 17);
    EXPECT_EQ(fp32IndexerDotDepth(ISALevel::AVX2), 19);
    EXPECT_EQ(fp32IndexerTotalDepth(ISALevel::AVX2), 24);
    EXPECT_EQ(fp32IndexerDotDepth(ISALevel::NEON), 19);
    EXPECT_EQ(fp32IndexerTotalDepth(ISALevel::NEON), 24);
    EXPECT_EQ(fp32IndexerTotalDepth(ISALevel::Scalar), 0);

    const float gamma14 = fp32OutwardGamma(14);
    const float gamma17 = fp32OutwardGamma(17);
    const float gamma24 = fp32OutwardGamma(24);
    EXPECT_GT(gamma14, 0.0f);
    EXPECT_LT(gamma14, gamma17);
    EXPECT_LT(gamma17, gamma24);

    // 2. Test enclosure soundness across every supported compiled native ISA on this CPU.
    std::vector<ISALevel> testISAs;
#if LLAMINAR_COMPILED_WITH_NEON
    testISAs.push_back(ISALevel::NEON);
#endif
#if defined(__AVX2__)
    if (isNativeCPUExecutionISAPair(compiledCPUISALevel(), ISALevel::AVX2))
        testISAs.push_back(ISALevel::AVX2);
#endif
#if defined(__AVX512F__)
    if (isNativeCPUExecutionISAPair(compiledCPUISALevel(), ISALevel::AVX512))
        testISAs.push_back(ISALevel::AVX512);
#endif
    ASSERT_FALSE(testISAs.empty());

    // Construct L47 sub-ULP tie-reversal witness around 0x40e74af7 plus high-cancellation vectors.
    const float targetScore = detail::bitsFloat(0x40e74af7u);
    const float alpha = targetScore * std::sqrt(128.0f) / 512.0f;

    for (const ISALevel isa : testISAs)
    {
        SCOPED_TRACE(::testing::Message() << "isa=" << static_cast<int>(isa));
        for (int pattern = 0; pattern < 4; ++pattern)
        {
            std::array<float, 4 * 128> q{};
            std::array<float, 128> k{};
            for (int d = 0; d < 128; ++d)
            {
                if (pattern == 0)
                {
                    // Exact L47 0x40e74af7 tie-boundary scale
                    k[d] = (d & 1) ? alpha : -alpha;
                    for (int h = 0; h < 4; ++h) q[h * 128 + d] = (d & 1) ? 1.0f : -1.0f;
                }
                else if (pattern == 1)
                {
                    // Near-cancellation alternating magnitude (tests FMA+fold depth sensitivity)
                    k[d] = (d & 1) ? 1.00012207f : -1.0f;
                    for (int h = 0; h < 4; ++h)
                        q[h * 128 + d] = ((d % 3) == 0 ? 3.5f : 1.25f) * ((d & 1) ? 1.0f : 1.0f);
                }
                else if (pattern == 2)
                {
                    // Heavy cancellation with tiny positive residual right around ReLU 0
                    k[d] = (d < 64) ? 1024.0f : -1024.0f + (d == 127 ? 1.0e-3f : 0.0f);
                    for (int h = 0; h < 4; ++h) q[h * 128 + d] = 1.0f + 1.0e-4f * float((d + h) % 17);
                }
                else
                {
                    // Asymmetric mixed-sign heads (some positive, some ReLU-clamped to 0)
                    k[d] = std::sin(float(d + 1) * 0.37f) * 2.5f;
                    for (int h = 0; h < 4; ++h)
                        q[h * 128 + d] = std::cos(float(d * (h + 1) + 3) * 0.29f) * (h == 2 ? -2.0f : 1.5f);
                }
            }

            float exactCenter[4]{}, zeroRadius[4]{0, 0, 0, 0}, absMass[4]{};
            float actualSum = 0.0f;
            for (int h = 0; h < 4; ++h)
            {
                double exactDot = 0.0, exactAbs = 0.0;
                for (int d = 0; d < 128; ++d)
                {
                    const double qd = static_cast<double>(q[h * 128 + d]);
                    const double kd = static_cast<double>(k[d]);
                    exactDot += qd * kd;
                    exactAbs += std::fabs(qd * kd);
                }
                exactCenter[h] = static_cast<float>(exactDot);
                // Add the 0.5-ULP cast error of exactCenter into zeroRadius so center+radius encloses real dot!
                zeroRadius[h] = static_cast<float>(std::fabs(exactDot - static_cast<double>(exactCenter[h]))) * 1.0001f;
                absMass[h] = static_cast<float>(exactAbs * (1.0 + 0x1.0p-20));
                const float nativeDot = dot<128>(q.data() + h * 128, k.data(), isa);
                actualSum += std::max(0.0f, nativeDot);
            }
            const float actualScore = actualSum * 0.08838834764831844055f;
            const auto enc = encloseIndexerScore(exactCenter, zeroRadius, absMass, isa);
            EXPECT_LE(enc.lo, actualScore) << "pattern=" << pattern;
            EXPECT_GE(enc.hi, actualScore) << "pattern=" << pattern;
            // Enclosure must remain mathematically tight (bounded by 2*gamma_total * weighted |q|.|k|).
            const double totalAbsMass =
                static_cast<double>(absMass[0]) + static_cast<double>(absMass[1]) +
                static_cast<double>(absMass[2]) + static_cast<double>(absMass[3]);
            const float expectedWidthCeil = static_cast<float>(
                2.5 * fp32OutwardGamma(fp32IndexerTotalDepth(isa)) * totalAbsMass * 0.08838835 + 1.0e-3);
            EXPECT_TRUE(std::isfinite(enc.hi)) << "pattern=" << pattern;
            EXPECT_LE(enc.hi - enc.lo, expectedWidthCeil) << "pattern=" << pattern;
        }
    }
}

/** @test Track 76 decode screen mode enum validation and zero-ABI-churn record sizes (136 B / 896 B). */
TEST(QwenSparseAttention, Track76DecodeScreenModeContractAndABI)
{
    static_assert(sizeof(QwenSparsePoolQ8Record) == 136u && alignof(QwenSparsePoolQ8Record) == 8u);
    static_assert(sizeof(QwenSparseQueryQ8Meta) == 896u && alignof(QwenSparseQueryQ8Meta) == 16u);
    EXPECT_NO_THROW(validateQwenSparseDecodeScreenMode(QwenSparseDecodeScreenMode::Auto));
    EXPECT_NO_THROW(validateQwenSparseDecodeScreenMode(QwenSparseDecodeScreenMode::FP32));
    EXPECT_NO_THROW(validateQwenSparseDecodeScreenMode(QwenSparseDecodeScreenMode::TwoSlice));
    EXPECT_NO_THROW(validateQwenSparseDecodeScreenMode(QwenSparseDecodeScreenMode::OneSlice));
    EXPECT_THROW(validateQwenSparseDecodeScreenMode(static_cast<QwenSparseDecodeScreenMode>(4)), std::invalid_argument);
    EXPECT_THROW(validateQwenSparseDecodeScreenMode(static_cast<QwenSparseDecodeScreenMode>(255)), std::invalid_argument);

    SparseFixture f(16, 2, 64, 0);
    f.p.decode_screen_mode = QwenSparseDecodeScreenMode::FP32;
    EXPECT_NO_THROW(validateQwenSparseIndexer(f.p));
    f.p.decode_screen_mode = QwenSparseDecodeScreenMode::TwoSlice;
    EXPECT_NO_THROW(validateQwenSparseIndexer(f.p));
    f.p.decode_screen_mode = QwenSparseDecodeScreenMode::OneSlice;
    EXPECT_NO_THROW(validateQwenSparseIndexer(f.p));
    f.p.decode_screen_mode = static_cast<QwenSparseDecodeScreenMode>(99);
    EXPECT_THROW(validateQwenSparseIndexer(f.p), std::invalid_argument);
}

/** @test Release CPU M=8/16 64K multi-row shared-pool indexer scaling benchmark. */
TEST(QwenSparseAttention, DISABLED_CPUIndexerMultiRow64KPerf)
{
    ThreadPolicy restoreWorkers;
    auto kernels = createCPUQwenSparseAttentionKernels();
    for (const int M : {4, 8, 16})
    {
        constexpr int prefix = 65536 - 16;
        constexpr int tokenCap = 65536;
        SparseFixture f(prefix, M, tokenCap, 0);
        f.replay = {prefix, M, 0};
        f.p.representation = QwenSparseScalar::FP32;
        f.p.pool_selection = QwenSparsePoolSelection::Installed;

        double baseUs = 0.0;
        for (const int P : {1, 4, 8, 16, 28})
        {
            omp_set_num_threads(P);
            #pragma omp parallel num_threads(P)
            {
                for (int w = 0; w < 3; ++w) kernels->indexer(f.p, nullptr);
            }
            constexpr int iters = 15;
            const auto t0 = std::chrono::steady_clock::now();
            #pragma omp parallel num_threads(P)
            {
                for (int it = 0; it < iters; ++it) kernels->indexer(f.p, nullptr);
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
            if (P == 1) baseUs = us;
            std::printf("[CPU-Indexer-M%d-64K] P=%2d: %.2f us (%.2fx vs P=1, %.2f us/row)\n",
                        M, P, us, baseUs / us, us / double(M));
        }
    }
}
} // namespace llaminar2::qwen4exp

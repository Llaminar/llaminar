/** @file Test__DeepSeekV4PrefillImages.cpp
 * @brief Device-free payload, capture and rank-strided ownership checks for counted prefill.
 * These tests exercise the production encoders and geometry, never a CUDA runtime.
 */
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "tensors/Tensors.h"
#include "kernels/deepseek4/DeepSeekV4IndexQueryImage.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressPlan.h"
#include "kernels/deepseek4/DeepSeekV4ShortlistStripe.cuh"
#include "loaders/DeepSeekV4QueryFP8Source.h"
#include "tensors/MXFP4E4M3Operand.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <vector>

namespace llaminar2::deepseek4
{
/** @test The carry tensors stay FP32 for both key encodings. Their extents alone cannot identify the pool ABI. */
TEST(DeepSeekV4PrefillImages, CompressorCaptureIdentifiesIndexerStorage)
{
    constexpr int width = 128;
    INT32Tensor positions({1});
    FP32Tensor kv({1, 2 * width}), score({1, 2 * width}), ape({4, 2 * width});
    FP32Tensor ringKV({8, 2 * width}), ringScore({8, 2 * width});
    const auto signature = [&](IndexerStorage storage) {
        using Stage = DeepSeekV4PrimitiveStage;
        Stage stage(Stage::Params{
            .device_id = DeviceId::cpu(), .rows = StageRows{1, std::nullopt},
            .operation = Stage::CompressorStore{
                CompressorGeometry{4, width, 16, CompressedStream::Indexer, 0, storage},
                IntInput{IntBinding{positions, BufferId::REQUEST_POSITION_IDS}},
                FloatBinding{kv, BufferId::DSV4_IDX_KV}, FloatBinding{score, BufferId::DSV4_IDX_SCORE},
                ImmutableWeightBinding{ape}, FloatBinding{ringKV, BufferId::DSV4_IDX_RING_KV},
                FloatBinding{ringScore, BufferId::DSV4_IDX_RING_SCORE}}});
        return stage.graphCaptureVariantSignature();
    };
    const auto original = signature(IndexerStorage::MXFP4);
    EXPECT_NE(original, signature(IndexerStorage::HopperE4M3));
    EXPECT_EQ(original, signature(IndexerStorage::MXFP4));
}

/** @test Change one producer role at a time. Never interpret stale bytes as a type marker. */
TEST(DeepSeekV4PrefillImages, QueryProducerAndConsumerContract)
{
    using Image = IndexQueryImage;
    using Weight = HopperIngressWeight;
    HopperIngressPlan::Formats formats{};
    formats.fill(Weight::BF16);
    formats[static_cast<unsigned>(HopperIngressRole::HCMixer)] = Weight::FP32;
    for (auto family : {CountedRoutedArithmetic::GroupedBF16, CountedRoutedArithmetic::ExactQ8})
    {
        const bool direct = prefillIndexerArithmetic(family) == IndexerArithmetic::HopperDirectQuery;
        for (auto key : {0x100ull, 0x200ull})
        {
            EXPECT_NE(mixIndexQueryImage(key, Image::FloatHeads), mixIndexQueryImage(key, Image::SwizzledE4M3));
            EXPECT_EQ(key, mixIndexQueryImage(key, Image::FloatHeads));
        }
        EXPECT_NO_THROW(validateIndexQueryImage(Image::FloatHeads, direct));
        if (direct) { EXPECT_NO_THROW(validateIndexQueryImage(Image::SwizzledE4M3, direct)); }
        else { EXPECT_THROW(validateIndexQueryImage(Image::SwizzledE4M3, direct), std::invalid_argument); }
        EXPECT_THROW(validateIndexQueryImage(static_cast<Image>(255), direct), std::invalid_argument);
        for (unsigned i = 0; i < formats.size(); ++i)
            for (auto w : {Weight::BF16, Weight::FP32, Weight::FP16, Weight::Packed})
            {
                auto f = formats;
                f[i] = w;
                const auto plan = HopperIngressPlan::resolve(f);
                const auto image = indexQueryImage(direct, plan.kernel() == HopperIngressKernel::HotBF16);
                EXPECT_EQ(image, direct && w == *formats[i] ? Image::SwizzledE4M3 : Image::FloatHeads);
            }
        for (bool compressed : {false, true})
            for (int heads : {1, 8, 16, 24, 32, 64})
                for (int width : {128, 512})
                    for (int rope : {32, 64})
                        EXPECT_EQ(sparseQueryImage(direct, compressed, heads, width, rope) == SparseQueryImage::TransposedBF16,
                            direct && compressed && heads == 32 && width == 512 && rope == 64);
    }
}

/** @test Every E8M0 byte in both the eight-block reader and its tail.
 * Sign-only codes cannot turn a zero block into a rejected weight. */
TEST(DeepSeekV4PrefillImages, ExactRoutedExponentAndChunkPolicy)
{
    constexpr std::size_t stride = mxfp4::kSourceBlockBytes;
    std::array<std::uint8_t, 19 * stride> source{};
    source.fill(0x88);
    for (unsigned e = 0; e < 256; ++e)
        for (std::size_t at = 0; at < source.size(); at += stride)
        {
            source[at] = static_cast<std::uint8_t>(e);
            EXPECT_EQ(mxfp4::E4M3Operand::firstRejected(source.data(), source.size()), source.size());
            source[at + stride - 1] = 0x18;
            EXPECT_EQ(mxfp4::E4M3Operand::firstRejected(source.data(), source.size()),
                      e >= 117 && e <= 128 ? source.size() : at);
            source[at + stride - 1] = 0x88;
        }
    WeightJob a{.name = "first", .host_raw_data = source.data(), .raw_bytes = stride,
                .format = RepackFormat::MXFP4, .N = 1, .K = 32};
    auto b = a;
    b.name = "second";
    b.host_raw_data = source.data() + stride;
    b.mxfp4_operand = MXFP4Operand::ExactE4M3;
    const std::vector<const void *> owners{source.data(), source.data()};
    EXPECT_EQ(coalesceContiguousWeightJobs({a, b}, owners).size(), 2u);
    a.mxfp4_operand = b.mxfp4_operand;
    const auto runs = coalesceContiguousWeightJobs({a, b}, owners);
    ASSERT_EQ(runs.size(), 1u);
    EXPECT_EQ(runs.front().job.mxfp4_operand, MXFP4Operand::ExactE4M3);
    a.format = RepackFormat::RAW_FP;
    EXPECT_THROW(a.validateSource(), std::invalid_argument);
}

/** @test Every code is visited exactly once and the per-head scales occupy only the next 256 bytes. */
TEST(DeepSeekV4PrefillImages, SwizzleBijectionAndScaleExtent)
{
    using Slot = IndexQuerySlot;
    std::array<unsigned char, Slot::strideBytes> row{};
    for (unsigned head = 0; head < Slot::heads; ++head)
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned plane = 0; plane < 4; ++plane)
                ++row.at(head * Slot::width + ((lane + 32 * plane) ^ ((head & 7u) << 4)));
    for (unsigned i = 0; i < Slot::codeBytes; ++i) ASSERT_EQ(row[i], 1);
    for (unsigned i = Slot::scaleOffset; i < Slot::payloadBytes; ++i) ASSERT_EQ(row[i], 0);
    EXPECT_EQ(Slot::payloadBytes, 8448u);
    EXPECT_EQ(Slot::strideBytes, 32768u);
}

/** @test Check a 4096-row transfer boundary, both signs including negative zero, dirty replay and strict rejection. */
TEST(DeepSeekV4PrefillImages, BoundedLosslessQueryWeightReplay)
{
    using Layout = QueryFP8Layout;
    for (unsigned n : {256u, 4352u})
    {
        const Layout layout(n, 1024);
        const auto plane = layout.plane();
        ASSERT_EQ(std::size_t(layout.records()) * layout.recordBytes, plane.bytes());
        std::vector<std::uint16_t> input(plane.codes), scratch(std::min(n, Layout::packRows) * 1024);
        std::vector<std::uint8_t> expected(plane.bytes()), output(plane.bytes());
        for (unsigned r = 0; r < n; ++r)
            for (unsigned k = 0; k < 1024; ++k)
            {
                const auto idx = std::size_t(r) * 1024 + k;
                const auto scale = std::size_t(r / 128) * 8 + k / 128;
                const auto exponent = static_cast<std::uint8_t>(111 + scale % 32);
                const auto code = static_cast<std::uint8_t>(((k % 128) % 127) | ((r & 1u) << 7));
                const float value = SharedFP8WeightEncoding::decode(code, exponent);
                input[idx] = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
                expected[idx] = code;
                expected[plane.codes + scale] = exponent;
            }
        std::size_t consumed = 0;
        auto read = [&](size_t offset, std::span<std::byte> bytes) {
            ASSERT_EQ(offset, consumed);
            ASSERT_LE(offset + bytes.size(), input.size() * 2);
            ASSERT_LE(bytes.size(), scratch.size() * 2);
            ASSERT_EQ(bytes.size() % (128 * 1024 * 2), 0u);
            std::memcpy(bytes.data(), reinterpret_cast<const std::byte *>(input.data()) + offset, bytes.size());
            consumed += bytes.size();
        };
        for (auto poison : {0x39, 0xc0})
        {
            consumed = 0;
            std::fill(output.begin(), output.end(), poison);
            std::fill(scratch.begin(), scratch.end(), 0x7fff);
            packQueryFP8(layout, scratch, output, read);
            ASSERT_EQ(consumed, input.size() * 2);
            ASSERT_EQ(output, expected);
        }
        EXPECT_THROW(packQueryFP8(layout, std::span(scratch).subspan(1), output, read), std::invalid_argument);
        EXPECT_THROW(packQueryFP8(layout, scratch, std::span(output).subspan(1), read), std::invalid_argument);
        for (auto invalid : {0x3f81u, 0x7fc0u, 0xff80u})
        {
            consumed = 0;
            input.back() = invalid;
            EXPECT_THROW(packQueryFP8(layout, scratch, output, read), std::invalid_argument);
        }
    }
}

/** @test Charge exactly one plane per original shard, not per alias or decode binding. */
TEST(DeepSeekV4PrefillImages, QueryPlaneIdentityAndGeometry)
{
    using I = QueryFP8Identity;
    using Q = QueryFP8Layout;
    EXPECT_EQ(I::parse("blk.42.attn_q_b.weight"), (I{42, QueryFP8Role::Main}));
    EXPECT_EQ(I::parse("blk.0.indexer.attn_q_b.weight"), (I{0, QueryFP8Role::Indexer}));
    for (auto name : {"attn_q_b.weight", "blk.09.attn_q_b.weight", "blk.-1.attn_q_b.weight", "blk..attn_q_b.weight",
                      "blk.-0.attn_q_b.weight", "blk.-00.indexer.attn_q_b.weight", "blk.2147483648.attn_q_b.weight",
                      "blk.1.nextn.attn_q_b.weight", "blk.42.attn_q_a.weight", "blk.42.attn_q_b.weight.2", "blk.1.indexer_q_b.weight"})
        EXPECT_FALSE(I::parse(name));
    for (auto n : {0u, 128u, 257u, 0xffffff00u}) EXPECT_THROW((void)Q(n, 1024), std::invalid_argument);
    EXPECT_THROW((void)Q(16384, 2048), std::invalid_argument);
    EXPECT_EQ(43 * Q(16384, 1024).plane().bytes() + 21 * Q(8192, 1024).plane().bytes(), 897635840u);
}

/** @test Bound every submitted block by a real live HC vector or shared Down tile.
 * Replay the same resident cap at large, partial, one and zero rows. The last
 * warp of a terminal fold has 32 four-column lanes, just like the HC writer.
 */
TEST(DeepSeekV4PrefillImages, LiveGroupedPostGrid)
{
    for (unsigned resident : {1u, 13u, 16u, 17u, 80u, 132u, 171u, 192u})
        for (unsigned rows : {16384u, 193u, 192u, 65u, 64u, 50u, 49u, 8u, 7u, 6u, 1u, 0u, 12288u})
        {
            const auto blocks = groupedPostLiveBlocks(rows, resident);
            const auto vectorTasks = rows * 1024u;
            const auto sharedTiles = (rows + 191u) / 192u * 16u;
            const auto vectorBlocks = (vectorTasks + 383u) / 384u;
            ASSERT_EQ(blocks, std::min(resident, std::max(vectorBlocks, sharedTiles)));
            for (unsigned b = 0; b < blocks; ++b)
                ASSERT_TRUE(b * 384u < vectorTasks || b < sharedTiles);
        }
}

/** @test Cross the first competitive row, full wire stripes and the replicated suffix on dirty large-to-small replay. */
TEST(DeepSeekV4PrefillImages, RankStridedShortlistOwnership)
{
    using Stripe = ShortlistStripe;
    constexpr unsigned capacity = 4097, top = 512;
    std::vector<int> send(capacity * top, -1), receive(capacity * top, -1);
    int epoch = 0;
    for (unsigned degree : {2, 3, 4, 5, 7, 8, 17, 32})
        for (unsigned start : {0, 2049, 2051, 50000})
            for (unsigned live : {capacity, 1u, 0u, 2051u, 2052u, degree * 64 - 1, degree * 64, degree * 64 + 1, 257u})
            {
                ++epoch;
                const unsigned skip = std::min(live, start >= 2051 ? 0u : 2051 - start);
                const unsigned sharedRows = (live - skip) / (degree * 64) * degree * 64;
                std::vector<unsigned> seen(live);
                for (unsigned rank = 0; rank < degree; ++rank)
                {
                    const auto stripe = Stripe::make(degree, rank, capacity, start, live);
                    ASSERT_EQ(stripe.skipped, skip);
                    ASSERT_EQ(stripe.sent * degree, sharedRows);
                    ASSERT_LE(stripe.sent, stripe.stride);
                    ASSERT_LE(stripe.local, capacity);
                    for (unsigned i = 0; i < stripe.local; ++i)
                    {
                        const unsigned row = stripe.query(i);
                        ASSERT_LT(row, live);
                        ASSERT_GT((start + row + 1) / 4, top);
                        ASSERT_EQ(row, stripe.query(i - i % 64) + i % 64);
                        ++seen[row];
                        send[i * top] = static_cast<int>(epoch * capacity + row);
                        if (i < stripe.sent)
                        {
                            ASSERT_EQ(rank * stripe.stride + i, stripe.gathered(row));
                            receive[(rank * stripe.stride + i) * top] = send[i * top];
                        }
                    }
                }
                const auto stripe = Stripe::make(degree, 0, capacity, start, live);
                std::fill_n(send.begin(), stripe.sent * top, -1);
                for (unsigned row = 0; row < live; ++row)
                {
                    const auto *ids = stripe.ids(row, send.data(), receive.data());
                    if (row < skip)
                    {
                        ASSERT_EQ(ids, nullptr);
                        ASSERT_EQ(seen[row], 0u);
                    }
                    else
                    {
                        ASSERT_NE(ids, nullptr);
                        ASSERT_EQ(*ids, static_cast<int>(epoch * capacity + row));
                        ASSERT_EQ(seen[row], row - skip < sharedRows ? 1u : degree);
                    }
                }
            }
}
}

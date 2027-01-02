/** @file Test__DeepSeekV4DecodePreSum.cpp
 * @brief Device-free fixed-row cut selection. Physical score space and
 * original projection encodings, not a particular expert tier, choose the owner.
 */
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4DecodePreSum.h"
#include <algorithm>
#include <gtest/gtest.h>

namespace llaminar2::deepseek4
{
/** @test Near misses cannot acquire a Hopper entry on the strength of the head count alone. */
TEST(DeepSeekV4DecodePreSum, LocalGeometryAndPublicationBankContract)
{
    using Layout = DecodeAttentionLayout;
    constexpr auto bf16 = TensorType::BF16;
    constexpr auto hot = HopperIngressKernel::HotBF16;
    constexpr DeepSeekV4MemoryGeometry m{.hidden = 4096, .hc = 4, .heads = 64, .head_dim = 512,
        .q_rank = 1024, .o_groups = 8, .o_rank = 1024, .window = 128, .index_heads = 64,
        .index_head_dim = 128, .index_topk = 512, .rope_dim = 64};
    for (auto format : {IndexerStorage::MXFP4, IndexerStorage::HopperE4M3})
    for (int context : {2051, 2052, 33024, 1048575, 1048576})
    for (int degree = 1; degree <= 8; ++degree)
    for (int participant = 0; participant < degree; ++participant)
    {
        const int count = 8 / degree + (participant < 8 % degree);
        const int start = participant * (8 / degree) + std::min(participant, 8 % degree);
        DeepSeekV4AttentionShard local{participant, start, count, 8 * start, 8 * count};
        DeepSeekV4StateLayout state{.window = 128, .csaPoolRows = (context + 3) / 4, .hcaPoolRows = (context + 127) / 128,
            .csaBlocks = (context + 3) / 4, .indexerScoreRows = 1,
            .kv = {512, 64}, .indexer = {128, format}};
        auto layout = [&](int ratio, int major = 9, int minor = 0, HopperIngressKernel ingress = HopperIngressKernel::HotBF16,
                          TensorType a = TensorType::BF16, TensorType b = TensorType::BF16, int sms = 132, bool exact = true) {
            return decodeAttentionLayout(m, local, ratio, context, state, major, minor, sms, exact, ingress, a, b);
        };
        // Half of the output groups and enough SMs: the dataflow. Every other shard keeps the program with phases.
        const auto dataflow = count == 4 ? Layout::HopperFlow : Layout::HopperPreSum;
        for (int ratio : {0, 4, 128})
        {
            // MXFP4 index keys keep the program with phases, too: only the family with E4M3 keys loads the planes that the dataflow reads.
            const auto hopper = ratio == 4 && !state.indexer.fp8() ? Layout::HopperPreSum : dataflow;
            EXPECT_EQ(layout(ratio), hopper);
            for (int sms : {-1, 0, 1, 114, 128}) EXPECT_EQ(layout(ratio, 9, 0, hot, bf16, bf16, sms), Layout::HopperPreSum) << sms;
            for (int sms : {129, 132, 148}) EXPECT_EQ(layout(ratio, 9, 0, hot, bf16, bf16, sms), hopper) << sms;
            EXPECT_EQ(layout(ratio, 9, 0, hot, bf16, bf16, 132, false), Layout::HopperPreSum) << "the dataflow reads FP8 planes";
            for (int major : {8, 10, 12}) EXPECT_EQ(layout(ratio, major), Layout::GeneralPreSum);
            EXPECT_EQ(layout(ratio, 9, 1), Layout::GeneralPreSum);
            EXPECT_EQ(layout(ratio, 9, 0, HopperIngressKernel::General), Layout::GeneralPreSum);
            for (auto a : {TensorType::FP32, TensorType::Q8_0})
                EXPECT_EQ(layout(ratio, 9, 0, hot, a), Layout::GeneralPreSum);
            for (auto b : {TensorType::FP32, TensorType::FP16, TensorType::Q8_0})
                EXPECT_EQ(layout(ratio, 9, 0, hot, bf16, b), Layout::GeneralPreSum);
            auto smaller = m;
            smaller.heads /= 2;
            auto half = local;
            half.head_start /= 2;
            half.head_count /= 2;
            EXPECT_EQ(decodeAttentionLayout(smaller, half, ratio, context, state, 9, 0, 132, true, hot, bf16, bf16),
                Layout::GeneralPreSum);
        }
        EXPECT_FALSE(layout(8));
        for (auto groups : {0u, 3u})
        {
            auto broken = m;
            broken.o_groups = groups;
            EXPECT_FALSE(decodeAttentionLayout(broken, local, 0, context, state, 8, 0, 132, true, hot, bf16, bf16));
        }
        --state.indexerScoreRows;
        EXPECT_FALSE(layout(4));
        EXPECT_EQ(layout(0), dataflow);
        EXPECT_EQ(layout(128), dataflow);
        ++state.indexerScoreRows;
        --state.csaPoolRows;
        --state.csaBlocks;
        EXPECT_FALSE(layout(4));
        ++state.csaBlocks;
        ++state.csaPoolRows;
        state.indexer.headDim = 64;
        EXPECT_FALSE(layout(4));
        ++local.group_count;
        EXPECT_FALSE(layout(0));
        --local.group_count;
        ++local.head_start;
        EXPECT_FALSE(layout(0));
        --local.head_start;
        local.group_start = -1;
        EXPECT_FALSE(layout(0));
        local.group_start = 9 - count;
        local.head_start = 8 * local.group_start;
        EXPECT_FALSE(layout(0));
        local.group_start = start;
        local.head_start = 8 * start;
        --local.head_count;
        EXPECT_FALSE(layout(128));
    }
}
}

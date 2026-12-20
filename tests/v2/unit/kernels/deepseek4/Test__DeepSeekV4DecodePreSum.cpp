/** @file Test__DeepSeekV4DecodePreSum.cpp
 * @brief Device-free fixed-row cut selection. Physical score space and
 * original projection encodings, not a particular expert tier, choose the owner.
 */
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
            .indexerScoreRows = 1,
            .kv = {512, 64}, .indexer = {128, format}};
        auto layout = [&](int ratio, int major = 9, int minor = 0, HopperIngressKernel ingress = HopperIngressKernel::HotBF16,
                          TensorType a = TensorType::BF16, TensorType b = TensorType::BF16) {
            return decodeAttentionLayout(m, local, ratio, context, state, major, minor, ingress, a, b);
        };
        for (int ratio : {0, 4, 128})
        {
            EXPECT_EQ(layout(ratio), Layout::HopperPreSum);
            EXPECT_EQ(layout(ratio, 8), Layout::Independent);
            EXPECT_EQ(layout(ratio, 9, 1), Layout::Independent);
            EXPECT_EQ(layout(ratio, 9, 0, HopperIngressKernel::General), Layout::Independent);
            EXPECT_EQ(layout(ratio, 9, 0, hot, TensorType::FP32), Layout::Independent);
            EXPECT_EQ(layout(ratio, 9, 0, hot, bf16, TensorType::FP32), Layout::Independent);
        }
        EXPECT_EQ(layout(8), Layout::Independent);
        --state.indexerScoreRows;
        EXPECT_EQ(layout(4), Layout::Independent);
        EXPECT_EQ(layout(0), Layout::HopperPreSum);
        EXPECT_EQ(layout(128), Layout::HopperPreSum);
        ++state.indexerScoreRows;
        --state.csaPoolRows;
        EXPECT_EQ(layout(4), Layout::Independent);
        ++state.csaPoolRows;
        state.indexer.headDim = 64;
        EXPECT_EQ(layout(4), Layout::Independent);
        ++local.group_count;
        EXPECT_EQ(layout(0), Layout::Independent);
        --local.group_count;
        ++local.head_start;
        EXPECT_EQ(layout(0), Layout::Independent);
        --local.head_start;
        local.group_start = -1;
        EXPECT_EQ(layout(0), Layout::Independent);
        local.group_start = 9 - count;
        local.head_start = 8 * local.group_start;
        EXPECT_EQ(layout(0), Layout::Independent);
        local.group_start = start;
        local.head_start = 8 * start;
        --local.head_count;
        EXPECT_EQ(layout(128), Layout::Independent);
    }
}
}

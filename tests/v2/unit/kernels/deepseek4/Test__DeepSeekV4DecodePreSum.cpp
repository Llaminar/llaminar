/** @file Test__DeepSeekV4DecodePreSum.cpp
 * @brief Device-free fixed-row cut selection. Physical score space and
 * original projection encodings, not a particular expert tier, choose the owner.
 */
#include "models/deepseek4/DeepSeekV4DecodePreSum.h"
#include <gtest/gtest.h>

namespace llaminar2::deepseek4
{
/** @test Near misses cannot acquire a Hopper entry on the strength of the head count alone. */
TEST(DeepSeekV4DecodePreSum, LocalGeometryAndScoreLoanContract)
{
    using Layout = DecodeAttentionLayout;
    constexpr auto bf16 = TensorType::BF16;
    constexpr auto hot = HopperIngressKernel::HotBF16;
    constexpr DeepSeekV4MemoryGeometry m{.hidden = 4096, .hc = 4, .heads = 64, .head_dim = 512,
        .q_rank = 1024, .o_groups = 8, .o_rank = 1024, .window = 128, .index_heads = 64,
        .index_head_dim = 128, .index_topk = 512, .rope_dim = 64};
    for (auto format : {IndexerStorage::MXFP4, IndexerStorage::HopperE4M3})
    for (int context : {33024, 1048576})
    for (int participant : {0, 1})
    {
        DeepSeekV4AttentionShard local{participant, participant * 4, 4, participant * 32, 32};
        DeepSeekV4StateLayout state{.window = 128, .csaPoolRows = context / 4, .hcaPoolRows = context / 128,
            .indexerScoreRows = 1 + (640 * 256 + context / 4 - 1) / (context / 4),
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
        local.group_count = 3;
        EXPECT_EQ(layout(0), Layout::Independent);
        local.group_count = 4;
        local.head_count = 16;
        EXPECT_EQ(layout(128), Layout::Independent);
    }
}
}

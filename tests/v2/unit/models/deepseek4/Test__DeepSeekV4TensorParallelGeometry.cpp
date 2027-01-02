/**
 * @file Test__DeepSeekV4TensorParallelGeometry.cpp
 * @brief Device-free contracts of the group-aligned DeepSeek-V4 dense TP partition and its arena BOM.
 *
 * DeepSeekV4TensorParallelGeometry is the geometry layer of the planned dense
 * TP; it is not wired into the graph or admission yet. These tests pin:
 *  - partition geometry: every width 1..G gives contiguous, complete,
 *    group-aligned head ownership with the remainder on the earliest
 *    participants (G = 8: 3,3,2 groups for three participants), and widths
 *    outside [1, G] fail explicitly;
 *  - tensor intervals: attn_q_b rows, attn_sinks, attn_output_a rows and
 *    attn_output_b columns tile their original axes exactly once;
 *  - the participant arena BOM for N = 1..4 at release geometry: N = 1 is the
 *    existing single-device inventory byte for byte; each participant pays the
 *    replicated banks, indexer and trunk in full plus only its own
 *    query/attention scratch, split-decode head tiles and wo_a output;
 *    context growth per participant equals single-device growth (replicated
 *    pools, 3,514 B/token).
 */
#include <gtest/gtest.h>

#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#ifdef HAVE_CUDA
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeFlowWorkspace.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PostAttentionLowering.h"
#endif
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4ResidentAdmission.h"
#include "models/deepseek4/DeepSeekV4TensorParallelGeometry.h"

#include <cstdint>
#include <stdexcept>
#include <vector>
#include "models/deepseek4/DeepSeekV4BufferId.h"

using namespace llaminar2;

/** @test The original one-request TP capacity distinguishes workspace geometry from executable rows. */
TEST(DeepSeekV4TensorParallelGeometry, OrdinaryResidentWorkspaceIsNotExecutableForward)
{
    const auto request=deepseek4::OrdinaryResidentRequest::from(1,MTPRuntimeConfig{});
    ASSERT_TRUE(request);
    ForwardInput input;
    input.batch_size=1;
    input.execution_role=ForwardExecutionRole::MainInference;
    input.graph_submission_intent=ForwardGraphSubmissionIntent::WorkspaceDeclaration;
    EXPECT_TRUE(request->declaresWorkspace(input));
    EXPECT_FALSE(request->admits(input));
    ComputeGraph graph;
    applyForwardGraphConstructionIntent(graph,input);
    EXPECT_THROW(graph.requireExecutable(),std::invalid_argument);
    input.batch_size=2;
    EXPECT_FALSE(request->declaresWorkspace(input));
    input.batch_size=1;
    input.graph_submission_intent=ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch;
    EXPECT_FALSE(request->declaresWorkspace(input));
    EXPECT_TRUE(request->admits(input));
}

#ifdef HAVE_CUDA
namespace
{
/** @brief Anchor for a declaration; it needs no workspace and never runs. */
class DeclarationAnchor final : public IComputeStage
{
public:
    explicit DeclarationAnchor(DeviceId device) : IComputeStage(device) {}
    ComputeStageType type() const override { return ComputeStageType::GEMM; }
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
    bool execute(IDeviceContext *) override { throw std::logic_error("not executable"); }
};
}

/** @test The decode declaration names both persistent banks. A server that seals its workspace without them cannot build its decode graph. */
TEST(DeepSeekV4TensorParallelGeometry, DecodeDeclarationPublishesTheDataflowBanks)
{
    const auto device = DeviceId::cuda(0);
    ForwardInput input;
    input.batch_size = input.seq_len = 1;
    input.device = device;
    input.execution_role = ForwardExecutionRole::MainInference;
    input.execution_phase = ForwardExecutionPhase::Decode;
    input.graph_submission_intent = ForwardGraphSubmissionIntent::WorkspaceDeclaration;
    const auto declared = [&](int major, int minor) {
        ComputeGraph graph;
        applyForwardGraphConstructionIntent(graph, input);
        graph.addNode("terminal", std::make_unique<DeclarationAnchor>(device), device);
        deepseek4::declareDecodeFlowWorkspace(graph, input, GraphComposer(graph).ref("terminal"), major, minor);
        std::vector<WorkspaceDescriptor> banks;
        for (const auto &bank : deepseek4::decodeFlowBanks())
            if (const auto *node = graph.getNode("terminal_" + bank.name))
            {
                const auto *consumer = dynamic_cast<const IWorkspaceConsumer *>(node->stage.get());
                EXPECT_TRUE(consumer);
                if (!consumer) continue;
                const auto needs = consumer->getWorkspaceRequirements(1, 1, 1);
                EXPECT_EQ(needs.buffers.size(), 1u);
                banks.insert(banks.end(), needs.buffers.begin(), needs.buffers.end());
                EXPECT_TRUE(graph.hasDependency("terminal", "terminal_" + bank.name));
            }
        return banks;
    };
    const auto banks = declared(9, 0);
    ASSERT_EQ(banks.size(), 2u);
    EXPECT_EQ(banks[0].name, deepseek4::kPreAttentionFlowBank);
    EXPECT_EQ(banks[0].size_bytes, sizeof(deepseek4::decode_flow::PreAttentionBank));
    EXPECT_EQ(banks[1].name, deepseek4::kPostAttentionFlowBank);
    EXPECT_EQ(banks[1].size_bytes, sizeof(deepseek4::decode_flow::PostAttentionBank));
    for (const auto &bank : banks) EXPECT_EQ(bank.regime, WorkspaceExecutionRegime::CompactDecodeOnly) << "a decode graph must keep it";
    EXPECT_TRUE(declared(8, 0).empty());
    input.execution_phase = ForwardExecutionPhase::Prefill;
    EXPECT_THROW((void)declared(9, 0), std::invalid_argument);
}
#endif

namespace
{
/** @brief Release DeepSeek-V4-Flash geometry (64 heads x 512, 8 wo_a groups of rank 1024). */
DeepSeekV4MemoryGeometry releaseGeometry()
{
    return {43, 4096, 4, 64, 512, 1024, 8, 1024, 128, 64, 128, 512, 256, 6, 21, 20, 64};
}

/** @brief Synthetic geometry with a different heads-per-group ratio (16 heads, 4 groups). */
DeepSeekV4MemoryGeometry narrowGeometry()
{
    auto geometry = releaseGeometry();
    geometry.heads = 16;
    geometry.o_groups = 4;
    geometry.o_rank = 256;
    return geometry;
}

/** @brief Expect @p intervals to tile [0, total) in order without gaps or overlap. */
void expectTiling(const std::vector<DeepSeekV4Interval> &intervals, std::size_t total)
{
    std::size_t next = 0;
    for (const auto &interval : intervals)
    {
        EXPECT_EQ(interval.start, next);
        EXPECT_GT(interval.count, 0u);
        next = interval.end();
    }
    EXPECT_EQ(next, total);
}
} // namespace

TEST(DeepSeekV4TensorParallelGeometry, TerminalTrunkBorrowFitsEachReleaseTP2QueryRoot)
{
    // The served and public Flash Vision Exp files have the same trunk and Q
    // geometry; the source weight encoding does not change the FP32 root.
    const auto model = releaseGeometry();
    const auto tp = DeepSeekV4TensorParallelGeometry::partition(model, 2);
    using Borrow = DeepSeekV4TerminalTrunkBorrow;
    EXPECT_EQ(Borrow::owner, deepseek4::DSV4_Q);
    const auto words = Borrow::words(4, 4096);
    for (const size_t rows : {64u, 2560u, 4096u})
        for (int rank = 0; rank < tp.participants(); ++rank)
            EXPECT_TRUE(Borrow::fits(words, rows, tp.shard(rank).head_count * model.head_dim));
    EXPECT_FALSE(Borrow::fits(words, 1, words - 1));
    EXPECT_FALSE(Borrow::fits(words, 64, 0));
}

TEST(DeepSeekV4TensorParallelGeometry, PartitionIsGroupAlignedForEveryAdmissibleWidth)
{
    for (const auto &model : {releaseGeometry(), narrowGeometry()})
    {
        const int groups = static_cast<int>(model.o_groups);
        const int per_group = static_cast<int>(model.heads / model.o_groups);
        ASSERT_EQ(DeepSeekV4TensorParallelGeometry::maximumParticipants(model), groups);
        for (int n = 1; n <= groups; ++n)
        {
            SCOPED_TRACE(::testing::Message() << "heads=" << model.heads << " N=" << n);
            const auto tp = DeepSeekV4TensorParallelGeometry::partition(model, n);
            ASSERT_EQ(tp.participants(), n);
            std::vector<DeepSeekV4Interval> q, sinks, wo_a, wo_b;
            int next_group = 0;
            for (int p = 0; p < n; ++p)
            {
                const auto &s = tp.shard(p);
                EXPECT_EQ(s.participant, p);
                EXPECT_EQ(s.group_start, next_group);
                EXPECT_EQ(s.group_count, groups / n + (p < groups % n ? 1 : 0)) << "earliest take the remainder";
                EXPECT_EQ(s.head_start, s.group_start * per_group);
                EXPECT_EQ(s.head_count, s.group_count * per_group);
                next_group += s.group_count;
                q.push_back(tp.queryProjectionRows(p));
                sinks.push_back(tp.sinkElements(p));
                wo_a.push_back(tp.groupedOutputRows(p));
                wo_b.push_back(tp.outputProjectionColumns(p));
                EXPECT_EQ(tp.outputProjectionColumns(p), tp.groupedOutputRows(p))
                    << "wo_b consumes exactly the wo_a outputs of its participant";
            }
            expectTiling(q, std::size_t{model.heads} * model.head_dim);
            expectTiling(sinks, model.heads);
            expectTiling(wo_a, std::size_t{model.o_groups} * model.o_rank);
            expectTiling(wo_b, std::size_t{model.o_groups} * model.o_rank);
        }
    }
    // The uneven release case named in the design: 3 participants own 24/24/16 heads.
    const auto three = DeepSeekV4TensorParallelGeometry::partition(releaseGeometry(), 3);
    EXPECT_EQ(three.shard(0).head_count, 24);
    EXPECT_EQ(three.shard(1).head_count, 24);
    EXPECT_EQ(three.shard(2).head_count, 16);
    EXPECT_EQ(three.queryProjectionRows(2), (DeepSeekV4Interval{48u * 512u, 16u * 512u}));
    EXPECT_EQ(three.groupedOutputRows(1), (DeepSeekV4Interval{3u * 1024u, 3u * 1024u}));
}

TEST(DeepSeekV4TensorParallelGeometry, PartitionRejectsWidthsOutsideTheGroupCount)
{
    const auto model = releaseGeometry();
    for (const int n : {0, -1, 9, 64})
        EXPECT_THROW((void)DeepSeekV4TensorParallelGeometry::partition(model, n), std::invalid_argument) << n;
    auto uneven = model;
    uneven.heads = 60; // not divisible into 8 groups
    EXPECT_THROW((void)DeepSeekV4TensorParallelGeometry::partition(uneven, 2), std::invalid_argument);
    const auto two = DeepSeekV4TensorParallelGeometry::partition(model, 2);
    EXPECT_THROW((void)two.shard(2), std::out_of_range);
    constexpr auto noImages = DeepSeekV4PromptImageLayout::None;
    EXPECT_THROW((void)deepSeekV4ParticipantArenaExtensionBytes(model, 0, 1, 64, 32768, noImages), std::invalid_argument);
    EXPECT_THROW((void)deepSeekV4ParticipantArenaExtensionBytes(model, 65, 8, 64, 32768, noImages), std::invalid_argument);
    EXPECT_THROW((void)deepSeekV4ParticipantArenaExtensionBytes(model, 64, 9, 64, 32768, noImages), std::invalid_argument);
}

/** @test Image roots follow the sealed --mmproj publication, never checkpoint capability alone. */
TEST(DeepSeekV4TensorParallelGeometry, DenseTextParticipantsDoNotReserveVisionRoots)
{
    const auto text = releaseGeometry();
    auto vision = text;
    vision.image_bank_rows = 2997;
    constexpr int rows = 512;
    for (const int context : {512, 32768, 1 << 20})
    {
        const auto imageBytes = sizeof(float) * vision.image_bank_rows * vision.hidden +
            sizeof(std::int32_t) * static_cast<std::size_t>(context);
        EXPECT_EQ(deepSeekV4ArenaExtensionBytes(vision, rows, context) -
                  deepSeekV4ArenaExtensionBytes(text, rows, context), imageBytes);
        for (const int width : {2, 3, 5})
        {
            const auto denseText = DeepSeekV4TensorParallelGeometry::partition(text, width);
            const auto denseVisionCheckpoint = DeepSeekV4TensorParallelGeometry::partition(vision, width);
            for (int p = 0; p < width; ++p)
            {
                constexpr auto none = PromptEmbeddingPeerPublication::None;
                constexpr auto rooted = PromptEmbeddingPeerPublication::RootedBroadcast;
                EXPECT_EQ(denseText.participantArenaExtensionBytes(p, rows, context, none),
                          denseVisionCheckpoint.participantArenaExtensionBytes(p, rows, context, none));
                // Every original member admits exactly one bank and one map.
                EXPECT_EQ(denseVisionCheckpoint.participantArenaExtensionBytes(p, rows, context, rooted) -
                          denseText.participantArenaExtensionBytes(p, rows, context, none), imageBytes);
                EXPECT_THROW((void)denseText.participantArenaExtensionBytes(p, rows, context, rooted), std::logic_error);
            }
        }
    }
    EXPECT_THROW((void)deepSeekV4PromptImageLayout(true, 1, PromptEmbeddingPeerPublication::RootedBroadcast),
                 std::logic_error);
    EXPECT_EQ(deepSeekV4PromptImageLayout(true, 1, PromptEmbeddingPeerPublication::None),
              DeepSeekV4PromptImageLayout::CheckpointBank);
    EXPECT_EQ(deepSeekV4PromptImageLayout(false, 1, PromptEmbeddingPeerPublication::None),
              DeepSeekV4PromptImageLayout::None);
}

TEST(DeepSeekV4TensorParallelGeometry, ParticipantArenaBOMIsExactForOneToFourParticipants)
{
    const auto model = releaseGeometry();
    const std::size_t hd = model.head_dim, rank = model.o_rank;
    for (const int rows : {1, 64, 512})
        for (const int context : {32768, 1 << 20})
        {
            const std::size_t whole = deepSeekV4ArenaExtensionBytes(model, rows, context);
            const DeepSeekV4AttentionShard wholeShard{0, 0, int(model.o_groups), 0, int(model.heads)};
            // DSV4_Q/ATTN/OA scale with the live head/group ownership and row
            // envelope. DSV4_ATTN_PARTIAL is different: one decode row, with
            // a complete physical head tile per chunk even for a partial shard.
            const auto rowScratch = [&](const DeepSeekV4AttentionShard &s) {
                return std::size_t(rows) * sizeof(float) *
                       (2 * std::size_t(s.head_count) * hd + std::size_t(s.group_count) * rank);
            };
            constexpr std::size_t tile = deepseek4::kDeepSeekV4SparseAttentionHeadTile;
            constexpr std::size_t chunks = deepseek4::kDeepSeekV4SparseAttentionChunks;
            const auto partialScratch = [&](const DeepSeekV4AttentionShard &s) {
                const std::size_t tiles = (std::size_t(s.head_count) + tile - 1) / tile;
                return sizeof(float) * tiles * tile * chunks * (2 + hd);
            };
            const std::size_t replicated = whole - rowScratch(wholeShard) - partialScratch(wholeShard);
            for (int n = 1; n <= 4; ++n)
            {
                SCOPED_TRACE(::testing::Message() << "rows=" << rows << " context=" << context << " N=" << n);
                const auto tp = DeepSeekV4TensorParallelGeometry::partition(model, n);
                std::size_t total = 0, totalPartials = 0;
                for (int p = 0; p < n; ++p)
                {
                    const auto &shard = tp.shard(p);
                    const std::size_t partial = partialScratch(shard);
                    const std::size_t bytes = tp.participantArenaExtensionBytes(p, rows, context, PromptEmbeddingPeerPublication::None);
                    EXPECT_EQ(bytes, replicated + rowScratch(shard) + partial)
                        << "replicated banks and participant-local row and split-decode scratch";
                    total += bytes;
                    totalPartials += partial;
                    // Replicated banks: context growth equals single-device growth.
                    EXPECT_EQ(tp.participantArenaExtensionBytes(p, rows, 1 << 20, PromptEmbeddingPeerPublication::None) -
                                  tp.participantArenaExtensionBytes(p, rows, 32768, PromptEmbeddingPeerPublication::None),
                              deepSeekV4ArenaExtensionBytes(model, rows, 1 << 20) -
                                  deepSeekV4ArenaExtensionBytes(model, rows, 32768));
                }
                if (n == 1) EXPECT_EQ(total, whole) << "one participant is the existing inventory";
                EXPECT_EQ(total, std::size_t(n) * replicated + rowScratch(wholeShard) + totalPartials);
                if (n == 3)
                    EXPECT_GT(totalPartials, partialScratch(wholeShard)) << "24/24/16 heads require 2/2/1 native tiles";
            }
        }
    // Replicated packed pools per participant: 21 * (584/4 + 68/4) + 20 * 584/128 bytes per token.
    EXPECT_EQ(deepSeekV4PersistentPoolBytes(model, 1 << 20), 3684958208ull);
}

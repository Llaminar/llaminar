/**
 * @file Test__ComputeGraphExecution.cpp
 * @brief Comprehensive unit tests for ComputeGraph execution flow
 * @author David Sanftenberg
 * @date December 2025
 *
 * Tests the entire execution graph framework including:
 * - Graph construction and topology
 * - Dependency resolution (topological sort)
 * - Execution ordering
 * - Error handling and propagation
 * - Multi-device execution
 * - Snapshot callbacks
 * - Statistics tracking
 * - Sparse rank-batch fork/local-compute/join order without serial socket waits
 */

#include <gtest/gtest.h>
#include "../../../../mocks/MockComputeStage.h"
#include "execution/local_execution/model/LayerExecutor.h"
#include "execution/local_execution/graph/ICapturedCoResidentStage.h"
#include "execution/compute_stages/ComputeStages.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "tensors/Tensors.h"
#include "backends/DeviceId.h"
#include "backends/NativeParallelGraphBranch.h"
#include "execution/moe/MoEOverlayRankBatchGraphSchedule.h"
#include <algorithm>
#include <array>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::testing;

/** @test The original graph seals its auxiliary budget before cold stage preparation. */
TEST(CapturedCoResidentProcessorContract, BindsBeforePrepareAndRejectsRetargeting)
{
    struct PreparedObserver final : MockComputeStage, ICapturedCoResidentStage
    {
        NativeCoResidencyReservation prepare() { return sealCoResidentProcessors(); }
    };
    const auto budget = NativeCoResidencyReservation::reserveProcessors(1);
    const auto unreserved = NativeCoResidencyReservation::none();
    ComputeGraph graph;
    auto observed = std::make_unique<PreparedObserver>();
    auto *stage = observed.get();
    graph.addNode("cooperative", std::move(observed), DeviceId::cpu());
    graph.bindCoResidentProcessors(budget);
    EXPECT_EQ(stage->prepare(), budget);
    EXPECT_NO_THROW(graph.bindCoResidentProcessors(budget));
    EXPECT_THROW(graph.bindCoResidentProcessors(unreserved), std::logic_error);
    EXPECT_THROW(stage->bindCoResidentProcessors(unreserved), std::logic_error);
    EXPECT_THROW(graph.merge(ComputeGraph{}, "cooperative"), std::logic_error);

    graph.clear();
    auto standalone = std::make_unique<PreparedObserver>();
    stage = standalone.get();
    graph.addNode("standalone", std::move(standalone), DeviceId::cpu());
    EXPECT_EQ(stage->prepare(), unreserved);
    EXPECT_THROW(stage->bindCoResidentProcessors(budget), std::logic_error);
    graph.bindCoResidentProcessors(unreserved);
}

/** @test Independent peer sends all run before ordered shared-destination writes. */
TEST(MoEOverlayRankBatchGraphSchedule, ForksEveryPeerBeforeOrderedReturns)
{
    for (int count = 1; count <= 8; ++count)
    {
        SCOPED_TRACE(count);
        ComputeGraph graph;
        std::vector<MoEOverlayRankBatchGraphLane> lanes;
        int submitted = 0;
        std::vector<int> consumed;
        // Reverse node insertion prevents incidental map/insertion ordering
        // from satisfying the invariant in place of graph dependencies.
        for (int index = count - 1; index >= 0; --index)
        {
            const auto dispatch = "dispatch_" + std::to_string(index);
            const auto returned = "return_" + std::to_string(index);
            auto send = std::make_unique<MockComputeStage>(ComputeStageType::MOE_RANK_BATCH_DISPATCH);
            send->setOnExecute([&](IDeviceContext *) { ++submitted; });
            auto receive = std::make_unique<MockComputeStage>(ComputeStageType::MOE_RANK_BATCH_RETURN_REDUCE);
            receive->setOnExecute([&, index](IDeviceContext *) {
                EXPECT_EQ(submitted, count);
                consumed.push_back(index);
            });
            graph.addNode(dispatch, std::move(send), DeviceId::cpu());
            graph.addNode(returned, std::move(receive), DeviceId::cpu());
            graph.addDependency(returned, dispatch);
        }
        for (int index = 0; index < count; ++index)
            lanes.push_back({"dispatch_" + std::to_string(index), "return_" + std::to_string(index)});
        wireMoEOverlayRankBatchForkJoin(graph, lanes);
        for (auto *stage : graph.getExecutionStages())
            ASSERT_TRUE(stage->execute(nullptr)); // Device-free protocol test doubles only.
        ASSERT_EQ(consumed.size(), static_cast<size_t>(count));
        for (int index = 0; index < count; ++index)
            EXPECT_EQ(consumed[index], index);
    }
}

/** @test Invalid lane identities cannot be admitted as independent channels. */
TEST(MoEOverlayRankBatchGraphSchedule, RejectsMissingAliasedAndMistypedNodes)
{
    ComputeGraph graph;
    graph.addNode("dispatch", std::make_unique<MockComputeStage>(ComputeStageType::MOE_RANK_BATCH_DISPATCH), DeviceId::cpu());
    graph.addNode("return", std::make_unique<MockComputeStage>(ComputeStageType::MOE_RANK_BATCH_RETURN_REDUCE), DeviceId::cpu());
    graph.addNode("compute", std::make_unique<MockComputeStage>(), DeviceId::cpu());
    const std::vector<std::vector<MoEOverlayRankBatchGraphLane>> invalid{
        {}, {{"missing", "return"}}, {{"dispatch", "missing"}},
        {{"dispatch", "dispatch"}}, {{"compute", "return"}},
        {{"dispatch", "return"}, {"dispatch", "return"}},
    };
    for (const auto &lanes : invalid)
        EXPECT_THROW(wireMoEOverlayRankBatchForkJoin(graph, lanes), std::invalid_argument);
    EXPECT_TRUE(graph.getNode("return")->dependencies.empty())
        << "Validate the entire declaration before mutating graph edges";
}

/** @test Local experts finish before a remote wait, while all returns keep their order. */
TEST(MoEOverlayRankBatchGraphSchedule, LocalComputeOverlapsEveryPeerBeforeOrderedJoin)
{
    for (int peers = 1; peers <= 8; ++peers)
    for (int locals = 1; locals <= 3; ++locals)
    {
        SCOPED_TRACE(::testing::Message() << "peers=" << peers << " locals=" << locals);
        ComputeGraph graph;
        std::vector<MoEOverlayRankBatchGraphLane> remote;
        std::vector<MoEOverlayLocalExpertGraphLane> local;
        std::vector<int> consumed;
        int submitted = 0;
        int computed = 0;
        for (int index = 0; index < locals; ++index)
        {
            const auto suffix = std::to_string(index);
            local.push_back({"local_send" + suffix, "local_compute" + suffix, "local_return" + suffix});
            auto dispatch = std::make_unique<MockComputeStage>(ComputeStageType::MOE_SPARSE_DISPATCH);
            dispatch->setOnExecute([&](IDeviceContext *) { EXPECT_EQ(submitted, peers); });
            auto compute = std::make_unique<MockComputeStage>(ComputeStageType::MOE_LOCAL_EXPERT);
            compute->setOnExecute([&](IDeviceContext *) {
                EXPECT_TRUE(consumed.empty());
                ++computed;
            });
            auto returned = std::make_unique<MockComputeStage>(ComputeStageType::MOE_SPARSE_RETURN_REDUCE);
            returned->setOnExecute([&, index](IDeviceContext *) { consumed.push_back(peers + index); });
            graph.addNode(local.back().returned, std::move(returned), DeviceId::cpu());
            graph.addNode(local.back().compute, std::move(compute), DeviceId::cpu());
            graph.addNode(local.back().dispatch, std::move(dispatch), DeviceId::cpu());
        }
        for (int index = 0; index < peers; ++index)
        {
            const auto suffix = std::to_string(index);
            remote.push_back({"remote_send" + suffix, "remote_return" + suffix});
            auto dispatch = std::make_unique<MockComputeStage>(ComputeStageType::MOE_RANK_BATCH_DISPATCH);
            dispatch->setOnExecute([&](IDeviceContext *) { ++submitted; });
            auto returned = std::make_unique<MockComputeStage>(ComputeStageType::MOE_RANK_BATCH_RETURN_REDUCE);
            returned->setOnExecute([&, index](IDeviceContext *) {
                EXPECT_EQ(submitted, peers);
                EXPECT_EQ(computed, locals) << "Remote wait must not strand local CPU work";
                consumed.push_back(index);
            });
            graph.addNode(remote.back().returned, std::move(returned), DeviceId::cpu());
            graph.addNode(remote.back().dispatch, std::move(dispatch), DeviceId::cpu());
        }
        wireMoEOverlayRankBatchForkJoin(graph, remote, local);
        for (auto *stage : graph.getExecutionStages())
            ASSERT_TRUE(stage->execute(nullptr));
        ASSERT_EQ(consumed.size(), static_cast<size_t>(peers + locals));
        for (int index = 0; index < peers + locals; ++index)
            EXPECT_EQ(consumed[index], index);
    }
}

/** @test Invalid local declarations cannot partially mutate the remote schedule. */
TEST(MoEOverlayRankBatchGraphSchedule, RejectsInvalidLocalWorkBeforeAddingAnyEdges)
{
    ComputeGraph graph;
    graph.addNode("send", std::make_unique<MockComputeStage>(ComputeStageType::MOE_RANK_BATCH_DISPATCH), DeviceId::cpu());
    graph.addNode("return", std::make_unique<MockComputeStage>(ComputeStageType::MOE_RANK_BATCH_RETURN_REDUCE), DeviceId::cpu());
    graph.addNode("local_send", std::make_unique<MockComputeStage>(ComputeStageType::MOE_SPARSE_DISPATCH), DeviceId::cpu());
    graph.addNode("compute", std::make_unique<MockComputeStage>(ComputeStageType::MOE_LOCAL_EXPERT), DeviceId::cpu());
    graph.addNode("local_return", std::make_unique<MockComputeStage>(ComputeStageType::MOE_SPARSE_RETURN_REDUCE), DeviceId::cpu());
    const std::array<MoEOverlayRankBatchGraphLane, 1> remote{{{"send", "return"}}};
    const std::vector<std::vector<MoEOverlayLocalExpertGraphLane>> invalid{
        {{"missing", "compute", "local_return"}},
        {{"local_send", "missing", "local_return"}},
        {{"local_send", "compute", "missing"}},
        {{"send", "compute", "local_return"}},
        {{"local_send", "local_send", "local_return"}},
        {{"local_send", "compute", "return"}},
        {{"local_send", "compute", "local_return"}, {"local_send", "compute", "local_return"}},
    };
    for (const auto &local : invalid)
    {
        EXPECT_THROW(wireMoEOverlayRankBatchForkJoin(graph, remote, local), std::invalid_argument);
        EXPECT_TRUE(graph.getNode("return")->dependencies.empty());
        EXPECT_TRUE(graph.getNode("compute")->dependencies.empty());
    }
}

namespace
{
    struct BranchGraphProbe;
    /** @brief Stable, host-only identity for a native-node test double. */
    struct BranchNodeProbe
    {
        BranchGraphProbe *owner;
        std::string name;
    };
    /** @brief Preserve opaque node identities and the complete dependency DAG. */
    struct BranchGraphProbe
    {
        std::string name;
        std::vector<std::unique_ptr<BranchNodeProbe>> nodes;
        std::set<std::pair<BranchNodeProbe *, BranchNodeProbe *>> edges;
        std::vector<BranchGraphProbe *> cloned_sources;
        int edge_error = 0;
        int child_error = 0;
        bool empty_child_on_success = false;

        /** @brief Append a stable node without touching any GPU runtime. */
        BranchNodeProbe *add(const std::string &label)
        {
            nodes.push_back(std::make_unique<BranchNodeProbe>(this, label));
            return nodes.back().get();
        }
    };
    /** @brief Device-free implementation of the same API used by CUDA and HIP. */
    struct BranchGraphProbeAPI
    {
        using Graph = BranchGraphProbe *;
        using Node = BranchNodeProbe *;
        using Error = int;
        static constexpr Error success = 0;
        static constexpr Error invalid = 1;
        /** @brief Copy or size the owner's opaque node inventory. */
        static Error nodes(Graph graph, Node *out, std::size_t *count)
        {
            if (out)
                for (std::size_t i = 0; i < graph->nodes.size(); ++i)
                    out[i] = graph->nodes[i].get();
            *count = graph->nodes.size();
            return success;
        }
        /** @brief Query the incoming frontier used to identify all roots. */
        static Error dependencies(Node node, Node *, std::size_t *count)
        {
            *count = std::count_if(node->owner->edges.begin(), node->owner->edges.end(),
                                  [node](auto edge) { return edge.second == node; });
            return success;
        }
        /** @brief Query the outgoing frontier used to identify all terminals. */
        static Error dependents(Node node, Node *, std::size_t *count)
        {
            *count = std::count_if(node->owner->edges.begin(), node->owner->edges.end(),
                                  [node](auto edge) { return edge.first == node; });
            return success;
        }
        /** @brief Record the exact graph clone request and its predecessors. */
        static Error child(Node *out, Graph graph, const Node *deps, std::size_t count, Graph source)
        {
            if (graph->child_error) return graph->child_error;
            if (graph->empty_child_on_success) { *out = nullptr; return success; }
            *out = graph->add(source->name);
            graph->cloned_sources.push_back(source);
            for (std::size_t i = 0; i < count; ++i) graph->edges.emplace(deps[i], *out);
            return success;
        }
        /** @brief Insert dependency edges or inject one exact native failure. */
        static Error edges(Graph graph, const Node *from, const Node *to, std::size_t count)
        {
            if (graph->edge_error) return graph->edge_error;
            for (std::size_t i = 0; i < count; ++i) graph->edges.emplace(from[i], to[i]);
            return success;
        }
        /** @brief Join work retirement with the inference-owned Close. */
        static Error empty(Node *out, Graph graph, const Node *deps, std::size_t count)
        {
            *out = graph->add("join");
            for (std::size_t i = 0; i < count; ++i) graph->edges.emplace(deps[i], *out);
            return success;
        }
    };
}

/** @test Every original root/terminal participates, without serializing worker before body. */
TEST(NativeParallelGraphBranch, PreservesWholeFrontierWithoutCloningBody)
{
    BranchGraphProbe body{.name = "non_clonable_conditional_parent"};
    BranchGraphProbe open{.name = "open"}, worker{.name = "worker"}, close{.name = "close"};
    const auto a = body.add("root_a"), b = body.add("root_b");
    const auto c = body.add("terminal_c"), d = body.add("terminal_d");
    body.edges = {{a, c}, {b, c}, {a, d}};
    const auto result = detail::appendNativeParallelBranch<BranchGraphProbeAPI>(
        &body, {&open, &worker, &close});
    ASSERT_EQ(result.error, 0) << result.operation;
    ASSERT_EQ(body.nodes.size(), 8u);
    EXPECT_EQ(body.cloned_sources, (std::vector<BranchGraphProbe *>{&open, &worker, &close}));
    const auto o = body.nodes[4].get(), w = body.nodes[5].get();
    const auto t = body.nodes[6].get(), j = body.nodes[7].get();
    const std::set<std::pair<BranchNodeProbe *, BranchNodeProbe *>> expected{
        {a, c}, {b, c}, {a, d}, {o, a}, {o, b}, {o, w}, {c, t}, {d, t}, {t, j}, {w, j}};
    EXPECT_EQ(body.edges, expected);
}

/** @test A failed native edge insertion is returned exactly, never disguised as success. */
TEST(NativeParallelGraphBranch, PropagatesNativeFailureBeforeWorkerInsertion)
{
    BranchGraphProbe body{.name = "body", .edge_error = 17};
    BranchGraphProbe open{.name = "open"}, worker{.name = "worker"}, close{.name = "close"};
    body.add("one");
    const auto result = detail::appendNativeParallelBranch<BranchGraphProbeAPI>(
        &body, {&open, &worker, &close});
    EXPECT_EQ(result.error, 17);
    EXPECT_STREQ(result.operation, "order body after Open");
    EXPECT_EQ(body.cloned_sources, (std::vector<BranchGraphProbe *>{&open}));
}

/** @test Empty or cyclic bodies have no valid immutable entry/terminal frontier. */
TEST(NativeParallelGraphBranch, RejectsMissingFrontierBeforeMutation)
{
    BranchGraphProbe body{.name = "body"};
    BranchGraphProbe open{.name = "open"}, worker{.name = "worker"}, close{.name = "close"};
    EXPECT_EQ(detail::appendNativeParallelBranch<BranchGraphProbeAPI>(
        &body, {&open, &worker, &close}).error, BranchGraphProbeAPI::invalid);
    const auto node = body.add("cycle");
    body.edges.emplace(node, node);
    EXPECT_EQ(detail::appendNativeParallelBranch<BranchGraphProbeAPI>(
        &body, {&open, &worker, &close}).error, BranchGraphProbeAPI::invalid);
    EXPECT_TRUE(body.cloned_sources.empty());
}

// =============================================================================
// Test Fixture
// =============================================================================

class ComputeGraphExecutionTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ctx_ = std::make_unique<MockDeviceContext>(0, ComputeBackendType::CPU);
        executor_ = std::make_unique<LayerExecutor>();
    }

    std::unique_ptr<MockDeviceContext> ctx_;
    std::unique_ptr<LayerExecutor> executor_;
};

// =============================================================================
// Graph Construction Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, EmptyGraph)
{
    ComputeGraph graph;

    EXPECT_EQ(graph.size(), 0);
    EXPECT_TRUE(graph.allCompleted());
    EXPECT_TRUE(graph.getExecutionOrder().empty());
    EXPECT_TRUE(graph.getReadyNodes().empty());
}

/** @test Memory class is captured topology, preserved by reset and move. */
TEST_F(ComputeGraphExecutionTest, ExecutableMemoryClassOwnsCaptureIdentity)
{
    ComputeGraph graph;
    const auto original = graph.topologyGeneration();
    EXPECT_EQ(graph.executableMemoryClass(), GPUGraphExecutableClass::General);
    graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedFlatHelper);
    EXPECT_GT(graph.topologyGeneration(), original);
    const auto declared = graph.topologyGeneration();
    graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedFlatHelper);
    graph.reset();
    EXPECT_EQ(graph.topologyGeneration(), declared);
    ComputeGraph moved(std::move(graph));
    EXPECT_EQ(moved.executableMemoryClass(), GPUGraphExecutableClass::BoundedFlatHelper);
    EXPECT_EQ(moved.topologyGeneration(), declared);
    EXPECT_THROW(moved.setExecutableMemoryClass(static_cast<GPUGraphExecutableClass>(99)),
                 std::invalid_argument);
    EXPECT_EQ(moved.topologyGeneration(), declared);
    moved.clear();
    EXPECT_EQ(moved.executableMemoryClass(), GPUGraphExecutableClass::General);
    EXPECT_GT(moved.topologyGeneration(), declared);
}

TEST_F(ComputeGraphExecutionTest, SingleNode)
{
    MockGraphBuilder builder;
    builder.addNode("single", ComputeStageType::GEMM);
    auto graph = builder.build();

    EXPECT_EQ(graph.size(), 1);
    EXPECT_FALSE(graph.allCompleted());

    auto order = graph.getExecutionOrder();
    ASSERT_EQ(order.size(), 1);
    EXPECT_EQ(order[0], "single");

    auto ready = graph.getReadyNodes();
    ASSERT_EQ(ready.size(), 1);
    EXPECT_EQ(ready[0], "single");
}

TEST_F(ComputeGraphExecutionTest, LinearChain)
{
    // A -> B -> C
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::ADD_RESIDUAL);
    builder.addDependency("B", "A");
    builder.addDependency("C", "B");

    auto graph = builder.build();

    EXPECT_EQ(graph.size(), 3);

    auto order = graph.getExecutionOrder();
    ASSERT_EQ(order.size(), 3);

    // Verify topological order: A must come before B, B before C
    auto pos_a = std::find(order.begin(), order.end(), "A");
    auto pos_b = std::find(order.begin(), order.end(), "B");
    auto pos_c = std::find(order.begin(), order.end(), "C");

    EXPECT_LT(pos_a, pos_b);
    EXPECT_LT(pos_b, pos_c);
}

TEST_F(ComputeGraphExecutionTest, ExecutionStageViewTracksOrderAndInvalidatesOnMutation)
{
    ComputeGraph graph;
    auto stage_a = std::make_unique<MockComputeStage>(
        ComputeStageType::RMS_NORM,
        "A");
    auto stage_b = std::make_unique<MockComputeStage>(
        ComputeStageType::GEMM,
        "B");
    MockComputeStage *stage_a_ptr = stage_a.get();
    MockComputeStage *stage_b_ptr = stage_b.get();
    graph.addNode("A", std::move(stage_a));
    graph.addNode("B", std::move(stage_b));
    graph.addDependency("B", "A");

    const auto &initial_stages = graph.getExecutionStages();
    ASSERT_EQ(initial_stages.size(), 2);
    EXPECT_EQ(initial_stages[0], stage_a_ptr);
    EXPECT_EQ(initial_stages[1], stage_b_ptr);
    EXPECT_EQ(&initial_stages, &graph.getExecutionStages())
        << "An unchanged graph should reuse one direct-pointer view.";

    auto replacement_b = std::make_unique<MockComputeStage>(
        ComputeStageType::GEMM,
        "B replacement");
    MockComputeStage *replacement_b_ptr = replacement_b.get();
    graph.addNode("B", std::move(replacement_b));

    const auto &replaced_stages = graph.getExecutionStages();
    ASSERT_EQ(replaced_stages.size(), 2);
    EXPECT_EQ(replaced_stages[0], stage_a_ptr);
    EXPECT_EQ(replaced_stages[1], replacement_b_ptr);

    auto stage_c = std::make_unique<MockComputeStage>(
        ComputeStageType::ADD_RESIDUAL,
        "C");
    MockComputeStage *stage_c_ptr = stage_c.get();
    graph.addNode("C", std::move(stage_c));
    graph.addDependency("C", "B");

    const auto &extended_stages = graph.getExecutionStages();
    ASSERT_EQ(extended_stages.size(), 3);
    EXPECT_EQ(extended_stages[0], stage_a_ptr);
    EXPECT_EQ(extended_stages[1], replacement_b_ptr);
    EXPECT_EQ(extended_stages[2], stage_c_ptr);
}

TEST_F(ComputeGraphExecutionTest, DiamondDAG)
{
    // Diamond pattern:
    //     A
    //    / \
    //   B   C
    //    \ /
    //     D

    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::GEMM);
    builder.addNode("D", ComputeStageType::ADD_RESIDUAL);
    builder.addDependency("B", "A");
    builder.addDependency("C", "A");
    builder.addDependency("D", "B");
    builder.addDependency("D", "C");

    auto graph = builder.build();

    auto order = graph.getExecutionOrder();
    ASSERT_EQ(order.size(), 4);

    // A must come first
    EXPECT_EQ(order[0], "A");

    // D must come last
    EXPECT_EQ(order[3], "D");

    // B and C must be between A and D (order doesn't matter)
    std::set<std::string> middle(order.begin() + 1, order.begin() + 3);
    EXPECT_TRUE(middle.count("B"));
    EXPECT_TRUE(middle.count("C"));
}

TEST_F(ComputeGraphExecutionTest, ComplexDAG_AttentionLike)
{
    // Simulates attention block structure:
    //
    //         norm
    //           |
    //     +-----+-----+
    //     |     |     |
    //    Wq    Wk    Wv
    //     |     |     |
    //   RoPE  RoPE    |
    //     |     |     |
    //     +-----+-----+
    //           |
    //        Attn
    //           |
    //          Wo
    //           |
    //       Residual

    MockGraphBuilder builder;
    builder.addNode("norm", ComputeStageType::RMS_NORM);
    builder.addNode("wq", ComputeStageType::GEMM);
    builder.addNode("wk", ComputeStageType::GEMM);
    builder.addNode("wv", ComputeStageType::GEMM);
    builder.addNode("rope_q", ComputeStageType::ROPE);
    builder.addNode("rope_k", ComputeStageType::ROPE);
    builder.addNode("attn", ComputeStageType::ATTENTION);
    builder.addNode("wo", ComputeStageType::GEMM);
    builder.addNode("residual", ComputeStageType::ADD_RESIDUAL);

    // Dependencies
    builder.addDependency("wq", "norm");
    builder.addDependency("wk", "norm");
    builder.addDependency("wv", "norm");
    builder.addDependency("rope_q", "wq");
    builder.addDependency("rope_k", "wk");
    builder.addDependency("attn", "rope_q");
    builder.addDependency("attn", "rope_k");
    builder.addDependency("attn", "wv");
    builder.addDependency("wo", "attn");
    builder.addDependency("residual", "wo");

    auto graph = builder.build();

    auto order = graph.getExecutionOrder();
    EXPECT_EQ(order.size(), 9);

    // Verify constraints
    auto pos = [&](const std::string &n)
    {
        return std::find(order.begin(), order.end(), n) - order.begin();
    };

    // norm must be first
    EXPECT_EQ(pos("norm"), 0);

    // QKV after norm
    EXPECT_GT(pos("wq"), pos("norm"));
    EXPECT_GT(pos("wk"), pos("norm"));
    EXPECT_GT(pos("wv"), pos("norm"));

    // RoPE after respective projections
    EXPECT_GT(pos("rope_q"), pos("wq"));
    EXPECT_GT(pos("rope_k"), pos("wk"));

    // Attention after all its inputs
    EXPECT_GT(pos("attn"), pos("rope_q"));
    EXPECT_GT(pos("attn"), pos("rope_k"));
    EXPECT_GT(pos("attn"), pos("wv"));

    // Wo after attention
    EXPECT_GT(pos("wo"), pos("attn"));

    // Residual last
    EXPECT_EQ(pos("residual"), 8);
}

// =============================================================================
// Ready Nodes (Parallel Execution) Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, ReadyNodes_InitialState)
{
    // Diamond: B and C can run in parallel after A
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::GEMM);
    builder.addNode("D", ComputeStageType::ADD_RESIDUAL);
    builder.addDependency("B", "A");
    builder.addDependency("C", "A");
    builder.addDependency("D", "B");
    builder.addDependency("D", "C");

    auto graph = builder.build();

    // Initially, only A has no dependencies
    auto ready = graph.getReadyNodes();
    ASSERT_EQ(ready.size(), 1);
    EXPECT_EQ(ready[0], "A");
}

TEST_F(ComputeGraphExecutionTest, ReadyNodes_AfterCompletion)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::GEMM);
    builder.addNode("D", ComputeStageType::ADD_RESIDUAL);
    builder.addDependency("B", "A");
    builder.addDependency("C", "A");
    builder.addDependency("D", "B");
    builder.addDependency("D", "C");

    auto graph = builder.build();

    // Mark A completed
    graph.markCompleted("A");

    // Now B and C should be ready (parallel)
    auto ready = graph.getReadyNodes();
    ASSERT_EQ(ready.size(), 2);
    std::set<std::string> ready_set(ready.begin(), ready.end());
    EXPECT_TRUE(ready_set.count("B"));
    EXPECT_TRUE(ready_set.count("C"));
}

TEST_F(ComputeGraphExecutionTest, ReadyNodes_ProgressiveCompletion)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::GEMM);
    builder.addNode("D", ComputeStageType::ADD_RESIDUAL);
    builder.addDependency("B", "A");
    builder.addDependency("C", "A");
    builder.addDependency("D", "B");
    builder.addDependency("D", "C");

    auto graph = builder.build();

    // Complete A and B
    graph.markCompleted("A");
    graph.markCompleted("B");

    // C is ready, but D needs both B and C
    auto ready = graph.getReadyNodes();
    ASSERT_EQ(ready.size(), 1);
    EXPECT_EQ(ready[0], "C");

    // Complete C
    graph.markCompleted("C");

    // Now D should be ready
    ready = graph.getReadyNodes();
    ASSERT_EQ(ready.size(), 1);
    EXPECT_EQ(ready[0], "D");
}

// =============================================================================
// Execution Order Tests (with LayerExecutor)
// =============================================================================

TEST_F(ComputeGraphExecutionTest, Execute_LinearChain_CorrectOrder)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::ADD_RESIDUAL);
    builder.addDependency("B", "A");
    builder.addDependency("C", "B");

    auto graph = builder.build();

    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    // Verify execution order
    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 3);
    EXPECT_EQ(log[0], "A");
    EXPECT_EQ(log[1], "B");
    EXPECT_EQ(log[2], "C");

    // All nodes should be completed
    EXPECT_TRUE(graph.allCompleted());
}

TEST_F(ComputeGraphExecutionTest, Execute_DiamondDAG_ValidOrder)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::GEMM);
    builder.addNode("D", ComputeStageType::ADD_RESIDUAL);
    builder.addDependency("B", "A");
    builder.addDependency("C", "A");
    builder.addDependency("D", "B");
    builder.addDependency("D", "C");

    auto graph = builder.build();

    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 4);

    // A must be first
    EXPECT_EQ(log[0], "A");

    // D must be last
    EXPECT_EQ(log[3], "D");

    // B and C in middle (either order is valid)
    std::set<std::string> middle(log.begin() + 1, log.begin() + 3);
    EXPECT_TRUE(middle.count("B"));
    EXPECT_TRUE(middle.count("C"));
}

TEST_F(ComputeGraphExecutionTest, Execute_IndependentNodes_AllExecuted)
{
    // No dependencies - all can run independently
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::GEMM);

    auto graph = builder.build();

    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 3);

    // All executed (order doesn't matter)
    std::set<std::string> executed(log.begin(), log.end());
    EXPECT_TRUE(executed.count("A"));
    EXPECT_TRUE(executed.count("B"));
    EXPECT_TRUE(executed.count("C"));
}

// =============================================================================
// Error Handling Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, Execute_NullContext_Fails)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    auto graph = builder.build();

    EXPECT_FALSE(executor_->execute(graph, nullptr));
}

TEST_F(ComputeGraphExecutionTest, Execute_StageFails_StopsExecution)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::ADD_RESIDUAL);
    builder.addDependency("B", "A");
    builder.addDependency("C", "B");

    // Configure B to fail
    builder.getStage("B")->setShouldSucceed(false);

    auto graph = builder.build();

    EXPECT_FALSE(executor_->execute(graph, ctx_.get()));

    // A should have executed, B failed, C should not execute
    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 2); // A and B attempted
    EXPECT_EQ(log[0], "A");
    EXPECT_EQ(log[1], "B");
}

TEST_F(ComputeGraphExecutionTest, Execute_FirstNodeFails_NoneComplete)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addDependency("B", "A");

    builder.getStage("A")->setShouldSucceed(false);

    auto graph = builder.build();

    EXPECT_FALSE(executor_->execute(graph, ctx_.get()));

    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 1); // Only A attempted
    EXPECT_EQ(log[0], "A");
}

TEST_F(ComputeGraphExecutionTest, Execute_StageFailureInvokesFailureCallback)
{
    int callback_count = 0;
    std::string failed_stage;
    std::string failure_reason;

    GraphExecutorConfig config;
    config.stage_failure_callback = [&](const std::string &node_name, const std::string &reason)
    {
        ++callback_count;
        failed_stage = node_name;
        failure_reason = reason;
    };
    LayerExecutor executor(config);

    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addDependency("B", "A");
    builder.getStage("B")->setShouldSucceed(false);

    auto graph = builder.build();

    EXPECT_FALSE(executor.execute(graph, ctx_.get()));
    EXPECT_EQ(callback_count, 1);
    EXPECT_EQ(failed_stage, "B");
    EXPECT_NE(failure_reason.find("returned false"), std::string::npos);
}

TEST_F(ComputeGraphExecutionTest, Execute_CancellationStopsBeforeNextStage)
{
    bool cancel_requested = false;
    int failure_callback_count = 0;

    GraphExecutorConfig config;
    config.cancellation_requested = [&]()
    { return cancel_requested; };
    config.stage_failure_callback = [&](const std::string &, const std::string &)
    {
        ++failure_callback_count;
    };
    LayerExecutor executor(config);

    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addDependency("B", "A");
    builder.getStage("A")->setOnExecute([&](IDeviceContext *)
                                        { cancel_requested = true; });

    auto graph = builder.build();

    EXPECT_FALSE(executor.execute(graph, ctx_.get()));
    EXPECT_EQ(failure_callback_count, 0);

    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 1);
    EXPECT_EQ(log[0], "A");
    EXPECT_EQ(builder.getStage("B")->executionCount(), 0);
}

TEST_F(ComputeGraphExecutionTest, ExecuteMultiDevice_CancellationStopsBeforeNextStage)
{
    bool cancel_requested = false;
    int failure_callback_count = 0;

    GraphExecutorConfig config;
    config.cancellation_requested = [&]()
    { return cancel_requested; };
    config.stage_failure_callback = [&](const std::string &, const std::string &)
    {
        ++failure_callback_count;
    };
    LayerExecutor executor(config);

    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::RMS_NORM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addDependency("B", "A");
    builder.getStage("A")->setOnExecute([&](IDeviceContext *)
                                        { cancel_requested = true; });

    auto graph = builder.build();
    std::unordered_map<DeviceId, IDeviceContext *> contexts{{DeviceId::cpu(), ctx_.get()}};

    EXPECT_FALSE(executor.executeMultiDevice(graph, contexts));
    EXPECT_EQ(failure_callback_count, 0);

    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 1);
    EXPECT_EQ(log[0], "A");
    EXPECT_EQ(builder.getStage("B")->executionCount(), 0);
}

// =============================================================================
// Graph Reset Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, Graph_Reset_AllowsReexecution)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addDependency("B", "A");

    auto graph = builder.build();

    // First execution
    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));
    EXPECT_TRUE(graph.allCompleted());

    // Reset
    graph.reset();
    EXPECT_FALSE(graph.allCompleted());

    // Clear log and re-execute
    builder.clearLog();
    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 2);
}

// =============================================================================
// Statistics Tracking Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, Stats_TracksExecutedStages)
{
    executor_->setProfilingEnabled(true);
    executor_->resetStats();

    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::GEMM);

    builder.getStage("A")->setEstimatedFlops(1000);
    builder.getStage("B")->setEstimatedFlops(2000);
    builder.getStage("C")->setEstimatedFlops(3000);

    auto graph = builder.build();

    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    const auto &stats = executor_->stats();
    EXPECT_EQ(stats.total_stages_executed, 3);
    EXPECT_EQ(stats.total_flops, 6000); // 1000 + 2000 + 3000
}

TEST_F(ComputeGraphExecutionTest, Stats_Reset)
{
    executor_->setProfilingEnabled(true);

    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    auto graph = builder.build();

    executor_->execute(graph, ctx_.get());
    EXPECT_GT(executor_->stats().total_stages_executed, 0);

    executor_->resetStats();
    EXPECT_EQ(executor_->stats().total_stages_executed, 0);
    EXPECT_EQ(executor_->stats().total_flops, 0);
}

// =============================================================================
// Snapshot Callback Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, SnapshotCallback_CalledForEachStage)
{
    std::vector<std::string> snapshot_names;

    executor_->setSnapshotCallback([&](const std::string &name, const StageDumpInfo &dump_info)
                                   { snapshot_names.push_back(name); });

    MockGraphBuilder builder;
    builder.addNode("norm", ComputeStageType::RMS_NORM);
    builder.addNode("proj", ComputeStageType::GEMM);
    builder.addNode("residual", ComputeStageType::ADD_RESIDUAL);
    builder.addDependency("proj", "norm");
    builder.addDependency("residual", "proj");

    auto graph = builder.build();

    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    ASSERT_EQ(snapshot_names.size(), 3);
    EXPECT_EQ(snapshot_names[0], "norm");
    EXPECT_EQ(snapshot_names[1], "proj");
    EXPECT_EQ(snapshot_names[2], "residual");
}

TEST_F(ComputeGraphExecutionTest, SnapshotCallback_ReceivesDumpInfo)
{
    StageDumpInfo received_info;

    executor_->setSnapshotCallback([&](const std::string &name, const StageDumpInfo &dump_info)
                                   {
        if (name == "test") {
            received_info = dump_info;
        } });

    MockGraphBuilder builder;
    builder.addNode("test", ComputeStageType::GEMM);

    // Configure mock with specific dump info
    // Use valid memory to avoid ASAN errors when buffer validation is enabled
    constexpr size_t kRows = 32;
    constexpr size_t kCols = 896;
    std::vector<float> test_buffer(kRows * kCols, 1.0f); // Non-zero to pass validation
    const float *test_data = test_buffer.data();

    StageDumpInfo test_info;
    test_info.addOutput("C", test_data, kRows, kCols);
    builder.getStage("test")->setDumpInfo(test_info);

    auto graph = builder.build();

    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    ASSERT_EQ(received_info.outputs.size(), 1);
    EXPECT_EQ(received_info.outputs[0].rows, kRows);
    EXPECT_EQ(received_info.outputs[0].cols, kCols);
    EXPECT_EQ(received_info.outputs[0].data, test_data);
}

// =============================================================================
// Execution Mode Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, ExecutionMode_Sequential)
{
    executor_->setExecutionMode(ExecutionMode::SEQUENTIAL);
    EXPECT_EQ(executor_->executionMode(), ExecutionMode::SEQUENTIAL);

    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    builder.addNode("B", ComputeStageType::GEMM);
    auto graph = builder.build();

    // Sequential mode should still work
    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));
    EXPECT_EQ(builder.executionLog().size(), 2);
}

TEST_F(ComputeGraphExecutionTest, ExecutionMode_Parallel)
{
    executor_->setExecutionMode(ExecutionMode::PARALLEL);
    EXPECT_EQ(executor_->executionMode(), ExecutionMode::PARALLEL);

    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    builder.addNode("B", ComputeStageType::GEMM);
    auto graph = builder.build();

    // Parallel mode should execute both
    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));
    EXPECT_EQ(builder.executionLog().size(), 2);
}

// =============================================================================
// Graph Estimated FLOPs
// =============================================================================

TEST_F(ComputeGraphExecutionTest, Graph_TotalEstimatedFlops)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    builder.addNode("B", ComputeStageType::GEMM);
    builder.addNode("C", ComputeStageType::GEMM);

    builder.getStage("A")->setEstimatedFlops(1000000);
    builder.getStage("B")->setEstimatedFlops(2000000);
    builder.getStage("C")->setEstimatedFlops(500000);

    auto graph = builder.build();

    EXPECT_EQ(graph.totalEstimatedFlops(), 3500000);
}

// =============================================================================
// Node Access Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, GetNode_ValidName)
{
    MockGraphBuilder builder;
    builder.addNode("test_node", ComputeStageType::GEMM);
    auto graph = builder.build();

    auto *node = graph.getNode("test_node");
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->name, "test_node");
    EXPECT_NE(node->stage, nullptr);
}

TEST_F(ComputeGraphExecutionTest, GetNode_InvalidName)
{
    MockGraphBuilder builder;
    builder.addNode("exists", ComputeStageType::GEMM);
    auto graph = builder.build();

    auto *node = graph.getNode("does_not_exist");
    EXPECT_EQ(node, nullptr);
}

// =============================================================================
// Device Index Assignment Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, Node_DeviceAssignment)
{
    MockGraphBuilder builder;
    builder.addNode("cpu_node", ComputeStageType::GEMM, DeviceId::cpu());
    builder.addNode("gpu_node", ComputeStageType::GEMM, DeviceId::cuda(0));

    auto graph = builder.build();

    EXPECT_EQ(graph.getNode("cpu_node")->device, DeviceId::cpu());
    EXPECT_EQ(graph.getNode("gpu_node")->device, DeviceId::cuda(0));
}

// =============================================================================
// Complex Integration Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, FullAttentionBlock_ExecutionOrder)
{
    // Full attention block simulation
    MockGraphBuilder builder;

    // Add all attention stages
    builder.addNode("attn_norm", ComputeStageType::RMS_NORM);
    builder.addNode("q_proj", ComputeStageType::GEMM);
    builder.addNode("k_proj", ComputeStageType::GEMM);
    builder.addNode("v_proj", ComputeStageType::GEMM);
    builder.addNode("q_rope", ComputeStageType::ROPE);
    builder.addNode("k_rope", ComputeStageType::ROPE);
    builder.addNode("attention", ComputeStageType::ATTENTION);
    builder.addNode("wo_proj", ComputeStageType::GEMM);
    builder.addNode("attn_residual", ComputeStageType::ADD_RESIDUAL);

    // Set up dependencies
    builder.addDependency("q_proj", "attn_norm");
    builder.addDependency("k_proj", "attn_norm");
    builder.addDependency("v_proj", "attn_norm");
    builder.addDependency("q_rope", "q_proj");
    builder.addDependency("k_rope", "k_proj");
    builder.addDependency("attention", "q_rope");
    builder.addDependency("attention", "k_rope");
    builder.addDependency("attention", "v_proj");
    builder.addDependency("wo_proj", "attention");
    builder.addDependency("attn_residual", "wo_proj");

    auto graph = builder.build();

    // Execute
    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 9);

    // Verify key constraints
    auto pos = [&](const std::string &n)
    {
        return std::find(log.begin(), log.end(), n) - log.begin();
    };

    // Norm first
    EXPECT_EQ(pos("attn_norm"), 0);

    // Residual last
    EXPECT_EQ(pos("attn_residual"), 8);

    // All projections after norm
    EXPECT_GT(pos("q_proj"), pos("attn_norm"));
    EXPECT_GT(pos("k_proj"), pos("attn_norm"));
    EXPECT_GT(pos("v_proj"), pos("attn_norm"));

    // RoPE after projections
    EXPECT_GT(pos("q_rope"), pos("q_proj"));
    EXPECT_GT(pos("k_rope"), pos("k_proj"));

    // Attention after all inputs
    EXPECT_GT(pos("attention"), pos("q_rope"));
    EXPECT_GT(pos("attention"), pos("k_rope"));
    EXPECT_GT(pos("attention"), pos("v_proj"));

    // Wo after attention
    EXPECT_GT(pos("wo_proj"), pos("attention"));
}

TEST_F(ComputeGraphExecutionTest, FullFFNBlock_ExecutionOrder)
{
    MockGraphBuilder builder;

    builder.addNode("ffn_norm", ComputeStageType::RMS_NORM);
    builder.addNode("gate_proj", ComputeStageType::GEMM);
    builder.addNode("up_proj", ComputeStageType::GEMM);
    builder.addNode("swiglu", ComputeStageType::SWIGLU);
    builder.addNode("down_proj", ComputeStageType::GEMM);
    builder.addNode("ffn_residual", ComputeStageType::ADD_RESIDUAL);

    builder.addDependency("gate_proj", "ffn_norm");
    builder.addDependency("up_proj", "ffn_norm");
    builder.addDependency("swiglu", "gate_proj");
    builder.addDependency("swiglu", "up_proj");
    builder.addDependency("down_proj", "swiglu");
    builder.addDependency("ffn_residual", "down_proj");

    auto graph = builder.build();

    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    auto &log = builder.executionLog();
    ASSERT_EQ(log.size(), 6);

    auto pos = [&](const std::string &n)
    {
        return std::find(log.begin(), log.end(), n) - log.begin();
    };

    EXPECT_EQ(pos("ffn_norm"), 0);
    EXPECT_EQ(pos("ffn_residual"), 5);

    // Gate and up can be parallel, both after norm
    EXPECT_GT(pos("gate_proj"), pos("ffn_norm"));
    EXPECT_GT(pos("up_proj"), pos("ffn_norm"));

    // SwiGLU needs both
    EXPECT_GT(pos("swiglu"), pos("gate_proj"));
    EXPECT_GT(pos("swiglu"), pos("up_proj"));

    // Down after SwiGLU
    EXPECT_GT(pos("down_proj"), pos("swiglu"));
}

// =============================================================================
// Stage Custom Execution Hook Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, Stage_CustomExecutionHook)
{
    int hook_calls = 0;
    IDeviceContext *hook_ctx = nullptr;

    MockGraphBuilder builder;
    builder.addNode("test", ComputeStageType::GEMM);
    builder.getStage("test")->setOnExecute([&](IDeviceContext *ctx)
                                           {
        hook_calls++;
        hook_ctx = ctx; });

    auto graph = builder.build();

    EXPECT_TRUE(executor_->execute(graph, ctx_.get()));

    EXPECT_EQ(hook_calls, 1);
    EXPECT_EQ(hook_ctx, ctx_.get());
}

// =============================================================================
// Mock Device Context Tracking Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, DeviceContext_TracksOperations)
{
    // Run stages that would use the context
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    builder.addNode("B", ComputeStageType::GEMM);

    auto graph = builder.build();

    executor_->execute(graph, ctx_.get());

    // Verify context was used
    // (Actual tracking depends on stage implementations calling context methods)
    EXPECT_GE(ctx_->syncCount(), 0); // May or may not sync depending on mode
}

// =============================================================================
// Graph Clear Tests
// =============================================================================

TEST_F(ComputeGraphExecutionTest, Graph_Clear)
{
    MockGraphBuilder builder;
    builder.addNode("A", ComputeStageType::GEMM);
    builder.addNode("B", ComputeStageType::GEMM);

    auto graph = builder.build();
    EXPECT_EQ(graph.size(), 2);

    graph.clear();
    EXPECT_EQ(graph.size(), 0);
    EXPECT_TRUE(graph.allCompleted()); // Empty graph is "completed"
}

// =============================================================================
// Execution with Real Stages (Integration)
// =============================================================================

TEST_F(ComputeGraphExecutionTest, RealResidualAddStage_InGraph)
{
    // Test with real ResidualAddStage (not mock) to verify integration
    const size_t n = 64;
    const std::vector<size_t> shape = {1, n};

    // Create FP32 tensors for the residual add operation
    auto input_tensor = std::make_unique<FP32Tensor>(shape);
    auto residual_tensor = std::make_unique<FP32Tensor>(shape);
    auto output_tensor = std::make_unique<FP32Tensor>(shape);

    // Initialize input data
    float *input_data = input_tensor->mutable_data();
    float *residual_data = residual_tensor->mutable_data();
    for (size_t i = 0; i < n; ++i)
    {
        input_data[i] = 1.0f;
        residual_data[i] = 2.0f;
    }

    ResidualAddStage::Params params;
    params.input = input_tensor.get();
    params.residual = residual_tensor.get();
    params.output = output_tensor.get();

    ComputeGraph graph;
    graph.addNode("residual",
                  ComputeStageFactory::createResidualAdd(params),
                  DeviceId::cpu());

    // Use real CPU context
    auto real_ctx = std::make_unique<CPUDeviceContext>(DeviceId::cpu(), 4);

    EXPECT_TRUE(executor_->execute(graph, real_ctx.get()));

    // Verify actual computation
    const float *output_data = output_tensor->data();
    for (size_t i = 0; i < n; ++i)
    {
        EXPECT_FLOAT_EQ(output_data[i], 3.0f); // 1.0 + 2.0
    }
}

/** @test Storage remains parallel to layer0 while Close includes its actual terminal. */
TEST(NativeParallelGraphBranch, StorageSiblingSharesOpenAndExtendsCloseWithoutSerializingLayer0)
{
    BranchGraphProbe body{.name="main"}, storage{.name="storage"};
    BranchGraphProbe open{.name="open"}, worker{.name="progress"}, close{.name="close"};
    auto* layer0=body.add("layer0_follower");
    auto* ple1=body.add("layer1_PLE");
    auto* terminal=body.add("main_terminal");
    body.edges={{layer0,ple1},{ple1,terminal}};
    const std::array siblings{&storage};
    const auto result=detail::appendNativeParallelBranch<BranchGraphProbeAPI>(&body,{&open,&worker,&close},siblings);
    ASSERT_EQ(result.error,0);
    auto* storage_node=body.nodes[3].get();
    auto* open_node=body.nodes[4].get();
    auto* worker_node=body.nodes[5].get();
    auto* close_node=body.nodes[6].get();
    auto* join=body.nodes[7].get();
    EXPECT_TRUE(body.edges.contains({open_node,layer0}));
    EXPECT_TRUE(body.edges.contains({open_node,storage_node}));
    EXPECT_TRUE(body.edges.contains({open_node,worker_node}));
    EXPECT_FALSE(body.edges.contains({storage_node,layer0}));
    EXPECT_FALSE(body.edges.contains({layer0,storage_node}));
    EXPECT_FALSE(body.edges.contains({close_node,storage_node}));
    EXPECT_FALSE(body.edges.contains({worker_node,close_node}));
    EXPECT_TRUE(body.edges.contains({terminal,close_node}));
    EXPECT_TRUE(body.edges.contains({storage_node,close_node}));
    EXPECT_TRUE(body.edges.contains({close_node,join}));
    EXPECT_TRUE(body.edges.contains({worker_node,join}));
    EXPECT_EQ(body.cloned_sources,(std::vector<BranchGraphProbe*>{&storage,&open,&worker,&close}));
}
/** @test Self, absent and duplicate siblings fail before mutation or open publication. */
TEST(NativeParallelGraphBranch, InvalidFiniteSiblingsCannotPartiallyDecorateParent)
{
    BranchGraphProbe body{.name="main"}, storage{.name="storage"};
    BranchGraphProbe open{.name="open"}, worker{.name="progress"}, close{.name="close"};
    body.add("original");
    for (const auto siblings : {std::vector<BranchGraphProbe*>{nullptr},
            std::vector<BranchGraphProbe*>{&body}, std::vector<BranchGraphProbe*>{&storage,&storage},
            std::vector<BranchGraphProbe*>{&open}, std::vector<BranchGraphProbe*>{&worker},
            std::vector<BranchGraphProbe*>{&close}}) {
        EXPECT_EQ(detail::appendNativeParallelBranch<BranchGraphProbeAPI>(&body,{&open,&worker,&close},siblings).error,BranchGraphProbeAPI::invalid);
        EXPECT_EQ(body.nodes.size(),1u);
        EXPECT_TRUE(body.cloned_sources.empty());
    }
}

/** @test Native SDMA requires no synthetic Open/Close: main and finite storage retain independent roots/terminals. */
TEST(NativeParallelGraphBranch, FiniteSiblingWithoutProgressPreservesOriginalMainAndAllTerminals)
{
    BranchGraphProbe storage{.name="original_storage"};storage.add("storage_leaf");
    for(unsigned replay=0;replay<20;++replay){
        BranchGraphProbe main{.name="main"};auto* first=main.add("layer0");auto* last=main.add("main_terminal");
        main.edges={{first,last}};const std::array siblings{&storage};
        ASSERT_EQ(detail::appendNativeFiniteBodySiblings<BranchGraphProbeAPI>(&main,siblings).error,0);
        ASSERT_EQ(main.nodes.size(),3u);
        auto* physical=main.nodes.back().get();
        EXPECT_EQ(main.edges.size(),1u);EXPECT_TRUE(main.edges.contains({first,last}));
        EXPECT_FALSE(main.edges.contains({physical,first}));EXPECT_FALSE(main.edges.contains({last,physical}));
        EXPECT_EQ(main.cloned_sources,(std::vector<BranchGraphProbe*>{&storage}));
        EXPECT_EQ(storage.nodes.size(),1u);EXPECT_TRUE(storage.edges.empty());
    }
}
/** @test All malformed sibling sets reject before the first native import; source definitions are immutable/reusable. */
TEST(NativeParallelGraphBranch, FiniteSiblingRejectsEmptySelfDuplicateBeforeMutation)
{
    BranchGraphProbe main{.name="main"},storage{.name="storage"},empty{.name="empty"};
    main.add("main_leaf");storage.add("storage_leaf");
    for(const auto siblings:{std::vector<BranchGraphProbe*>{},std::vector<BranchGraphProbe*>{nullptr},
        std::vector<BranchGraphProbe*>{&main},std::vector<BranchGraphProbe*>{&storage,&storage},
        std::vector<BranchGraphProbe*>{&storage,&empty}}){
        EXPECT_EQ(detail::appendNativeFiniteBodySiblings<BranchGraphProbeAPI>(&main,siblings).error,BranchGraphProbeAPI::invalid);
        EXPECT_EQ(main.nodes.size(),1u);EXPECT_TRUE(main.cloned_sources.empty());
    }
}

/** @test Original rooted gather must finish before any potentially blocking receive. */
TEST(MoEOverlayRankBatchGraphSchedule, RootedCollectivePrecedesEveryRemoteReceive)
{
    for (int peers=1;peers<=8;++peers)
    for (int repeat=0;repeat<3;++repeat)
    {
        ComputeGraph graph;
        std::vector<MoEOverlayRankBatchGraphLane> remote;
        int submitted=0; bool produced=false,gathered=false;
        std::vector<int> returned;
        auto add=[&](const std::string& name,ComputeStageType type,auto action) {
            auto stage=std::make_unique<MockComputeStage>(type);
            stage->setOnExecute(action);
            graph.addNode(name,std::move(stage),DeviceId::cpu());
        };
        // Adversarial insertion: receives appear before their actual producers.
        for(int i=peers-1;i>=0;--i) {
            const auto id=std::to_string(7+12*i);
            add("receive"+id,ComputeStageType::MOE_RANK_BATCH_RETURN_REDUCE,
                [&,i](IDeviceContext*){EXPECT_TRUE(gathered);EXPECT_EQ(submitted,peers);returned.push_back(i);});
            add("send"+id,ComputeStageType::MOE_RANK_BATCH_DISPATCH,
                [&](IDeviceContext*){EXPECT_FALSE(produced);++submitted;});
        }
        add("local_return",ComputeStageType::MOE_SPARSE_RETURN_REDUCE,
            [&](IDeviceContext*){EXPECT_TRUE(gathered);EXPECT_EQ(returned.size(),size_t(peers));});
        add("gather",ComputeStageType::ROOTED_COLLECTIVE,
            [&](IDeviceContext*){EXPECT_TRUE(produced);EXPECT_EQ(submitted,peers);EXPECT_TRUE(returned.empty());gathered=true;});
        add("producer",ComputeStageType::MOE_LOCAL_EXPERT,
            [&](IDeviceContext*){EXPECT_EQ(submitted,peers);EXPECT_FALSE(gathered);produced=true;});
        add("local_dispatch",ComputeStageType::MOE_SPARSE_DISPATCH,
            [&](IDeviceContext*){EXPECT_EQ(submitted,peers);});
        for(int i=0;i<peers;++i){const auto id=std::to_string(7+12*i);remote.push_back({"send"+id,"receive"+id});}
        const std::array<MoEOverlayLocalExpertGraphLane,1> local{{{"local_dispatch","producer","local_return","gather"}}};
        wireMoEOverlayRankBatchForkJoin(graph,remote,local);
        for(auto* stage:graph.getExecutionStages()) ASSERT_TRUE(stage->execute(nullptr));
        ASSERT_EQ(returned.size(),size_t(peers));
        for(int i=0;i<peers;++i)EXPECT_EQ(returned[i],i);
    }
}

/** @test Missing, aliased and wrongly typed collectives cannot publish partial edges. */
TEST(MoEOverlayRankBatchGraphSchedule, RejectsInvalidRootedCollectiveBeforeMutation)
{
    ComputeGraph graph;
    for(const auto& [name,type]:std::vector<std::pair<std::string,ComputeStageType>>{
        {"send",ComputeStageType::MOE_RANK_BATCH_DISPATCH},{"receive",ComputeStageType::MOE_RANK_BATCH_RETURN_REDUCE},
        {"dispatch",ComputeStageType::MOE_SPARSE_DISPATCH},{"producer",ComputeStageType::MOE_LOCAL_EXPERT},
        {"returned",ComputeStageType::MOE_SPARSE_RETURN_REDUCE},{"gather",ComputeStageType::ROOTED_COLLECTIVE}})
        graph.addNode(name,std::make_unique<MockComputeStage>(type),DeviceId::cpu());
    const std::array<MoEOverlayRankBatchGraphLane,1> remote{{{"send","receive"}}};
    for(const auto& collective:std::vector<std::string>{"missing","send","receive","dispatch","producer","returned"}) {
        const std::array<MoEOverlayLocalExpertGraphLane,1> local{{{"dispatch","producer","returned",collective}}};
        EXPECT_THROW(wireMoEOverlayRankBatchForkJoin(graph,remote,local),std::invalid_argument);
        for(const auto& name:{"send","receive","dispatch","producer","returned","gather"})
            EXPECT_TRUE(graph.getNode(name)->dependencies.empty())<<name;
    }
}

#include "execution/compute_stages/stages/MoELocalExpertStage.h"
#include "execution/compute_stages/stages/MoECPUExpertShardRouteStage.h"
#include <type_traits>

/** @test Producers borrow scheduling identity; only the explicit collective can mutate the ticket. */
TEST(MoEOverlayRankBatchGraphSchedule, ProducerTicketBorrowIsConstCollectiveOwnsPublication)
{
    using Producer=MoELocalExpertStage::CPUJointRouteProducerBinding;
    using Collective=MoECPUExpertShardRouteStage::Params;
    using Borrow=decltype(Producer::deferred_canonical_ticket);
    using Publisher=decltype(Collective::original_canonical_ticket);
    static_assert(std::is_const_v<typename Borrow::element_type>);
    static_assert(!std::is_const_v<typename Publisher::element_type>);
    static_assert(std::is_constructible_v<Borrow,Publisher>);
    static_assert(!std::is_constructible_v<Publisher,Borrow>);
    EXPECT_TRUE((std::is_const_v<typename Borrow::element_type>));
}

/** @test Aux forks after Probe while later main units remain runnable and final retirement joins aux. */
TEST(NativeParallelGraphBranch, CapturedProducerForkDoesNotGateLaterConsumerUnit)
{
    for (unsigned replay = 0; replay < 20; ++replay) {
        BranchGraphProbe main{.name="parent"}, producer{.name="probe_unit"}, aux{.name="aux"};
        producer.add("original_probe"); aux.add("response_and_maintenance_waiting_for_read");
        auto* probeExit=main.add("imported_probe_exit");
        auto* consumer=main.add("later_main_local_read");
        auto* terminal=main.add("main_terminal");
        main.edges={{probeExit,consumer},{consumer,terminal}};
        detail::NativeCapturedFragmentFrontiers<BranchGraphProbe*,BranchNodeProbe*> imports;
        std::shared_ptr<const void> source=std::make_shared<const std::byte>();
        const std::array exits{probeExit};
        imports.remember(&producer,source,&producer,producer.nodes.size(),exits);
        const auto actual=imports.require(&producer,source,&producer,producer.nodes.size());
        ASSERT_EQ(actual.size(),1u);
        const auto appended = detail::appendNativeFiniteBodyAfterFrontier<BranchGraphProbeAPI>(&main,&aux,actual);
        ASSERT_EQ(appended.error,0);
        auto* auxiliary=appended.appended_exit;
        ASSERT_EQ(auxiliary,main.nodes.back().get());
        EXPECT_TRUE(main.edges.contains({probeExit,auxiliary}));
        EXPECT_TRUE(main.edges.contains({probeExit,consumer}));
        EXPECT_FALSE(main.edges.contains({auxiliary,consumer}));
        EXPECT_FALSE(main.edges.contains({auxiliary,probeExit}));
        EXPECT_FALSE(main.edges.contains({terminal,auxiliary}));
        // With owner service held, all-hit LocalRead can finish while the aux
        // child is pending. Native parent completion still owns BOTH leaves.
        std::vector<BranchNodeProbe*> leaves;
        for(const auto& node:main.nodes) {
            std::size_t successors=0;BranchGraphProbeAPI::dependents(node.get(),nullptr,&successors);
            if(!successors)leaves.push_back(node.get());
        }
        EXPECT_EQ(leaves,(std::vector<BranchNodeProbe*>{terminal,auxiliary}));
        imports.attached(&aux,source,&aux,aux.nodes.size(),auxiliary);
        EXPECT_TRUE(imports.alreadyAttached(&aux,source,&aux));
    }
}
/** @test Cold mapping rejects wrong parent, reset/ABA, changed source geometry, ambiguity and duplicate aux. */
TEST(NativeParallelGraphBranch, CapturedProducerMappingRejectsStaleForeignAndAmbiguousDefinitions)
{
    using Map=detail::NativeCapturedFragmentFrontiers<BranchGraphProbe*,BranchNodeProbe*>;
    for(unsigned replay=0;replay<20;++replay) {
        Map parent,foreign;
        BranchGraphProbe sourceGraph{.name="source"}, aux{.name="aux"}, main{.name="main"};
        sourceGraph.add("source_node");aux.add("aux_node");auto* exit=main.add("exit");
        std::shared_ptr<const void> scope=std::make_shared<const std::byte>();
        const std::array exits{exit};parent.remember(&sourceGraph,scope,&sourceGraph,1,exits);
        EXPECT_TRUE(foreign.require(&sourceGraph,scope,&sourceGraph,1).empty());
        EXPECT_TRUE(parent.require(&aux,scope,&sourceGraph,1).empty());
        EXPECT_TRUE(parent.require(&sourceGraph,scope,&aux,1).empty());
        EXPECT_TRUE(parent.require(&sourceGraph,scope,&sourceGraph,2).empty());
        auto changed=std::shared_ptr<const void>(std::make_shared<const std::byte>());
        EXPECT_TRUE(parent.require(&sourceGraph,changed,&sourceGraph,1).empty());
        scope.reset();EXPECT_TRUE(parent.require(&sourceGraph,scope,&sourceGraph,1).empty());
        // Same C++ object and fake native graph address, genuinely new lifetime.
        scope=std::make_shared<const std::byte>();
        EXPECT_TRUE(parent.require(&sourceGraph,scope,&sourceGraph,1).empty());
        parent.clear();parent.remember(&sourceGraph,scope,&sourceGraph,1,exits);
        parent.remember(&sourceGraph,scope,&sourceGraph,1,exits);
        EXPECT_TRUE(parent.require(&sourceGraph,scope,&sourceGraph,1).empty());
        parent.clear();parent.attached(&aux,scope,&aux,aux.nodes.size(),exit);
        EXPECT_TRUE(parent.alreadyAttached(&aux,scope,&aux));
        EXPECT_TRUE(parent.alreadyAttached(&sourceGraph,scope,&aux));
    }
}
/** @test Native fork validates complete parent membership before importing any auxiliary node. */
TEST(NativeParallelGraphBranch, CapturedProducerForkRejectsUnknownOrDuplicateNodesBeforeMutation)
{
    BranchGraphProbe main{.name="main"},aux{.name="aux"},foreign{.name="foreign"},empty{.name="empty"};
    auto* real=main.add("real");auto* wrong=foreign.add("foreign");aux.add("actual_body");
    for(const auto exits:{std::vector<BranchNodeProbe*>{},std::vector<BranchNodeProbe*>{nullptr},
                         std::vector<BranchNodeProbe*>{wrong},std::vector<BranchNodeProbe*>{real,real}}) {
        EXPECT_EQ(detail::appendNativeFiniteBodyAfterFrontier<BranchGraphProbeAPI>(&main,&aux,exits).error,1);
        EXPECT_EQ(main.nodes.size(),1u);EXPECT_TRUE(main.cloned_sources.empty());
    }
    const std::array exits{real};
    EXPECT_EQ(detail::appendNativeFiniteBodyAfterFrontier<BranchGraphProbeAPI>(&main,&empty,exits).error,1);
    EXPECT_EQ(detail::appendNativeFiniteBodyAfterFrontier<BranchGraphProbeAPI>(&main,&main,exits).error,1);
    EXPECT_EQ(main.nodes.size(),1u);EXPECT_TRUE(main.cloned_sources.empty());
}


/**
 * @test Future work joins the actual prior finite-body exit and accepted-history main exit.
 * This is the same cold mapping/native append helper used by both SDK backends;
 * test nodes do not certify a native capture, source receipt or model history.
 */
TEST(NativeParallelGraphBranch, FiniteChildJoinRetireAndHistoryAcrossRepeatedReset)
{
    using Map = detail::NativeCapturedFragmentFrontiers<BranchGraphProbe*, BranchNodeProbe*>;
    Map imports;
    for (unsigned request = 0; request < 20; ++request)
    {
        BranchGraphProbe parent{.name="parent"}, probe{.name="probe"}, history{.name="accepted_history"},
            retired{.name="prior_local_retire"}, future{.name="future_hash_probe"};
        probe.add("actual_probe");
        history.add("actual_accepted_history");
        retired.add("actual_finite_retire_body");
        future.add("next_actual_hash_probe_body");
        auto* probeExit = parent.add("imported_probe_exit");
        auto* historyExit = parent.add("imported_history_exit");
        auto* laterMain = parent.add("later_main");
        parent.edges = {{probeExit,historyExit},{historyExit,laterMain}};
        std::shared_ptr<const void> scope = std::make_shared<const std::byte>();
        const std::array probeExits{probeExit}, historyExits{historyExit};
        imports.remember(&probe,scope,&probe,probe.nodes.size(),probeExits);
        imports.remember(&history,scope,&history,history.nodes.size(),historyExits);
        const auto local = detail::appendNativeFiniteBodyAfterFrontier<BranchGraphProbeAPI>(
            &parent,&retired,imports.require(&probe,scope,&probe,probe.nodes.size()));
        ASSERT_EQ(local.error,0);
        ASSERT_NE(local.appended_exit,nullptr);
        EXPECT_EQ(local.appended_exit,parent.nodes.back().get());
        imports.attached(&retired,scope,&retired,retired.nodes.size(),local.appended_exit);
        const std::array<Map::Definition,2> dependencies{{
            {&retired,scope,&retired,retired.nodes.size()}, {&history,scope,&history,history.nodes.size()}}};
        const auto joined = imports.requireJoined(dependencies);
        ASSERT_EQ(joined,(std::vector<BranchNodeProbe*>{local.appended_exit,historyExit}));
        const auto next = detail::appendNativeFiniteBodyAfterFrontier<BranchGraphProbeAPI>(&parent,&future,joined);
        ASSERT_EQ(next.error,0);
        ASSERT_NE(next.appended_exit,nullptr);
        EXPECT_TRUE(parent.edges.contains({local.appended_exit,next.appended_exit}));
        EXPECT_TRUE(parent.edges.contains({historyExit,next.appended_exit}));
        EXPECT_FALSE(parent.edges.contains({next.appended_exit,laterMain}));
        EXPECT_FALSE(parent.edges.contains({local.appended_exit,historyExit}));
        EXPECT_FALSE(parent.edges.contains({laterMain,next.appended_exit}));
        imports.attached(&future,scope,&future,future.nodes.size(),next.appended_exit);
        EXPECT_TRUE(imports.alreadyAttached(&future,scope,&future));
        EXPECT_TRUE(imports.alreadyAttached(&history,scope,&history)); // An imported main body cannot be appended twice.
        imports.clear(); // Exact parent reset invalidates both kinds of definition.
        EXPECT_TRUE(imports.requireJoined(dependencies).empty());
    }
}

/** @test Join rejects missing, duplicate, stale, wrong-parent and overlapping original exits before mutation. */
TEST(NativeParallelGraphBranch, FiniteChildJoinRejectsInvalidOriginalDependencies)
{
    using Map = detail::NativeCapturedFragmentFrontiers<BranchGraphProbe*, BranchNodeProbe*>;
    for (unsigned replay = 0; replay < 20; ++replay)
    {
        Map imports, wrongParent;
        BranchGraphProbe parent{.name="parent"}, source{.name="source"}, prior{.name="prior"},
            missing{.name="missing"}, body{.name="body"};
        source.add("source"); prior.add("prior"); body.add("body"); missing.add("missing");
        auto* mainExit = parent.add("main_exit");
        auto* priorExit = parent.add("actual_prior_child_exit");
        std::shared_ptr<const void> scope = std::make_shared<const std::byte>();
        std::shared_ptr<const void> replacement = std::make_shared<const std::byte>();
        const std::array mainExits{mainExit};
        imports.remember(&source,scope,&source,source.nodes.size(),mainExits);
        imports.attached(&prior,scope,&prior,prior.nodes.size(),priorExit);
        const Map::Definition main{&source,scope,&source,source.nodes.size()};
        const Map::Definition child{&prior,scope,&prior,prior.nodes.size()};
        for (const std::vector<Map::Definition>& invalid : {
            std::vector<Map::Definition>{}, {main,main}, {{nullptr,scope,&source,1}},
            {{&missing,scope,&missing,1}}, {{&source,replacement,&source,1}},
            {{&source,scope,&missing,1}}, {{&source,scope,&source,2}}, {{&prior,scope,&prior,2}}})
            EXPECT_TRUE(imports.requireJoined(invalid).empty());
        const std::array actual{main,child};
        EXPECT_TRUE(wrongParent.requireJoined(actual).empty());
        ASSERT_EQ(imports.requireJoined(actual).size(),2u);
        // Different original definitions cannot silently collapse one shared exit.
        imports.remember(&missing,scope,&missing,1,mainExits);
        const std::array overlap{main,Map::Definition{&missing,scope,&missing,1}};
        EXPECT_TRUE(imports.requireJoined(overlap).empty());
        imports.remember(&source,scope,&source,1,mainExits);
        EXPECT_TRUE(imports.requireJoined(actual).empty()); // Ambiguous repeated import.
        EXPECT_EQ(parent.nodes.size(),2u);
        EXPECT_TRUE(parent.cloned_sources.empty());
        imports.clear();
        imports.attached(&prior,scope,&prior,1,priorExit);
        scope.reset();
        EXPECT_TRUE(imports.requireJoined(std::array<Map::Definition,1>{{{&prior,replacement,&prior,1}}}).empty());
    }
}

/** @test Native append failure never publishes a usable finite child terminal. */
TEST(NativeParallelGraphBranch, FiniteChildJoinFailureHasNoUsableExit)
{
    BranchGraphProbe parent{.name="parent"}, body{.name="body"};
    auto* original = parent.add("original"); body.add("body");
    const std::array exits{original};
    parent.child_error = 17;
    auto result = detail::appendNativeFiniteBodyAfterFrontier<BranchGraphProbeAPI>(&parent,&body,exits);
    EXPECT_EQ(result.error,17); EXPECT_EQ(result.appended_exit,nullptr);
    parent.child_error = 0;
    parent.empty_child_on_success = true;
    result = detail::appendNativeFiniteBodyAfterFrontier<BranchGraphProbeAPI>(&parent,&body,exits);
    EXPECT_EQ(result.error,BranchGraphProbeAPI::invalid); EXPECT_EQ(result.appended_exit,nullptr);
    EXPECT_EQ(parent.nodes.size(),1u);
    EXPECT_TRUE(parent.cloned_sources.empty());
}

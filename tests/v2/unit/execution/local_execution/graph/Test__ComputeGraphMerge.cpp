/**
 * @file Test__ComputeGraphMerge.cpp
 * @brief Unit tests for ComputeGraph merge, getRootNodes, and getLeafNodes
 * @author David Sanftenberg
 * @date December 2025
 *
 * Tests the graph merging functionality added for Phase 3 of the
 * declarative QwenStandardGraph refactoring project.
 * Storage-lifetime cases exercise the production merge using inert metadata
 * identities; they grant no native readiness or execution capability.
 */

#include <gtest/gtest.h>
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/compute_stages/ComputeStages.h"
#include <algorithm>
#include <unordered_set>

using namespace llaminar2;

namespace {
/** @brief Construction-only lane identity; every native operation is deliberately unavailable. */
class MergeStorageBoundary final : public IRetainedGraphStorageBoundary
{
public:
    /** @return Declared metadata device, never a materialized worker. */
    DeviceId device() const noexcept override { return DeviceId::cuda(0); }
    /** @return Nonzero construction identity. */
    std::uint64_t captureIdentity() const noexcept override { return 29; }
    /** @brief Reject native mutation in this device-free fixture. */
    void bindGenerationControl(RetainedStorageGenerationControl) override { throw std::logic_error("No native service"); }
    /** @brief Reject fabricated retirement for a construction-only identity. */
    void retireGenerationControl(RetainedStorageGenerationControl) override { throw std::logic_error("No native service"); }
    /** @return No admitted controller. */
    RetainedStorageGenerationControl generationControl() const override { return {}; }
    /** @brief Reject execution admission. */
    void beginAdmission(std::uint64_t, void*) override { throw std::logic_error("No native service"); }
    /** @return No active native work. */
    bool hasActiveInterval() const noexcept override { return false; }
    /** @brief Reject execution of metadata. */
    void requireArmedForLaunch() const override { throw std::logic_error("No native service"); }
    /** @brief Reject fabricated native completion. */
    void recordTerminalClose(void*, const int*, const int*) const override { throw std::logic_error("No native service"); }
    /** @brief Reject native waits. */
    void awaitTerminal() override { throw std::logic_error("No native service"); }
    /** @brief Reject fabricated terminal evidence. */
    RetainedStorageTerminalObservation terminalObservation() const override { throw std::logic_error("No native service"); }
};
}

// =============================================================================
// Test Stage Implementation
// =============================================================================

/**
 * @brief Simple no-op stage for testing graph structure
 */
class NoOpStage : public IComputeStage
{
public:
    explicit NoOpStage(
        std::string name,
        DeviceId device = DeviceId::cpu(),
        bool collective = false)
        : IComputeStage(device),
          name_(std::move(name)),
          collective_(collective) {}

    bool execute(IDeviceContext *) override { return true; }
    std::string name() const override { return name_; }
    size_t estimatedFlops() const override { return 0; }
    StageBufferRequirements getBufferRequirements() const override { return {}; }
    ComputeStageType type() const override { return ComputeStageType::COPY; }
    bool isCollectiveStage() const override { return collective_; }
    bool supportsBackend(ComputeBackendType) const override { return true; }
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }

private:
    std::string name_;
    bool collective_ = false;
};

// =============================================================================
// Test Fixture
// =============================================================================

class Test__ComputeGraphMerge : public ::testing::Test
{
protected:
    /**
     * @brief Create a simple test stage (no-op)
     */
    std::unique_ptr<IComputeStage> createTestStage(const std::string &name)
    {
        return std::make_unique<NoOpStage>(name);
    }

    /**
     * @brief Check if a vector contains a specific string
     */
    bool contains(const std::vector<std::string> &vec, const std::string &value)
    {
        return std::find(vec.begin(), vec.end(), value) != vec.end();
    }

    /**
     * @brief Check if two vectors have the same elements (order-independent)
     */
    bool sameElements(const std::vector<std::string> &a, const std::vector<std::string> &b)
    {
        if (a.size() != b.size())
            return false;
        std::unordered_set<std::string> set_a(a.begin(), a.end());
        std::unordered_set<std::string> set_b(b.begin(), b.end());
        return set_a == set_b;
    }
};

// =============================================================================
// getRootNodes Tests
// =============================================================================

TEST_F(Test__ComputeGraphMerge, GetRootNodes_EmptyGraph)
{
    ComputeGraph graph;
    auto roots = graph.getRootNodes();
    EXPECT_TRUE(roots.empty());
}

/**
 * @brief Proves graph-owned discovery honors composite stage instances.
 *
 * Both stages deliberately share the non-collective COPY enum. Only one
 * concrete instance publishes a collective contract, matching composite MoE
 * maintenance stages whose phase determines whether NCCL/RCCL is launched.
 */
TEST_F(Test__ComputeGraphMerge, CollectiveNodeNamesUsesConcreteStageContract)
{
    ComputeGraph graph;
    graph.addNode(
        "local_phase",
        std::make_unique<NoOpStage>(
            "local_phase",
            DeviceId::cpu(),
            /*collective=*/false));
    graph.addNode(
        "collective_phase",
        std::make_unique<NoOpStage>(
            "collective_phase",
            DeviceId::cpu(),
            /*collective=*/true));
    graph.addDependency("collective_phase", "local_phase");

    const auto collective_nodes = graph.collectiveNodeNames();
    ASSERT_EQ(collective_nodes.size(), 1u);
    EXPECT_EQ(collective_nodes.count("collective_phase"), 1u);
    EXPECT_EQ(collective_nodes.count("local_phase"), 0u);
}

TEST_F(Test__ComputeGraphMerge, GetRootNodes_SingleNode)
{
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());

    auto roots = graph.getRootNodes();
    ASSERT_EQ(roots.size(), 1);
    EXPECT_EQ(roots[0], "A");
}

TEST_F(Test__ComputeGraphMerge, GetRootNodes_LinearChain)
{
    // A -> B -> C
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());
    graph.addNode("B", createTestStage("B"), DeviceId::cpu());
    graph.addNode("C", createTestStage("C"), DeviceId::cpu());
    graph.addDependency("B", "A");
    graph.addDependency("C", "B");

    auto roots = graph.getRootNodes();
    ASSERT_EQ(roots.size(), 1);
    EXPECT_EQ(roots[0], "A");
}

TEST_F(Test__ComputeGraphMerge, GetRootNodes_MultipleRoots)
{
    // A -> C
    // B -> C
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());
    graph.addNode("B", createTestStage("B"), DeviceId::cpu());
    graph.addNode("C", createTestStage("C"), DeviceId::cpu());
    graph.addDependency("C", "A");
    graph.addDependency("C", "B");

    auto roots = graph.getRootNodes();
    ASSERT_EQ(roots.size(), 2);
    EXPECT_TRUE(contains(roots, "A"));
    EXPECT_TRUE(contains(roots, "B"));
}

TEST_F(Test__ComputeGraphMerge, GetRootNodes_AllRoots)
{
    // No dependencies - all nodes are roots
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());
    graph.addNode("B", createTestStage("B"), DeviceId::cpu());
    graph.addNode("C", createTestStage("C"), DeviceId::cpu());

    auto roots = graph.getRootNodes();
    ASSERT_EQ(roots.size(), 3);
    EXPECT_TRUE(contains(roots, "A"));
    EXPECT_TRUE(contains(roots, "B"));
    EXPECT_TRUE(contains(roots, "C"));
}

TEST_F(Test__ComputeGraphMerge, GetRootNodes_DiamondPattern)
{
    //     A
    //    / \
    //   B   C
    //    \ /
    //     D
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());
    graph.addNode("B", createTestStage("B"), DeviceId::cpu());
    graph.addNode("C", createTestStage("C"), DeviceId::cpu());
    graph.addNode("D", createTestStage("D"), DeviceId::cpu());
    graph.addDependency("B", "A");
    graph.addDependency("C", "A");
    graph.addDependency("D", "B");
    graph.addDependency("D", "C");

    auto roots = graph.getRootNodes();
    ASSERT_EQ(roots.size(), 1);
    EXPECT_EQ(roots[0], "A");
}

// =============================================================================
// getLeafNodes Tests
// =============================================================================

TEST_F(Test__ComputeGraphMerge, GetLeafNodes_EmptyGraph)
{
    ComputeGraph graph;
    auto leaves = graph.getLeafNodes();
    EXPECT_TRUE(leaves.empty());
}

TEST_F(Test__ComputeGraphMerge, GetLeafNodes_SingleNode)
{
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());

    auto leaves = graph.getLeafNodes();
    ASSERT_EQ(leaves.size(), 1);
    EXPECT_EQ(leaves[0], "A");
}

TEST_F(Test__ComputeGraphMerge, GetLeafNodes_LinearChain)
{
    // A -> B -> C
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());
    graph.addNode("B", createTestStage("B"), DeviceId::cpu());
    graph.addNode("C", createTestStage("C"), DeviceId::cpu());
    graph.addDependency("B", "A");
    graph.addDependency("C", "B");

    auto leaves = graph.getLeafNodes();
    ASSERT_EQ(leaves.size(), 1);
    EXPECT_EQ(leaves[0], "C");
}

TEST_F(Test__ComputeGraphMerge, GetLeafNodes_MultipleLeaves)
{
    // A -> B
    // A -> C
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());
    graph.addNode("B", createTestStage("B"), DeviceId::cpu());
    graph.addNode("C", createTestStage("C"), DeviceId::cpu());
    graph.addDependency("B", "A");
    graph.addDependency("C", "A");

    auto leaves = graph.getLeafNodes();
    ASSERT_EQ(leaves.size(), 2);
    EXPECT_TRUE(contains(leaves, "B"));
    EXPECT_TRUE(contains(leaves, "C"));
}

TEST_F(Test__ComputeGraphMerge, GetLeafNodes_AllLeaves)
{
    // No dependencies - all nodes are leaves
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());
    graph.addNode("B", createTestStage("B"), DeviceId::cpu());
    graph.addNode("C", createTestStage("C"), DeviceId::cpu());

    auto leaves = graph.getLeafNodes();
    ASSERT_EQ(leaves.size(), 3);
    EXPECT_TRUE(contains(leaves, "A"));
    EXPECT_TRUE(contains(leaves, "B"));
    EXPECT_TRUE(contains(leaves, "C"));
}

TEST_F(Test__ComputeGraphMerge, GetLeafNodes_DiamondPattern)
{
    //     A
    //    / \
    //   B   C
    //    \ /
    //     D
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());
    graph.addNode("B", createTestStage("B"), DeviceId::cpu());
    graph.addNode("C", createTestStage("C"), DeviceId::cpu());
    graph.addNode("D", createTestStage("D"), DeviceId::cpu());
    graph.addDependency("B", "A");
    graph.addDependency("C", "A");
    graph.addDependency("D", "B");
    graph.addDependency("D", "C");

    auto leaves = graph.getLeafNodes();
    ASSERT_EQ(leaves.size(), 1);
    EXPECT_EQ(leaves[0], "D");
}

// =============================================================================
// merge Tests - Basic Operations
// =============================================================================

TEST_F(Test__ComputeGraphMerge, Merge_EmptyIntoNonEmpty)
{
    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());
    target.addNode("B", createTestStage("B"), DeviceId::cpu());
    target.addDependency("B", "A");

    ComputeGraph source; // Empty

    target.merge(std::move(source));

    EXPECT_EQ(target.size(), 2);
    EXPECT_NE(target.getNode("A"), nullptr);
    EXPECT_NE(target.getNode("B"), nullptr);
}

TEST_F(Test__ComputeGraphMerge, Merge_NonEmptyIntoEmpty)
{
    ComputeGraph target; // Empty

    ComputeGraph source;
    source.addNode("X", createTestStage("X"), DeviceId::cpu());
    source.addNode("Y", createTestStage("Y"), DeviceId::cpu());
    source.addDependency("Y", "X");

    target.merge(std::move(source));

    EXPECT_EQ(target.size(), 2);
    EXPECT_NE(target.getNode("X"), nullptr);
    EXPECT_NE(target.getNode("Y"), nullptr);

    // Source should be empty after move
    EXPECT_EQ(source.size(), 0);
}

/** @test Source lanes and query-only relations follow the actual merge without inventing ownership. */
TEST_F(Test__ComputeGraphMerge, RetainedStorageBoundaryFollowsOriginalSourceAndReaderRoles)
{
    for (const bool empty_fragment : {true, false})
    {
        auto original = std::make_shared<MergeStorageBoundary>();
        std::weak_ptr<MergeStorageBoundary> lifetime = original;
        int transport_identity = 0;
        const RetainedGraphParticipantDefinitionDomain domain{DeviceId::cuda(0), &transport_identity};
        ComputeGraph source_parent;
        {
            ComputeGraph source_fragment;
            source_fragment.setRetainedStorageBoundary(original);
            source_fragment.setRetainedParticipantDefinitionDomain(domain);
            if (!empty_fragment) source_fragment.addNode("source", createTestStage("source"));
            source_parent.merge(std::move(source_fragment));
            EXPECT_EQ(source_parent.retainedStorageBoundary(), original);
            ASSERT_TRUE(source_parent.retainedParticipantDefinitionDomain());
            EXPECT_EQ(*source_parent.retainedParticipantDefinitionDomain(), domain);
        }
        original.reset();
        EXPECT_FALSE(lifetime.expired());

        ComputeGraph reader_parent, reader_fragment;
        reader_fragment.setRetainedParticipantDefinitionDomain(domain);
        if (!empty_fragment) reader_fragment.addNode("reader", createTestStage("reader"));
        // The former PLE glue unconditionally passed this absent lane to the
        // setter; retain that failing predicate without weakening the setter.
        EXPECT_THROW(reader_parent.setRetainedStorageBoundary(reader_fragment.retainedStorageBoundary()),
            std::invalid_argument);
        EXPECT_NO_THROW(reader_parent.merge(std::move(reader_fragment)));
        EXPECT_FALSE(reader_parent.retainedStorageBoundary());
        ASSERT_TRUE(reader_parent.retainedParticipantDefinitionDomain());
        EXPECT_EQ(*reader_parent.retainedParticipantDefinitionDomain(), domain);

        const auto generation = source_parent.topologyGeneration();
        const auto count = source_parent.size();
        ComputeGraph foreign;
        foreign.setRetainedStorageBoundary(std::make_shared<MergeStorageBoundary>());
        foreign.addNode("foreign", createTestStage("foreign"));
        EXPECT_THROW(source_parent.merge(std::move(foreign)), std::invalid_argument);
        EXPECT_EQ(source_parent.topologyGeneration(), generation);
        EXPECT_EQ(source_parent.size(), count);
        EXPECT_NE(foreign.getNode("foreign"), nullptr);
        EXPECT_FALSE(source_parent.getNode("foreign"));
        // A reader has no lane. Reject an incoming foreign domain before its
        // source lane can partially mutate that reader's reusable topology.
        int foreign_transport = 0;
        foreign.setRetainedParticipantDefinitionDomain({DeviceId::cuda(0), &foreign_transport});
        const auto reader_generation = reader_parent.topologyGeneration();
        const auto reader_count = reader_parent.size();
        EXPECT_THROW(reader_parent.merge(std::move(foreign)), std::invalid_argument);
        EXPECT_EQ(reader_parent.topologyGeneration(), reader_generation);
        EXPECT_EQ(reader_parent.size(), reader_count);
        EXPECT_FALSE(reader_parent.retainedStorageBoundary());
        EXPECT_EQ(*reader_parent.retainedParticipantDefinitionDomain(), domain);
        EXPECT_NE(foreign.getNode("foreign"), nullptr);
        source_parent.clear();
        EXPECT_TRUE(lifetime.expired());
        reader_parent.clear();
        EXPECT_FALSE(reader_parent.retainedStorageBoundary());
        EXPECT_FALSE(reader_parent.retainedParticipantDefinitionDomain());
    }
}

TEST_F(Test__ComputeGraphMerge, Merge_TwoGraphsWithoutConnect)
{
    // Target: A -> B
    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());
    target.addNode("B", createTestStage("B"), DeviceId::cpu());
    target.addDependency("B", "A");

    // Source: X -> Y
    ComputeGraph source;
    source.addNode("X", createTestStage("X"), DeviceId::cpu());
    source.addNode("Y", createTestStage("Y"), DeviceId::cpu());
    source.addDependency("Y", "X");

    target.merge(std::move(source));

    EXPECT_EQ(target.size(), 4);
    EXPECT_NE(target.getNode("A"), nullptr);
    EXPECT_NE(target.getNode("B"), nullptr);
    EXPECT_NE(target.getNode("X"), nullptr);
    EXPECT_NE(target.getNode("Y"), nullptr);

    // X should still have no dependencies (no connect_from specified)
    auto roots = target.getRootNodes();
    EXPECT_EQ(roots.size(), 2); // A and X are both roots
    EXPECT_TRUE(contains(roots, "A"));
    EXPECT_TRUE(contains(roots, "X"));
}

TEST_F(Test__ComputeGraphMerge, Merge_WithConnectFrom)
{
    // Target: A -> B
    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());
    target.addNode("B", createTestStage("B"), DeviceId::cpu());
    target.addDependency("B", "A");

    // Source: X -> Y
    ComputeGraph source;
    source.addNode("X", createTestStage("X"), DeviceId::cpu());
    source.addNode("Y", createTestStage("Y"), DeviceId::cpu());
    source.addDependency("Y", "X");

    // Connect source to B
    target.merge(std::move(source), "B");

    EXPECT_EQ(target.size(), 4);

    // X should now depend on B
    auto *node_x = target.getNode("X");
    ASSERT_NE(node_x, nullptr);
    EXPECT_TRUE(contains(node_x->dependencies, "B"));

    // Only A should be a root now
    auto roots = target.getRootNodes();
    EXPECT_EQ(roots.size(), 1);
    EXPECT_EQ(roots[0], "A");

    // Y should be the only leaf
    auto leaves = target.getLeafNodes();
    EXPECT_EQ(leaves.size(), 1);
    EXPECT_EQ(leaves[0], "Y");
}

TEST_F(Test__ComputeGraphMerge, Merge_ConnectFromNonExistent)
{
    // If connect_from doesn't exist, roots should remain unconnected
    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());

    ComputeGraph source;
    source.addNode("X", createTestStage("X"), DeviceId::cpu());

    // "nonexistent" doesn't exist in target
    target.merge(std::move(source), "nonexistent");

    EXPECT_EQ(target.size(), 2);

    // X should have no dependencies (connect failed silently)
    auto *node_x = target.getNode("X");
    ASSERT_NE(node_x, nullptr);
    EXPECT_TRUE(node_x->dependencies.empty());

    // Both A and X should be roots
    auto roots = target.getRootNodes();
    EXPECT_EQ(roots.size(), 2);
}

// =============================================================================
// merge Tests - Edge Cases
// =============================================================================

TEST_F(Test__ComputeGraphMerge, Merge_NodeNameCollision)
{
    // Target has node "A"
    ComputeGraph target;
    target.addNode("A", createTestStage("target_A"), DeviceId::cpu());
    target.addNode("B", createTestStage("B"), DeviceId::cpu());
    target.addDependency("B", "A");

    // Source also has node "A" (collision!)
    ComputeGraph source;
    source.addNode("A", createTestStage("source_A"), DeviceId::cpu()); // Duplicate name
    source.addNode("C", createTestStage("C"), DeviceId::cpu());
    source.addDependency("C", "A");

    target.merge(std::move(source));

    // Should have 3 nodes (duplicate "A" skipped)
    EXPECT_EQ(target.size(), 3);
    EXPECT_NE(target.getNode("A"), nullptr);
    EXPECT_NE(target.getNode("B"), nullptr);
    EXPECT_NE(target.getNode("C"), nullptr);

    // The "A" node should be the original target's node
    // (We can't easily verify the stage content, but size check confirms skip)
}

TEST_F(Test__ComputeGraphMerge, Merge_PreservesInternalDependencies)
{
    // Target: A
    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());

    // Source: X -> Y -> Z (chain)
    ComputeGraph source;
    source.addNode("X", createTestStage("X"), DeviceId::cpu());
    source.addNode("Y", createTestStage("Y"), DeviceId::cpu());
    source.addNode("Z", createTestStage("Z"), DeviceId::cpu());
    source.addDependency("Y", "X");
    source.addDependency("Z", "Y");

    target.merge(std::move(source), "A");

    EXPECT_EQ(target.size(), 4);

    // X depends on A (from connect_from)
    auto *node_x = target.getNode("X");
    ASSERT_NE(node_x, nullptr);
    EXPECT_TRUE(contains(node_x->dependencies, "A"));

    // Y still depends on X (internal dependency preserved)
    auto *node_y = target.getNode("Y");
    ASSERT_NE(node_y, nullptr);
    EXPECT_TRUE(contains(node_y->dependencies, "X"));

    // Z still depends on Y (internal dependency preserved)
    auto *node_z = target.getNode("Z");
    ASSERT_NE(node_z, nullptr);
    EXPECT_TRUE(contains(node_z->dependencies, "Y"));
}

TEST_F(Test__ComputeGraphMerge, Merge_MultipleRootsInSource)
{
    // Target: A -> B
    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());
    target.addNode("B", createTestStage("B"), DeviceId::cpu());
    target.addDependency("B", "A");

    // Source: X and Y are both roots, both connect to Z
    ComputeGraph source;
    source.addNode("X", createTestStage("X"), DeviceId::cpu());
    source.addNode("Y", createTestStage("Y"), DeviceId::cpu());
    source.addNode("Z", createTestStage("Z"), DeviceId::cpu());
    source.addDependency("Z", "X");
    source.addDependency("Z", "Y");

    // Connect to B - both X and Y should depend on B
    target.merge(std::move(source), "B");

    EXPECT_EQ(target.size(), 5);

    auto *node_x = target.getNode("X");
    auto *node_y = target.getNode("Y");
    ASSERT_NE(node_x, nullptr);
    ASSERT_NE(node_y, nullptr);

    EXPECT_TRUE(contains(node_x->dependencies, "B"));
    EXPECT_TRUE(contains(node_y->dependencies, "B"));

    // Only A should be a root now
    auto roots = target.getRootNodes();
    EXPECT_EQ(roots.size(), 1);
    EXPECT_EQ(roots[0], "A");
}

TEST_F(Test__ComputeGraphMerge, Merge_SequentialMerges)
{
    // Target: A
    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());

    // First merge: B -> C
    ComputeGraph source1;
    source1.addNode("B", createTestStage("B"), DeviceId::cpu());
    source1.addNode("C", createTestStage("C"), DeviceId::cpu());
    source1.addDependency("C", "B");

    target.merge(std::move(source1), "A");

    // Second merge: D -> E
    ComputeGraph source2;
    source2.addNode("D", createTestStage("D"), DeviceId::cpu());
    source2.addNode("E", createTestStage("E"), DeviceId::cpu());
    source2.addDependency("E", "D");

    target.merge(std::move(source2), "C");

    EXPECT_EQ(target.size(), 5);

    // Check chain: A -> B -> C -> D -> E
    auto *node_b = target.getNode("B");
    auto *node_d = target.getNode("D");
    ASSERT_NE(node_b, nullptr);
    ASSERT_NE(node_d, nullptr);

    EXPECT_TRUE(contains(node_b->dependencies, "A"));
    EXPECT_TRUE(contains(node_d->dependencies, "C"));

    auto roots = target.getRootNodes();
    EXPECT_EQ(roots.size(), 1);
    EXPECT_EQ(roots[0], "A");

    auto leaves = target.getLeafNodes();
    EXPECT_EQ(leaves.size(), 1);
    EXPECT_EQ(leaves[0], "E");
}

TEST_F(Test__ComputeGraphMerge, Merge_ChainReturnsThis)
{
    // Verify merge returns *this for chaining
    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());

    ComputeGraph source1;
    source1.addNode("B", createTestStage("B"), DeviceId::cpu());

    ComputeGraph source2;
    source2.addNode("C", createTestStage("C"), DeviceId::cpu());

    // Chain merges
    target.merge(std::move(source1), "A")
        .merge(std::move(source2), "B");

    EXPECT_EQ(target.size(), 3);
    EXPECT_NE(target.getNode("A"), nullptr);
    EXPECT_NE(target.getNode("B"), nullptr);
    EXPECT_NE(target.getNode("C"), nullptr);
}

// =============================================================================
// merge Tests - Execution Order Verification
// =============================================================================

TEST_F(Test__ComputeGraphMerge, Merge_ExecutionOrderCorrect)
{
    // Verify that merged graphs produce correct execution order
    // Target: A -> B
    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());
    target.addNode("B", createTestStage("B"), DeviceId::cpu());
    target.addDependency("B", "A");

    // Source: X -> Y
    ComputeGraph source;
    source.addNode("X", createTestStage("X"), DeviceId::cpu());
    source.addNode("Y", createTestStage("Y"), DeviceId::cpu());
    source.addDependency("Y", "X");

    // Connect: A -> B -> X -> Y
    target.merge(std::move(source), "B");

    auto order = target.getExecutionOrder();
    ASSERT_EQ(order.size(), 4);

    // Find positions
    auto pos_a = std::find(order.begin(), order.end(), "A") - order.begin();
    auto pos_b = std::find(order.begin(), order.end(), "B") - order.begin();
    auto pos_x = std::find(order.begin(), order.end(), "X") - order.begin();
    auto pos_y = std::find(order.begin(), order.end(), "Y") - order.begin();

    // Verify ordering constraints
    EXPECT_LT(pos_a, pos_b); // A before B
    EXPECT_LT(pos_b, pos_x); // B before X
    EXPECT_LT(pos_x, pos_y); // X before Y
}

TEST_F(Test__ComputeGraphMerge, Merge_ComplexDAGExecutionOrder)
{
    // Build a more complex DAG:
    // Target:
    //     A
    //    / \
    //   B   C
    //    \ /
    //     D

    ComputeGraph target;
    target.addNode("A", createTestStage("A"), DeviceId::cpu());
    target.addNode("B", createTestStage("B"), DeviceId::cpu());
    target.addNode("C", createTestStage("C"), DeviceId::cpu());
    target.addNode("D", createTestStage("D"), DeviceId::cpu());
    target.addDependency("B", "A");
    target.addDependency("C", "A");
    target.addDependency("D", "B");
    target.addDependency("D", "C");

    // Source: E -> F
    ComputeGraph source;
    source.addNode("E", createTestStage("E"), DeviceId::cpu());
    source.addNode("F", createTestStage("F"), DeviceId::cpu());
    source.addDependency("F", "E");

    // Connect after D
    target.merge(std::move(source), "D");

    auto order = target.getExecutionOrder();
    ASSERT_EQ(order.size(), 6);

    auto pos_a = std::find(order.begin(), order.end(), "A") - order.begin();
    auto pos_b = std::find(order.begin(), order.end(), "B") - order.begin();
    auto pos_c = std::find(order.begin(), order.end(), "C") - order.begin();
    auto pos_d = std::find(order.begin(), order.end(), "D") - order.begin();
    auto pos_e = std::find(order.begin(), order.end(), "E") - order.begin();
    auto pos_f = std::find(order.begin(), order.end(), "F") - order.begin();

    // A must come before B and C
    EXPECT_LT(pos_a, pos_b);
    EXPECT_LT(pos_a, pos_c);

    // B and C must come before D
    EXPECT_LT(pos_b, pos_d);
    EXPECT_LT(pos_c, pos_d);

    // D must come before E
    EXPECT_LT(pos_d, pos_e);

    // E must come before F
    EXPECT_LT(pos_e, pos_f);
}

// =============================================================================
// Integration Test - Simulating Layer Graph Merging
// =============================================================================

TEST_F(Test__ComputeGraphMerge, SimulateLayerGraphMerging)
{
    // Simulate how buildFullForwardGraph uses merge for transformer layers

    // Main graph: embedding
    ComputeGraph main_graph;
    main_graph.addNode("embedding", createTestStage("embedding"), DeviceId::cpu());

    std::string prev_node = "embedding";

    // Simulate 3 layers
    for (int layer = 0; layer < 3; ++layer)
    {
        std::string prefix = "layer" + std::to_string(layer) + "_";

        // Build "attention" subgraph
        ComputeGraph attn_graph;
        attn_graph.addNode(prefix + "attn_norm", createTestStage(prefix + "attn_norm"), DeviceId::cpu());
        attn_graph.addNode(prefix + "qkv_proj", createTestStage(prefix + "qkv_proj"), DeviceId::cpu());
        attn_graph.addNode(prefix + "attention", createTestStage(prefix + "attention"), DeviceId::cpu());
        attn_graph.addNode(prefix + "wo_proj", createTestStage(prefix + "wo_proj"), DeviceId::cpu());
        attn_graph.addNode(prefix + "attn_residual", createTestStage(prefix + "attn_residual"), DeviceId::cpu());

        attn_graph.addDependency(prefix + "qkv_proj", prefix + "attn_norm");
        attn_graph.addDependency(prefix + "attention", prefix + "qkv_proj");
        attn_graph.addDependency(prefix + "wo_proj", prefix + "attention");
        attn_graph.addDependency(prefix + "attn_residual", prefix + "wo_proj");

        // Merge attention into main
        main_graph.merge(std::move(attn_graph), prev_node);
        prev_node = prefix + "attn_residual";

        // Build "FFN" subgraph
        ComputeGraph ffn_graph;
        ffn_graph.addNode(prefix + "ffn_norm", createTestStage(prefix + "ffn_norm"), DeviceId::cpu());
        ffn_graph.addNode(prefix + "gate_up", createTestStage(prefix + "gate_up"), DeviceId::cpu());
        ffn_graph.addNode(prefix + "swiglu", createTestStage(prefix + "swiglu"), DeviceId::cpu());
        ffn_graph.addNode(prefix + "down_proj", createTestStage(prefix + "down_proj"), DeviceId::cpu());
        ffn_graph.addNode(prefix + "ffn_residual", createTestStage(prefix + "ffn_residual"), DeviceId::cpu());

        ffn_graph.addDependency(prefix + "gate_up", prefix + "ffn_norm");
        ffn_graph.addDependency(prefix + "swiglu", prefix + "gate_up");
        ffn_graph.addDependency(prefix + "down_proj", prefix + "swiglu");
        ffn_graph.addDependency(prefix + "ffn_residual", prefix + "down_proj");

        // Merge FFN into main
        main_graph.merge(std::move(ffn_graph), prev_node);
        prev_node = prefix + "ffn_residual";
    }

    // Add LM head
    main_graph.addNode("final_norm", createTestStage("final_norm"), DeviceId::cpu());
    main_graph.addNode("lm_head", createTestStage("lm_head"), DeviceId::cpu());
    main_graph.addDependency("final_norm", prev_node);
    main_graph.addDependency("lm_head", "final_norm");

    // Verify structure
    // 1 embedding + 3 layers * (5 attn + 5 ffn) + 2 final = 33 nodes
    EXPECT_EQ(main_graph.size(), 33);

    // Only embedding should be a root
    auto roots = main_graph.getRootNodes();
    EXPECT_EQ(roots.size(), 1);
    EXPECT_EQ(roots[0], "embedding");

    // Only lm_head should be a leaf
    auto leaves = main_graph.getLeafNodes();
    EXPECT_EQ(leaves.size(), 1);
    EXPECT_EQ(leaves[0], "lm_head");

    // Verify execution order is valid
    auto order = main_graph.getExecutionOrder();
    EXPECT_EQ(order.size(), 33);

    // embedding must be first
    EXPECT_EQ(order[0], "embedding");

    // lm_head must be last
    EXPECT_EQ(order[32], "lm_head");
}

/** @test Removing and bypassing a node invalidates cached execution order and stage schedules. */
TEST_F(Test__ComputeGraphMerge, RemoveNodeAndBypassInvalidatesCachedOrderAndStages)
{
    ComputeGraph graph;
    graph.addNode("A", createTestStage("A"), DeviceId::cpu());
    graph.addNode("B", createTestStage("B"), DeviceId::cpu());
    graph.addNode("C", createTestStage("C"), DeviceId::cpu());
    graph.addDependency("B", "A");
    graph.addDependency("C", "B");

    // Populate cached execution order and execution stages before mutation.
    const auto initial_order = graph.getExecutionOrder();
    ASSERT_EQ(initial_order.size(), 3u);
    const auto &initial_stages = graph.getExecutionStages();
    ASSERT_EQ(initial_stages.size(), 3u);

    graph.removeNodeAndBypass("B");
    EXPECT_EQ(graph.size(), 2u);
    EXPECT_EQ(graph.getNode("B"), nullptr);

    const auto updated_order = graph.getExecutionOrder();
    ASSERT_EQ(updated_order.size(), 2u);
    EXPECT_EQ(updated_order[0], "A");
    EXPECT_EQ(updated_order[1], "C");

    const auto &updated_stages = graph.getExecutionStages();
    ASSERT_EQ(updated_stages.size(), 2u);
    ASSERT_NE(updated_stages[0], nullptr);
    ASSERT_NE(updated_stages[1], nullptr);
    EXPECT_EQ(updated_stages[0]->name(), "A");
    EXPECT_EQ(updated_stages[1]->name(), "C");
}

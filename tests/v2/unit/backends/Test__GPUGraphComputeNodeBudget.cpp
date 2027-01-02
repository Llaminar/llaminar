/**
 * @file Test__GPUGraphComputeNodeBudget.cpp
 * @brief Device-free unit tests for Llaminar V2's hard GPU graph compute-node
 *        megakernel budgets (Layer 1 backend 1024-node ceiling + Layer 2 engine
 *        per-layer budget + ScopedBackendGraphCapture & PrefillGraphCache).
 */
#include "backends/GPUGraphComputeNodeBudget.h"
#include "execution/local_execution/engine/PrefillGraphCache.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../mocks/MockWorkerGPUContext.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
    using llaminar2::GPUGraphComputeNodeBudgetExceededError;
    using llaminar2::PrefillGraphCache;
    using llaminar2::PrefillGraphCacheKey;
    using llaminar2::PrefillGraphConfig;
    using llaminar2::PrefillGraphPhase;
    using llaminar2::ScopedBackendGraphCapture;
    using llaminar2::countDistinctModelLayersInComputeGraph;
    using llaminar2::enforceEachModelLayerComputeNodeBudget;
    using llaminar2::enforceRecordedModelGraphComputeNodeBudget;
    using llaminar2::kMaxRecordedGPUGraphComputeNodes;
    using llaminar2::kMaxRecordedModelGraphComputeNodesPerLayer;
    using llaminar2::kRecordedModelGraphFixedOverheadComputeNodes;
    using llaminar2::maxRecordedModelGraphComputeNodes;
    using llaminar2::detail::GPUGraphNodeCategory;
    using llaminar2::detail::countAndEnforceRecordedGPUGraphComputeNodes;
    using llaminar2::detail::countAndEnforceRecordedGPUGraphComputeNodesDetailed;
    using llaminar2::detail::enforceRecordedGPUGraphComputeNodeBudget;

    struct FakeGraph;

    struct FakeNode
    {
        GPUGraphNodeCategory category = GPUGraphNodeCategory::NonCompute;
        FakeGraph *child = nullptr;
        std::vector<FakeGraph *> branches;
        bool fail_classify = false;
    };

    struct FakeGraph
    {
        std::vector<FakeNode *> nodes;
        bool fail_nodes = false;
    };

    struct FakeGraphAPI
    {
        using Graph = FakeGraph *;
        using Node = FakeNode *;
        using Error = int;
        static constexpr Error success = 0;

        static const char *errorString(Error err)
        {
            return err == 0 ? "ok" : "simulated_backend_error";
        }

        static Error nodes(Graph graph, Node *out, std::size_t *count)
        {
            if (!graph || !count || graph->fail_nodes)
                return 1;
            if (!out)
            {
                *count = graph->nodes.size();
                return 0;
            }
            const std::size_t n = std::min(*count, graph->nodes.size());
            for (std::size_t i = 0u; i < n; ++i)
                out[i] = graph->nodes[i];
            *count = n;
            return 0;
        }

        static Error classify(Node node, GPUGraphNodeCategory *out)
        {
            if (!node || !out || node->fail_classify)
                return 1;
            *out = node->category;
            return 0;
        }

        static Error childGraph(Node node, Graph *out)
        {
            if (!node || !out || !node->child)
                return 1;
            *out = node->child;
            return 0;
        }

        static Error conditionalGraphs(Node node, std::vector<Graph> &out)
        {
            if (!node)
                return 1;
            out = node->branches;
            return 0;
        }
    };

    class FakeGraphArena
    {
    public:
        FakeGraph *makeGraph()
        {
            graphs_.push_back(std::make_unique<FakeGraph>());
            return graphs_.back().get();
        }

        FakeNode *addNode(FakeGraph *g, GPUGraphNodeCategory cat)
        {
            nodes_.push_back(std::make_unique<FakeNode>());
            FakeNode *n = nodes_.back().get();
            n->category = cat;
            g->nodes.push_back(n);
            return n;
        }

        void addComputeNodes(FakeGraph *g, std::size_t count)
        {
            for (std::size_t i = 0u; i < count; ++i)
                addNode(g, GPUGraphNodeCategory::Compute);
        }

        void addNonComputeNodes(FakeGraph *g, std::size_t count)
        {
            for (std::size_t i = 0u; i < count; ++i)
                addNode(g, GPUGraphNodeCategory::NonCompute);
        }

        FakeNode *addChildGraph(FakeGraph *parent, FakeGraph *child)
        {
            FakeNode *n = addNode(parent, GPUGraphNodeCategory::ChildGraph);
            n->child = child;
            return n;
        }

        FakeNode *addConditional(
            FakeGraph *parent,
            GPUGraphNodeCategory kind,
            std::vector<FakeGraph *> branches)
        {
            FakeNode *n = addNode(parent, kind);
            n->branches = std::move(branches);
            return n;
        }

    private:
        std::vector<std::unique_ptr<FakeGraph>> graphs_;
        std::vector<std::unique_ptr<FakeNode>> nodes_;
    };

    class BudgetConfigurableMockCapture final : public llaminar2::IGPUGraphCapture
    {
    public:
        BudgetConfigurableMockCapture(
            void *stream,
            std::size_t reported_compute_nodes,
            bool enforce_layer1_on_end)
            : stream_(stream),
              reported_compute_nodes_(reported_compute_nodes),
              enforce_layer1_on_end_(enforce_layer1_on_end)
        {
        }

        bool beginCapture() override
        {
            if (capturing_)
                return false;
            capturing_ = true;
            captured_ = false;
            return true;
        }

        bool endCapture() override
        {
            if (!capturing_)
                return false;
            capturing_ = false;
            if (enforce_layer1_on_end_)
            {
                enforceRecordedGPUGraphComputeNodeBudget(
                    reported_compute_nodes_, "MockGPU", "endCapture");
            }
            captured_ = true;
            node_count_ = reported_compute_nodes_ + 4u;
            compute_node_count_ = reported_compute_nodes_;
            return true;
        }

        bool instantiate() override
        {
            ++instantiate_calls_;
            if (!captured_)
                return false;
            executable_ = true;
            return true;
        }

        bool launch() override { return executable_; }
        [[nodiscard]] void *executionStream() const noexcept override { return stream_; }
        llaminar2::GraphUpdateResult tryUpdate() override { return llaminar2::GraphUpdateResult::Success; }
        [[nodiscard]] bool supportsExecutableUpdate() const noexcept override { return true; }
        bool hasExecutable() const override { return executable_; }
        [[nodiscard]] std::size_t residentMemoryBytes() const noexcept override { return 0u; }
        std::size_t nodeCount() const override { return node_count_; }
        [[nodiscard]] std::size_t computeNodeCount() const override { return compute_node_count_; }
        void reset() override
        {
            capturing_ = false;
            captured_ = false;
            executable_ = false;
            node_count_ = 0u;
            compute_node_count_ = 0u;
        }
        const char *backendName() const override { return "MockGPU"; }

        int instantiateCalls() const noexcept { return instantiate_calls_; }

    private:
        void *stream_ = nullptr;
        std::size_t reported_compute_nodes_ = 0u;
        bool enforce_layer1_on_end_ = true;
        bool capturing_ = false;
        bool captured_ = false;
        bool executable_ = false;
        std::size_t node_count_ = 0u;
        std::size_t compute_node_count_ = 0u;
        int instantiate_calls_ = 0;
    };

    class BudgetMockWorkerGPUContext final : public llaminar2::testing::MockWorkerGPUContext
    {
    public:
        BudgetMockWorkerGPUContext(
            std::size_t next_compute_nodes,
            bool enforce_layer1_on_end)
            : next_compute_nodes_(next_compute_nodes),
              enforce_layer1_on_end_(enforce_layer1_on_end)
        {
        }

        std::unique_ptr<llaminar2::IGPUGraphCapture> createGraphCapture(void *stream) override
        {
            auto cap = std::make_unique<BudgetConfigurableMockCapture>(
                stream, next_compute_nodes_, enforce_layer1_on_end_);
            last_capture_ = cap.get();
            return cap;
        }

        BudgetConfigurableMockCapture *lastCapture() const noexcept { return last_capture_; }

    private:
        std::size_t next_compute_nodes_ = 0u;
        bool enforce_layer1_on_end_ = true;
        BudgetConfigurableMockCapture *last_capture_ = nullptr;
    };

    TEST(GPUGraphComputeNodeBudgetTest, AcceptsAtExactCeilingAndThrowsAboveCeiling)
    {
        EXPECT_EQ(kMaxRecordedGPUGraphComputeNodes, 1024u);

        FakeGraphArena arena;
        FakeGraph *at_limit = arena.makeGraph();
        arena.addComputeNodes(at_limit, 1024u);
        EXPECT_EQ(
            countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                at_limit, "ROCm", "endCapture"),
            1024u);

        FakeGraph *over_limit = arena.makeGraph();
        arena.addComputeNodes(over_limit, 1025u);
        try
        {
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                over_limit, "CUDA", "endCapture");
            FAIL() << "Expected GPUGraphComputeNodeBudgetExceededError";
        }
        catch (const GPUGraphComputeNodeBudgetExceededError &err)
        {
            EXPECT_EQ(err.observedComputeNodes(), 1025u);
            EXPECT_EQ(err.maxComputeNodes(), 1024u);
            EXPECT_EQ(err.layerCount(), 0u);
            const std::string msg = err.what();
            EXPECT_NE(msg.find("CUDA"), std::string::npos);
            EXPECT_NE(msg.find("endCapture"), std::string::npos);
            EXPECT_NE(msg.find("1025"), std::string::npos);
            EXPECT_NE(msg.find("1024"), std::string::npos);
            EXPECT_NE(msg.find("megakernel"), std::string::npos);
        }

        FakeGraph *fragmented_2700 = arena.makeGraph();
        arena.addComputeNodes(fragmented_2700, 2700u);
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                fragmented_2700, "ROCm", "instantiate"),
            GPUGraphComputeNodeBudgetExceededError);
    }

    TEST(GPUGraphComputeNodeBudgetTest, ExcludesNonComputePlumbingNodes)
    {
        FakeGraphArena arena;
        FakeGraph *g = arena.makeGraph();
        arena.addComputeNodes(g, 1024u);
        arena.addNonComputeNodes(g, 2500u);
        EXPECT_EQ(
            countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                g, "ROCm", "endCapture"),
            1024u);

        arena.addComputeNodes(g, 1u);
        try
        {
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                g, "ROCm", "endCapture");
            FAIL() << "Expected GPUGraphComputeNodeBudgetExceededError";
        }
        catch (const GPUGraphComputeNodeBudgetExceededError &err)
        {
            EXPECT_EQ(err.observedComputeNodes(), 1025u);
            EXPECT_EQ(err.maxComputeNodes(), 1024u);
        }
    }

    TEST(GPUGraphComputeNodeBudgetTest, UnconditionalChildGraphsCannotBypassCeiling)
    {
        FakeGraphArena arena;
        FakeGraph *root_ok = arena.makeGraph();
        arena.addComputeNodes(root_ok, 600u);
        FakeGraph *child_ok = arena.makeGraph();
        arena.addComputeNodes(child_ok, 424u);
        arena.addNonComputeNodes(child_ok, 100u);
        arena.addChildGraph(root_ok, child_ok);
        EXPECT_EQ(
            countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                root_ok, "ROCm", "buildOrderedTimelineTransaction"),
            1024u);

        FakeGraph *root_over = arena.makeGraph();
        arena.addComputeNodes(root_over, 600u);
        FakeGraph *child_over = arena.makeGraph();
        arena.addComputeNodes(child_over, 425u);
        arena.addChildGraph(root_over, child_over);
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                root_over, "ROCm", "buildOrderedTimelineTransaction"),
            GPUGraphComputeNodeBudgetExceededError);

        // Wrapping 48 fragmented layers (25 kernels each = 1200) in child graphs must throw.
        FakeGraph *wrapped_layers = arena.makeGraph();
        for (int layer = 0; layer < 48; ++layer)
        {
            FakeGraph *layer_child = arena.makeGraph();
            arena.addComputeNodes(layer_child, 25u);
            arena.addChildGraph(wrapped_layers, layer_child);
        }
        try
        {
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                wrapped_layers, "CUDA", "instantiate");
            FAIL() << "Expected GPUGraphComputeNodeBudgetExceededError";
        }
        catch (const GPUGraphComputeNodeBudgetExceededError &err)
        {
            EXPECT_EQ(err.observedComputeNodes(), 1200u);
            EXPECT_EQ(err.maxComputeNodes(), 1024u);
        }
    }

    TEST(GPUGraphComputeNodeBudgetTest, ConditionalIfAndSwitchUseWorstCaseBranchAndAccumulateSequentially)
    {
        FakeGraphArena arena;

        // Mutually exclusive SWITCH: 400 root + max(400, 600, 300, 500) = 1000 <= 1024.
        FakeGraph *root_switch_ok = arena.makeGraph();
        arena.addComputeNodes(root_switch_ok, 400u);
        std::vector<FakeGraph *> ok_branches;
        for (std::size_t n : {400u, 600u, 300u, 500u})
        {
            FakeGraph *b = arena.makeGraph();
            arena.addComputeNodes(b, n);
            ok_branches.push_back(b);
        }
        arena.addConditional(root_switch_ok, GPUGraphNodeCategory::ConditionalSwitch, ok_branches);
        EXPECT_EQ(
            countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                root_switch_ok, "CUDA", "buildDeviceControlledSelectorWhileLoop"),
            1000u);

        // One SWITCH branch pushes total to 400 + 625 = 1025 -> throws.
        FakeGraph *root_switch_over = arena.makeGraph();
        arena.addComputeNodes(root_switch_over, 400u);
        FakeGraph *b_small = arena.makeGraph();
        arena.addComputeNodes(b_small, 100u);
        FakeGraph *b_big = arena.makeGraph();
        arena.addComputeNodes(b_big, 625u);
        arena.addConditional(root_switch_over, GPUGraphNodeCategory::ConditionalSwitch, {b_small, b_big});
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                root_switch_over, "CUDA", "buildDeviceControlledSelectorWhileLoop"),
            GPUGraphComputeNodeBudgetExceededError);

        // Sequential IF nodes add their worst-case branches (600 + 425 = 1025 -> throws).
        FakeGraph *root_seq_if = arena.makeGraph();
        FakeGraph *if1_body = arena.makeGraph();
        arena.addComputeNodes(if1_body, 600u);
        FakeGraph *if2_body = arena.makeGraph();
        arena.addComputeNodes(if2_body, 425u);
        arena.addConditional(root_seq_if, GPUGraphNodeCategory::ConditionalIf, {if1_body});
        arena.addConditional(root_seq_if, GPUGraphNodeCategory::ConditionalIf, {if2_body});
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                root_seq_if, "CUDA", "buildDeviceControlledTransaction"),
            GPUGraphComputeNodeBudgetExceededError);
    }

    TEST(GPUGraphComputeNodeBudgetTest, ConditionalWhileValidatesIndependentScopeAndReportsPeak)
    {
        FakeGraphArena arena;

        // Prelude (500) + independent WHILE body (600) both <= 1024 -> Layer 1 passes,
        // and peak scope count is 600 (so Layer 2 still inspects the loop body).
        FakeGraph *root_while_ok = arena.makeGraph();
        arena.addComputeNodes(root_while_ok, 500u);
        FakeGraph *loop_body_ok = arena.makeGraph();
        arena.addComputeNodes(loop_body_ok, 600u);
        arena.addConditional(root_while_ok, GPUGraphNodeCategory::ConditionalWhile, {loop_body_ok});

        const auto detailed = countAndEnforceRecordedGPUGraphComputeNodesDetailed<FakeGraphAPI>(
            root_while_ok, "CUDA", "buildDeviceControlledWhileLoop");
        EXPECT_EQ(detailed.scope_compute_nodes, 500u);
        EXPECT_EQ(detailed.peak_scope_compute_nodes, 600u);
        EXPECT_EQ(
            countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                root_while_ok, "CUDA", "buildDeviceControlledWhileLoop"),
            600u);

        // WHILE body exceeding 1024 must throw even when root has only 2 prelude nodes.
        FakeGraph *root_while_over = arena.makeGraph();
        arena.addComputeNodes(root_while_over, 2u);
        FakeGraph *loop_body_over = arena.makeGraph();
        arena.addComputeNodes(loop_body_over, 1025u);
        arena.addConditional(root_while_over, GPUGraphNodeCategory::ConditionalWhile, {loop_body_over});
        try
        {
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                root_while_over, "CUDA", "buildDeviceControlledWhileLoop");
            FAIL() << "Expected GPUGraphComputeNodeBudgetExceededError";
        }
        catch (const GPUGraphComputeNodeBudgetExceededError &err)
        {
            EXPECT_EQ(err.observedComputeNodes(), 1025u);
            EXPECT_EQ(err.maxComputeNodes(), 1024u);
        }
    }

    TEST(GPUGraphComputeNodeBudgetTest, SelectedNodeSliceInspectsOnlyFragmentNodes)
    {
        FakeGraphArena arena;
        FakeGraph *shared = arena.makeGraph();
        arena.addComputeNodes(shared, 1200u);

        std::vector<FakeNode *> small_slice(shared->nodes.begin(), shared->nodes.begin() + 300);
        EXPECT_EQ(
            countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                shared, "CUDA", "endCapture(fragment)", small_slice),
            300u);

        std::vector<FakeNode *> over_slice(shared->nodes.begin(), shared->nodes.begin() + 1025);
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                shared, "CUDA", "endCapture(fragment)", over_slice),
            GPUGraphComputeNodeBudgetExceededError);
    }

    TEST(GPUGraphComputeNodeBudgetTest, MalformedAndAdversarialGraphsFailClosed)
    {
        FakeGraphArena arena;

        // Null graph
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                nullptr, "CUDA", "endCapture"),
            std::runtime_error);

        // Cyclic child graph
        FakeGraph *a = arena.makeGraph();
        FakeGraph *b = arena.makeGraph();
        arena.addChildGraph(a, b);
        arena.addChildGraph(b, a);
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                a, "ROCm", "instantiate"),
            std::runtime_error);

        // Nesting depth > 32
        FakeGraph *deep_root = arena.makeGraph();
        FakeGraph *cursor = deep_root;
        for (int depth = 0; depth < 35; ++depth)
        {
            FakeGraph *next = arena.makeGraph();
            arena.addChildGraph(cursor, next);
            cursor = next;
        }
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                deep_root, "CUDA", "instantiate"),
            std::runtime_error);

        // Backend enumeration error
        FakeGraph *bad_nodes = arena.makeGraph();
        bad_nodes->fail_nodes = true;
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                bad_nodes, "ROCm", "endCapture"),
            std::runtime_error);

        // Backend classify error
        FakeGraph *bad_classify = arena.makeGraph();
        FakeNode *bad_node = arena.addNode(bad_classify, GPUGraphNodeCategory::Compute);
        bad_node->fail_classify = true;
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                bad_classify, "CUDA", "endCapture"),
            std::runtime_error);

        // Null node entry
        FakeGraph *null_node_graph = arena.makeGraph();
        null_node_graph->nodes.push_back(nullptr);
        EXPECT_THROW(
            (void)countAndEnforceRecordedGPUGraphComputeNodes<FakeGraphAPI>(
                null_node_graph, "ROCm", "endCapture"),
            std::runtime_error);
    }

    TEST(GPUGraphComputeNodeBudgetTest, Layer2PerLayerModelBudgetAndLayerCounting)
    {
        EXPECT_EQ(kRecordedModelGraphFixedOverheadComputeNodes, 32u);
        EXPECT_EQ(kMaxRecordedModelGraphComputeNodesPerLayer, 8u);

        EXPECT_EQ(maxRecordedModelGraphComputeNodes(0u), 1024u);
        EXPECT_EQ(maxRecordedModelGraphComputeNodes(1u), 40u);
        EXPECT_EQ(maxRecordedModelGraphComputeNodes(2u), 48u);
        EXPECT_EQ(maxRecordedModelGraphComputeNodes(12u), 128u);
        EXPECT_EQ(maxRecordedModelGraphComputeNodes(28u), 256u);
        EXPECT_EQ(maxRecordedModelGraphComputeNodes(48u), 416u);
        EXPECT_EQ(maxRecordedModelGraphComputeNodes(96u), 800u);
        EXPECT_EQ(maxRecordedModelGraphComputeNodes(124u), 1024u);
        EXPECT_EQ(maxRecordedModelGraphComputeNodes(1000000u), 1024u);

        // 48-layer QFN megakernel decode (249-285) & prefill (290-326) pass; 417 throws.
        EXPECT_NO_THROW(enforceRecordedModelGraphComputeNodeBudget(285u, 48u, "HIP", "decode"));
        EXPECT_NO_THROW(enforceRecordedModelGraphComputeNodeBudget(326u, 48u, "HIP", "prefill"));
        EXPECT_NO_THROW(enforceRecordedModelGraphComputeNodeBudget(416u, 48u, "HIP", "prefill"));
        try
        {
            enforceRecordedModelGraphComputeNodeBudget(417u, 48u, "HIP", "prefill");
            FAIL() << "Expected GPUGraphComputeNodeBudgetExceededError";
        }
        catch (const GPUGraphComputeNodeBudgetExceededError &err)
        {
            EXPECT_EQ(err.observedComputeNodes(), 417u);
            EXPECT_EQ(err.maxComputeNodes(), 416u);
            EXPECT_EQ(err.layerCount(), 48u);
            EXPECT_NE(std::string(err.what()).find("48 model layer(s)"), std::string::npos);
        }

        // Layer counting from ComputeGraph stage names.
        const std::vector<std::string> utility_only{"embedding", "final_norm", "lm_head", "argmax"};
        EXPECT_EQ(countDistinctModelLayersInComputeGraph(utility_only), 0u);

        const std::vector<std::string> model_stages{
            "embedding",
            "layer0_hc_attn_read",
            "layer0_gdn_proj",
            "layer0_hc_ffn_read",
            "layer1_hc_attn_read",
            "layer_2_attn",
            "blk.3.attn_q",
            "segment/layer4_moe_ffn",
            "MTP1_attn",
            "MTP1_ffn",
            "MTP2_attn",
            "hc_head_read",
            "lm_head",
        };
        // Distinct layers: layer 0,1,2,3,4 (5) + MTP 1,2 (2) = 7 distinct layers.
        EXPECT_EQ(countDistinctModelLayersInComputeGraph(model_stages), 7u);
    }

    /**
     * @test Recorded serving bodies of DeepSeek-V4 with CPU experts, six layers and 43 (issue #172).
     *
     * With six decode rows each layer had ten kernels. Six layers stayed within the budget of their complete graph, and 43 did not
     * start. The form for each layer must refuse both, and whatever it admits must start with any number of layers.
     */
    TEST(GPUGraphComputeNodeBudgetTest, EachLayerIsHeldToItsShareWhateverTheirNumber)
    {
        const auto body = [](std::size_t first, std::size_t inner, std::size_t last, std::size_t layers) {
            std::vector<std::size_t> units(layers + 1u, inner);
            units.front() = first;
            units.back() = last;
            return units;
        };
        const auto check = [](std::size_t all, const std::vector<std::size_t> &units) {
            enforceEachModelLayerComputeNodeBudget(all, units, units.size() - 1u, "CUDA", "serving body");
        };
        EXPECT_NO_THROW(enforceRecordedModelGraphComputeNodeBudget(69u, 6u, "CUDA", "complete graph")) << "what hid the defect";
        EXPECT_THROW(enforceRecordedModelGraphComputeNodeBudget(439u, 43u, "CUDA", "complete graph"), GPUGraphComputeNodeBudgetExceededError);
        for (const std::size_t layers : {6u, 43u})
            EXPECT_THROW(check(9u + 10u * layers, body(10u, 10u, 9u, layers)), GPUGraphComputeNodeBudgetExceededError) << layers << " layers";
        EXPECT_NO_THROW(check(57u, body(10u, 8u, 7u, 6u)));
        EXPECT_NO_THROW(check(60u, body(10u, 8u, 7u, 6u))) << "three kernels more for moving experts";
        auto one = body(10u, 8u, 7u, 6u);
        one[3] = 9u;
        EXPECT_THROW(check(58u, one), GPUGraphComputeNodeBudgetExceededError) << "one layer may not live on the share of the others";
        EXPECT_THROW(check(40u + 41u, body(10u, 8u, 7u, 6u)), GPUGraphComputeNodeBudgetExceededError) << "too much outside the layers";
        EXPECT_THROW(enforceEachModelLayerComputeNodeBudget(57u, one, 7u, "CUDA", "serving body"), std::logic_error) << "parts that are no layers";
        for (std::size_t layers = 1u; layers <= 120u; ++layers)
        {
            const std::size_t most = 8u * (layers - 1u) + 40u;
            EXPECT_NO_THROW(check(most, body(20u, 8u, 20u, layers)));
            EXPECT_NO_THROW(enforceRecordedModelGraphComputeNodeBudget(most, layers, "CUDA", "complete graph")) << layers;
        }
    }

    TEST(GPUGraphComputeNodeBudgetTest, ScopedBackendGraphCaptureThrowsOnFinishAndSurvivesUnwind)
    {
        int dummy_stream_obj = 0;
        void *stream = &dummy_stream_obj;

        // Normal finish() must propagate GPUGraphComputeNodeBudgetExceededError.
        {
            BudgetConfigurableMockCapture cap(stream, 1025u, /*enforce_layer1_on_end=*/true);
            ScopedBackendGraphCapture guard(cap, "unit_finish_throw");
            ASSERT_TRUE(guard.begin());
            EXPECT_THROW(guard.finish(), GPUGraphComputeNodeBudgetExceededError);
        }

        // Stack unwinding of an abandoned capture must NOT std::terminate() when
        // endCapture() closes the stream and throws a budget violation.
        bool caught_outer = false;
        try
        {
            BudgetConfigurableMockCapture cap(stream, 1500u, /*enforce_layer1_on_end=*/true);
            ScopedBackendGraphCapture guard(cap, "unit_unwind_safe");
            ASSERT_TRUE(guard.begin());
            throw std::runtime_error("earlier stage failure");
        }
        catch (const std::runtime_error &err)
        {
            caught_outer = (std::string(err.what()) == "earlier stage failure");
        }
        EXPECT_TRUE(caught_outer);
    }

    TEST(GPUGraphComputeNodeBudgetTest, PrefillGraphCacheEnforcesLayer1AndLayer2HardThrow)
    {
        PrefillGraphConfig cfg;
        cfg.enabled = true;

        PrefillGraphCacheKey key;
        key.seq_len = 512;
        key.device_id = llaminar2::DeviceId::rocm(0);
        key.layer_count = 48;

        // 1. Valid 48-layer megakernel prefill (326 <= 416) succeeds and transitions to Ready.
        {
            PrefillGraphCache cache(cfg);
            cache.markInitializedForSetupMaterialization(key);
            BudgetMockWorkerGPUContext gpu_ctx(326u, /*enforce_layer1_on_end=*/true);
            void *stream = gpu_ctx.defaultStream();
            ASSERT_TRUE(cache.captureAndInstantiate(
                key, &gpu_ctx, stream, [] { return true; }, nullptr, nullptr, 0u, 48u));
            EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Ready);
            ASSERT_NE(gpu_ctx.lastCapture(), nullptr);
            EXPECT_EQ(gpu_ctx.lastCapture()->instantiateCalls(), 1);
        }

        // 2. Layer-2 violation on 48-layer model (417 > 416) throws before instantiate()
        //    and resets entry back to Cold.
        {
            PrefillGraphCache cache(cfg);
            cache.markInitializedForSetupMaterialization(key);
            BudgetMockWorkerGPUContext gpu_ctx(417u, /*enforce_layer1_on_end=*/true);
            void *stream = gpu_ctx.defaultStream();
            try
            {
                (void)cache.captureAndInstantiate(
                    key, &gpu_ctx, stream, [] { return true; }, nullptr, nullptr, 0u, 48u);
                FAIL() << "Expected GPUGraphComputeNodeBudgetExceededError";
            }
            catch (const GPUGraphComputeNodeBudgetExceededError &err)
            {
                EXPECT_EQ(err.observedComputeNodes(), 417u);
                EXPECT_EQ(err.maxComputeNodes(), 416u);
                EXPECT_EQ(err.layerCount(), 48u);
            }
            EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
        }

        // 3. Layer-1 violation (1025 > 1024) throws during endCapture() and resets to Cold.
        {
            PrefillGraphCache cache(cfg);
            cache.markInitializedForSetupMaterialization(key);
            BudgetMockWorkerGPUContext gpu_ctx(1025u, /*enforce_layer1_on_end=*/true);
            void *stream = gpu_ctx.defaultStream();
            try
            {
                (void)cache.captureAndInstantiate(
                    key, &gpu_ctx, stream, [] { return true; }, nullptr, nullptr, 0u, 0u);
                FAIL() << "Expected GPUGraphComputeNodeBudgetExceededError";
            }
            catch (const GPUGraphComputeNodeBudgetExceededError &err)
            {
                EXPECT_EQ(err.observedComputeNodes(), 1025u);
                EXPECT_EQ(err.maxComputeNodes(), 1024u);
                EXPECT_EQ(err.layerCount(), 0u);
            }
            EXPECT_EQ(cache.phase(key), PrefillGraphPhase::Cold);
        }
    }
} // namespace

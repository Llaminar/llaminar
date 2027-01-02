/**
 * @file Test__GraphComposer.cpp
 * @brief Device-free contract and adversarial unit tests for GraphComposer,
 *        HeterogeneousOverlaySection, LocalMegakernelLowering, and typed ComputeGraph edges.
 *
 * Proves that invalid dependency wiring — duplicate nodes, missing producers,
 * foreign-graph handles, cycles, delaying an early CPU trigger behind a GPU
 * overlap branch, attaching manual host work to a follower graph, or inverting
 * post-CPU join edges — is rejected deterministically at cold graph construction
 * time without mutating the graph.
 */

#include <gtest/gtest.h>
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4ResidentPostBufferContract.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4ResidentPostWorkspace.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include <algorithm>
#include "execution/local_execution/graph/GraphComposer.h"
#include "execution/local_execution/graph/HeterogeneousOverlaySection.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"
#include "kernels/common/OrderedVisibleTileWork.h"
#include <stdexcept>
#include <string>
#include "models/deepseek4/DeepSeekV4BufferId.h"

namespace llaminar2
{
namespace
{
    /** @brief Minimal device-free stage with configurable collective and manual-boundary contracts. */
    class ContractStage final : public IComputeStage
    {
    public:
        ContractStage(std::string stage_name,
                      DeviceId device,
                      bool collective = false,
                      bool manual_boundary = false,
                      ManualGraphBoundaryScheduling scheduling = ManualGraphBoundaryScheduling::BetweenExecutableLaunches,
                      ConcurrentManualFailureRole failure_role = ConcurrentManualFailureRole::None)
            : IComputeStage(device),
              name_(std::move(stage_name)),
              collective_(collective),
              manual_boundary_(manual_boundary), scheduling_(scheduling), failure_role_(failure_role) {}

        bool execute(IDeviceContext *) override { return true; }
        std::string name() const override { return name_; }
        size_t estimatedFlops() const override { return 0; }
        StageBufferRequirements getBufferRequirements() const override { return {}; }
        ComputeStageType type() const override { return ComputeStageType::COPY; }
        bool isCollectiveStage() const override { return collective_; }
        bool isManualGraphBoundary() const override { return manual_boundary_; }
        ManualGraphBoundaryScheduling manualGraphBoundaryScheduling() const noexcept override { return scheduling_; }
        ConcurrentManualFailureRole concurrentManualFailureRole() const noexcept override { return failure_role_; }
        bool isGraphCapturable() const override { return !manual_boundary_ && device().is_gpu(); }
        bool supportsBackend(ComputeBackendType) const override { return true; }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

    private:
        std::string name_;
        bool collective_;
        bool manual_boundary_;
        ManualGraphBoundaryScheduling scheduling_;
        ConcurrentManualFailureRole failure_role_;
    };

    std::unique_ptr<IComputeStage> gpuStage(const std::string &name, DeviceId dev = DeviceId::cuda(0),
                                            bool collective = false)
    {
        return std::make_unique<ContractStage>(name, dev, collective, false);
    }

    std::unique_ptr<IComputeStage> manualCPUStage(const std::string &name)
    {
        return std::make_unique<ContractStage>(name, DeviceId::cpu(), false, true);
    }

    /** @test Native compact attention CTA IDs cover exactly each competitive row's admitted visible tiles. */
    TEST(GraphComposerContract, CompetitiveScoreTilesExcludeUnneededRows)
    {
        constexpr std::uint32_t ratio = 4, tile = 256, threshold = (512 + 1) * ratio - 1;
        for (const std::uint32_t cap : {1u, 3u, 256u})
            for (const std::uint32_t start : {0u, 2016u, 2047u, 4092u, 300003u})
                for (const std::uint32_t rows : {0u, 1u, 7u, 31u, 64u})
                {
                    const OrderedVisibleTileWork work{ratio, tile, cap};
                    const auto span = OrderedVisibleTileSpan::atOrAfter(start, rows, threshold);
                    std::uint64_t cta = 0u;
                    for (std::uint32_t row = 0u; row < rows; ++row)
                    {
                        if (start + row < threshold) continue;
                        const auto keys = (start + row + 1u) / ratio;
                        const auto blocks = std::min(cap, (keys + tile - 1u) / tile);
                        for (std::uint32_t column = 0u; column < blocks; ++column)
                        {
                            std::uint32_t observedRow = 99u, observedTile = 99u;
                            ASSERT_TRUE(work.locate(span, cta++, observedRow, observedTile));
                            ASSERT_EQ(observedRow, row);
                            ASSERT_EQ(observedTile, column);
                        }
                    }
                    EXPECT_EQ(work.count(span), cta);
                    std::uint32_t outsideRow = 0xD5u, outsideTile = 0x51u;
                    EXPECT_FALSE(work.locate(span, cta, outsideRow, outsideTile));
                    EXPECT_EQ(outsideRow, 0xD5u);
                    EXPECT_EQ(outsideTile, 0x51u);
                }
    }

    /** @test Contracted writes still ask the arena to prepare exactly the original materialized outputs. */
    TEST(GraphComposerContract, ResidentHostedPostPreservesWritePreparation)
    {
        using B = BufferId;
        auto out = StageBufferContract::build();
        deepseek4::appendResidentPostWrites(out, StageBufferContract::build()
            .addPreallocatedOutput(B::MOE_CANONICAL_ROUTE_CONTRIBUTIONS, "FP32")
            .addPreallocatedOutput(B::ATTN_PROJ)
            .addOutput(deepseek4::DSV4_OA, "FP32"));
        deepseek4::appendResidentPostWrites(out, StageBufferContract::build()
            .addInOut(B::ATTN_PROJ, "FP32")
            .addPreallocatedOutput(deepseek4::DSV4_OA, "FP32"));
        ASSERT_EQ(out.allWrites().size(), 3u);
        EXPECT_TRUE(out.allArenaReads().empty());
        const auto prepare = out.writesRequiringPrepare();
        ASSERT_EQ(prepare.size(), 2u);
        EXPECT_EQ(prepare[0].id, B::ATTN_PROJ);
        EXPECT_EQ(prepare[0].access, BufferAccess::WRITE);
        EXPECT_STREQ(prepare[0].dtype, "FP32");
        EXPECT_EQ(prepare[1].id, deepseek4::DSV4_OA);
        EXPECT_THROW(deepseek4::appendResidentPostWrites(out, StageBufferContract::build().addOutput(deepseek4::DSV4_OA, "INT32")),
            std::logic_error);
    }

    /** @test A 512-row retained hosted phase never reserves the retired floating GEMM redirect. */
    TEST(GraphComposerContract, ResidentHostedWorkspacePreservesCanonicalNamedExtents)
    {
        const auto size = [](const WorkspaceRequirements &req, const char *name) {
            const auto view = std::find_if(req.buffers.begin(), req.buffers.end(),
                [&](const auto &buffer) { return buffer.name == name; });
            return view == req.buffers.end() ? std::size_t{0} : view->size_bytes;
        };
        using namespace MoEWorkspaceBuffers;
        for (const int m : {1, 128, 512})
        {
            const auto rows = static_cast<std::size_t>(m);
            const auto req = deepseek4::ResidentPostWorkspaceGeometry{m, 4096, 2048, 256, 6, 16384}.declare();
            ASSERT_EQ(size(req, GemmWorkspaceBuffers::CUDA_FP32_MAPPED_REDIRECT), 0u);
            EXPECT_EQ(size(req, CUDA_ROUTER_Q8_GATE_WEIGHTS), 0u);
            EXPECT_EQ(size(req, GemmWorkspaceBuffers::QUANT_A), rows * 16384u);
            EXPECT_EQ(size(req, GemmWorkspaceBuffers::SCALES_A_BLOCKWISE), rows * 512u * sizeof(float));
            EXPECT_EQ(size(req, ROUTE_LOGITS), rows * 256u * sizeof(float));
            EXPECT_EQ(size(req, GROUP_ORIGINAL_TO_GROUPED), rows * 6u * sizeof(int));
            EXPECT_EQ(size(req, CUDA_PREFILL_WORK_DIRECTORY),
                cuda::moe::GroupedImmaDirectoryStorage::forGeometry(rows * 6u, 256u).words() * sizeof(uint32_t));
        }
        const auto floating = deepseek4::ResidentPostWorkspaceGeometry{7, 4096, 2048, 256, 6, 0}.declare();
        EXPECT_EQ(size(floating, GemmWorkspaceBuffers::QUANT_A), 0u);
        EXPECT_THROW((void)(deepseek4::ResidentPostWorkspaceGeometry{512, 4096, 2048, 256, 6, 1025}.declare()),
            std::invalid_argument);
    }

    /** @test Keep the independent CPU chain while retiring one CUDA ticket round trip inside a resident region. */
    TEST(GraphComposerContract, ResidentHostedRegionPreservesSubmissionAndRejectsOtherProducers)
    {
        enum class Shape { Complete, Coalesced, CoalescedWithFence, RetireAfterRelease, WrongPublisher, UnwitnessedFence,
                           ForeignGPUEdge, EarlyHostCompletion, WrongReturnEdge, SecondReturnConsumer };
        for (const auto shape : {Shape::Complete, Shape::Coalesced, Shape::CoalescedWithFence, Shape::RetireAfterRelease,
                                 Shape::WrongPublisher, Shape::UnwitnessedFence, Shape::ForeignGPUEdge,
                                 Shape::EarlyHostCompletion, Shape::WrongReturnEdge, Shape::SecondReturnConsumer})
        {
            SCOPED_TRACE(static_cast<int>(shape));
            ComputeGraph graph;
            const auto graphics = DeviceId::cuda(0), cpu = DeviceId::cpu();
            graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
            for (const auto *name : {"attention", "packet", "independent_gpu", "pre_host", "acquire", "commit", "after"})
                graph.addNode(name, gpuStage(name), graphics);
            graph.addNode("cpu_entry", std::make_unique<ContractStage>("dispatch", cpu, false, true,
                shape == Shape::EarlyHostCompletion ? ManualGraphBoundaryScheduling::BetweenExecutableLaunches
                                                   : ManualGraphBoundaryScheduling::ConcurrentTicketService), cpu);
            graph.addNode("cpu_return", std::make_unique<ContractStage>("return", cpu, false, true,
                ManualGraphBoundaryScheduling::ConcurrentTicketService, ConcurrentManualFailureRole::DeviceIngressPublisher), cpu);
            const bool coalesced = shape == Shape::Coalesced;
            const bool fence = shape == Shape::CoalescedWithFence || shape == Shape::UnwitnessedFence;
            const auto *const cut = coalesced ? "packet" : "pre_host";
            graph.addDependency("packet", "attention");
            graph.addDependency("pre_host", "packet");
            graph.addDependency("cpu_entry", "packet");
            if (fence)
            {
                graph.addNode("old_local_writer", gpuStage("local_writer"), graphics);
                graph.addDependency("old_local_writer", "packet");
                graph.addDependency("pre_host", "old_local_writer");
                graph.addDependency("cpu_entry", "old_local_writer");
                graph.addDependency("cpu_entry", cut);
            }
            graph.addTypedDependency("cpu_entry", cut, GraphDependencyKind::HostSubmissionOrder);
            graph.addDependency("cpu_return", "cpu_entry");
            const bool separateRetirement = shape == Shape::RetireAfterRelease || shape == Shape::WrongPublisher;
            if (separateRetirement)
            {
                graph.addNode("cpu_retire", std::make_unique<ContractStage>("retire mapped CPU lease", cpu, false, true,
                    ManualGraphBoundaryScheduling::ConcurrentTicketService), cpu);
                graph.addDependency("cpu_retire", "cpu_return");
            }
            graph.addDependency("acquire", "pre_host");
            graph.addTypedDependency("acquire", separateRetirement ? "cpu_retire" : "cpu_return", shape == Shape::WrongReturnEdge
                ? GraphDependencyKind::ScratchOrder : GraphDependencyKind::DataFlow);
            graph.addDependency("commit", "acquire");
            graph.addDependency("after", "commit");
            graph.setHeterogeneousTicketUnitContract(cut, {.identity = "original.layer.ticket",
                .disposition = GraphHeterogeneousTicketUnitDisposition::BeforeManualBoundary});
            if (shape == Shape::ForeignGPUEdge) graph.addDependency("cpu_return", "independent_gpu");
            if (shape == Shape::SecondReturnConsumer) graph.addDependency("after", "cpu_return");
            std::vector<std::string> members{"packet", "pre_host", "acquire", "commit"};
            if (fence) members.push_back("old_local_writer");
            const auto exports = graph.discoverLocalRegionExports(members, "commit");
            GraphComposer composer(graph);
            const auto lower = [&] {
                HostedMegakernelService ticket{.dispatch = composer.ref("packet"), .cutpoint = composer.ref(cut),
                    .acquire = composer.ref("acquire"),
                    .return_publisher = composer.ref(shape == Shape::WrongPublisher ? "cpu_retire" : "cpu_return"),
                    .service = {composer.ref("cpu_entry"), composer.ref("cpu_return")},
                    .submission_fences = {}};
                if (separateRetirement) ticket.service.push_back(composer.ref("cpu_retire"));
                if (shape == Shape::CoalescedWithFence) ticket.submission_fences.push_back(composer.ref("old_local_writer"));
                LocalMegakernelRegionSpec spec{.members = {}, .terminal = composer.ref("commit"),
                    .replacement = gpuStage("packed_post"), .capture_policy = std::nullopt};
                for (const auto &name : members) spec.members.push_back(composer.ref(name));
                return lowerHostedMegakernelRegion(graph, std::move(spec), std::move(ticket));
            };
            if (shape != Shape::Complete && !coalesced && shape != Shape::CoalescedWithFence && shape != Shape::RetireAfterRelease)
            {
                const auto nodes = graph.getExecutionOrder();
                const auto generation = graph.topologyGeneration();
                EXPECT_THROW(lower(), std::invalid_argument);
                EXPECT_EQ(graph.getExecutionOrder(), nodes);
                EXPECT_EQ(graph.topologyGeneration(), generation);
                continue;
            }
            // The ordinary contraction cannot turn device-completion order
            // into a CPU submission order or remove the returning edge.
            EXPECT_THROW(graph.replaceClosedLocalRegion(members, "commit", gpuStage("packed_post"), exports,
                LocalRegionCapturePolicy::HeterogeneousTicketLocal), std::invalid_argument);
            ASSERT_NO_THROW((void)lower());
            ASSERT_NO_THROW(graph.validateDeclarativeInvariants());
            EXPECT_EQ(graph.getNode("packet"), nullptr);
            EXPECT_EQ(graph.getNode("acquire"), nullptr);
            const auto *const commit = graph.getNode("commit");
            ASSERT_NE(commit, nullptr);
            ASSERT_TRUE(commit->heterogeneous_ticket_unit_contract);
            EXPECT_EQ(commit->heterogeneous_ticket_unit_contract->identity, "original.layer.ticket");
            EXPECT_EQ(graph.dependencyEdges("commit"), (std::vector{GraphDependencyEdge{"attention", GraphDependencyKind::DataFlow}}));
            EXPECT_EQ(graph.dependencyEdges("cpu_entry"), (std::vector{GraphDependencyEdge{"commit", GraphDependencyKind::HostSubmissionOrder}}));
            EXPECT_TRUE(graph.hasDependency("cpu_return", "cpu_entry"));
            if (separateRetirement) EXPECT_TRUE(graph.hasDependency("cpu_retire", "cpu_return"));
            EXPECT_TRUE(graph.hasDependency("after", "commit"));

            // FIFO topological traversal admits next CUDA work before the
            // CPU chain retires. One logical host unit must not be fragmented
            // by those ready GPU siblings, nor manufacture a completion edge.
            const auto &unordered = graph.getExecutionOrder();
            EXPECT_LT(std::find(unordered.begin(), unordered.end(), "after"),
                std::find(unordered.begin(), unordered.end(), "cpu_return"));
            const auto ordered = graph.retainedConcurrentTicketRecordingOrder();
            const auto cutpoint = std::find(ordered.begin(), ordered.end(), "commit");
            ASSERT_NE(cutpoint, ordered.end());
            ASSERT_GE(ordered.end() - cutpoint, separateRetirement ? 5 : 4);
            EXPECT_EQ(cutpoint[1], "cpu_entry");
            EXPECT_EQ(cutpoint[2], "cpu_return");
            if (separateRetirement) EXPECT_EQ(cutpoint[3], "cpu_retire");
            EXPECT_EQ(cutpoint[separateRetirement ? 4 : 3], "after");
            EXPECT_EQ(graph.dependencyEdges("after"), (std::vector{GraphDependencyEdge{"commit", GraphDependencyKind::DataFlow}}));
            graph.addDependency("cpu_return", "after");
            EXPECT_THROW((void)graph.retainedConcurrentTicketRecordingOrder(), std::logic_error);
        }
    }

    // =========================================================================
    // 1. GraphComposer typed declarations & fail-fast invariants
    // =========================================================================

    TEST(GraphComposerContract, DeclaresTypedEdgesAndRejectsInvalidConstruction)
    {
        ComputeGraph graph;
        GraphComposer composer(graph);
        const DeviceId gpu = DeviceId::cuda(0);

        const auto a = composer.add({.name = "a", .stage = gpuStage("a", gpu), .device = gpu});
        const auto b = composer.add({
            .name = "b",
            .stage = gpuStage("b", gpu),
            .device = gpu,
            .data_deps = {a},
        });
        const auto c = composer.add({
            .name = "c",
            .stage = gpuStage("c", gpu),
            .device = gpu,
            .data_deps = {a},
            .order_deps = {b},
        });
        const auto host = composer.add({
            .name = "host_dispatch",
            .stage = manualCPUStage("host_dispatch"),
            .device = DeviceId::cpu(),
            .data_deps = {a},
            .host_submission_deps = {c},
        });

        EXPECT_NO_THROW(graph.validateDeclarativeInvariants());
        EXPECT_TRUE(graph.hasDependency("c", "b"));
        EXPECT_TRUE(graph.hasPath("a", "host_dispatch"));
        EXPECT_FALSE(graph.hasPath("host_dispatch", "a"));

        const auto host_edges = graph.dependencyEdges(host.name());
        ASSERT_EQ(host_edges.size(), 2u);
        EXPECT_EQ(host_edges[0], (GraphDependencyEdge{"a", GraphDependencyKind::DataFlow}));
        EXPECT_EQ(host_edges[1], (GraphDependencyEdge{"c", GraphDependencyKind::HostSubmissionOrder}));

        // Duplicate node names must fail hard instead of silently overwriting.
        EXPECT_THROW(
            composer.add({.name = "b", .stage = gpuStage("b2", gpu), .device = gpu}),
            std::invalid_argument);

        // Foreign graph handle must fail hard.
        ComputeGraph other;
        GraphComposer other_composer(other);
        const auto foreign = other_composer.add({.name = "x", .stage = gpuStage("x", gpu), .device = gpu});
        EXPECT_THROW(
            composer.add({.name = "d", .stage = gpuStage("d", gpu), .device = gpu, .data_deps = {foreign}}),
            std::invalid_argument);

        // HostSubmissionOrder targeting a captured GPU stage must fail hard.
        EXPECT_THROW(
            composer.add({
                .name = "bad_gpu_consumer",
                .stage = gpuStage("bad_gpu_consumer", gpu),
                .device = gpu,
                .host_submission_deps = {c},
            }),
            std::invalid_argument);

        // Cycle introduction via connect() must fail hard without mutating the graph.
        const auto gen_before = graph.topologyGeneration();
        EXPECT_THROW(composer.connect(a, c, GraphDependencyKind::DataFlow), std::invalid_argument);
        EXPECT_EQ(graph.topologyGeneration(), gen_before);
        EXPECT_FALSE(graph.hasDependency("a", "c"));
    }

    // =========================================================================
    // 2. HeterogeneousOverlaySection structural invariants (authority + follower)
    // =========================================================================

    TEST(GraphComposerContract, HeterogeneousOverlayAuthorityAndFollowerSealCleanly)
    {
        const DeviceId gpu0 = DeviceId::cuda(0);
        const DeviceId gpu1 = DeviceId::cuda(1);

        // Authority graph: router -> early_trigger; local_experts + shared_ffn overlap CPU;
        // pre_cpu_cutpoint closes producer unit -> HostSubmissionOrder -> host_dispatch -> post_cpu_join.
        {
            ComputeGraph authority;
            authority.setNativeCaptureEnvelope(
                GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
            GraphComposer c(authority);

            const auto router = c.add({.name = "router", .stage = gpuStage("router", gpu0), .device = gpu0});
            const auto trigger = c.add({
                .name = "ticket_publish",
                .stage = gpuStage("ticket_publish", gpu0),
                .device = gpu0,
                .data_deps = {router},
            });
            const auto local_exp = c.add({
                .name = "local_experts",
                .stage = gpuStage("local_experts", gpu0),
                .device = gpu0,
                .data_deps = {router},
                .order_deps = {trigger},
            });
            const auto shared_ffn = c.add({
                .name = "shared_ffn",
                .stage = gpuStage("shared_ffn", gpu0),
                .device = gpu0,
                .data_deps = {router},
            });
            const auto host_dispatch = c.add({
                .name = "cpu_dispatch",
                .stage = manualCPUStage("cpu_dispatch"),
                .device = DeviceId::cpu(),
                .data_deps = {trigger},
            });
            const auto cpu_return = c.add({
                .name = "cpu_return",
                .stage = manualCPUStage("cpu_return"),
                .device = DeviceId::cpu(),
                .data_deps = {host_dispatch},
            });
            const auto ticket_consume = c.add({
                .name = "ticket_consume",
                .stage = gpuStage("ticket_consume", gpu0),
                .device = gpu0,
                .data_deps = {cpu_return, local_exp},
            });
            const auto ordered_reduce = c.add({
                .name = "ordered_reduce",
                .stage = gpuStage("ordered_reduce", gpu0),
                .device = gpu0,
                .data_deps = {ticket_consume, local_exp},
            });

            ASSERT_NO_THROW(sealHeterogeneousOverlayTicketSection(authority, {
                .router = router,
                .early_trigger = trigger,
                .pre_cpu_gpu_cutpoint = local_exp,
                .ticket_unit_identity = "layer0_pre_cpu_ticket_unit",
                .pre_cpu_overlap_branches = {shared_ffn},
                .manual_host_entry = host_dispatch,
                .post_cpu_join = ordered_reduce,
            }));

            EXPECT_NO_THROW(authority.validateDeclarativeInvariants());
            EXPECT_TRUE(authority.hasDependency("shared_ffn", "ticket_publish"));
            EXPECT_TRUE(authority.hasDependency("local_experts", "shared_ffn"));
            EXPECT_TRUE(authority.hasDependency("cpu_dispatch", "local_experts"));
            ASSERT_TRUE(authority.getNode("local_experts")->heterogeneous_ticket_unit_contract.has_value());
            EXPECT_EQ(
                authority.getNode("local_experts")->heterogeneous_ticket_unit_contract->identity,
                "layer0_pre_cpu_ticket_unit");
            EXPECT_EQ(
                authority.getNode("local_experts")->heterogeneous_ticket_unit_contract->disposition,
                GraphHeterogeneousTicketUnitDisposition::BeforeManualBoundary);
            // Early trigger must NEVER wait on shared_ffn!
            EXPECT_FALSE(authority.hasPath("shared_ffn", "ticket_publish"));
        }

        // Follower graph: symmetric cutpoint, NO early trigger and NO manual host work.
        {
            ComputeGraph follower;
            follower.setNativeCaptureEnvelope(
                GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction);
            GraphComposer c(follower);

            const auto router = c.add({.name = "router", .stage = gpuStage("router", gpu1), .device = gpu1});
            const auto local_exp = c.add({
                .name = "local_experts",
                .stage = gpuStage("local_experts", gpu1),
                .device = gpu1,
                .data_deps = {router},
            });
            const auto shared_ffn = c.add({
                .name = "shared_ffn",
                .stage = gpuStage("shared_ffn", gpu1),
                .device = gpu1,
                .data_deps = {router},
            });
            const auto ordered_reduce = c.add({
                .name = "ordered_reduce",
                .stage = gpuStage("ordered_reduce", gpu1),
                .device = gpu1,
                .data_deps = {local_exp},
            });

            ASSERT_NO_THROW(sealHeterogeneousOverlayTicketSection(follower, {
                .router = router,
                .early_trigger = std::nullopt,
                .pre_cpu_gpu_cutpoint = local_exp,
                .ticket_unit_identity = "layer0_pre_cpu_ticket_unit",
                .pre_cpu_overlap_branches = {shared_ffn},
                .manual_host_entry = std::nullopt,
                .post_cpu_join = ordered_reduce,
            }));

            EXPECT_NO_THROW(follower.validateDeclarativeInvariants());
            EXPECT_TRUE(follower.hasDependency("local_experts", "shared_ffn"));
        }
    }

    TEST(GraphComposerContract, RejectsDelayedCPUTriggerAndFollowerManualWork)
    {
        const DeviceId gpu0 = DeviceId::cuda(0);

        // Defect regression: delaying early_trigger behind shared_ffn/shared_gate MUST fail hard!
        {
            ComputeGraph graph;
            graph.setNativeCaptureEnvelope(
                GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
            GraphComposer c(graph);

            const auto router = c.add({.name = "router", .stage = gpuStage("router", gpu0), .device = gpu0});
            const auto shared_ffn = c.add({
                .name = "shared_ffn",
                .stage = gpuStage("shared_ffn", gpu0),
                .device = gpu0,
                .data_deps = {router},
            });
            // Miswired: ticket_publish waits on shared_ffn (delays CPU wake-up!).
            const auto bad_trigger = c.add({
                .name = "ticket_publish",
                .stage = gpuStage("ticket_publish", gpu0),
                .device = gpu0,
                .data_deps = {router, shared_ffn},
            });
            const auto local_exp = c.add({
                .name = "local_experts",
                .stage = gpuStage("local_experts", gpu0),
                .device = gpu0,
                .data_deps = {router},
            });
            const auto host_dispatch = c.add({
                .name = "cpu_dispatch",
                .stage = manualCPUStage("cpu_dispatch"),
                .device = DeviceId::cpu(),
                .data_deps = {bad_trigger},
            });

            const auto gen_before = graph.topologyGeneration();
            EXPECT_THROW(
                sealHeterogeneousOverlayTicketSection(graph, {
                    .router = router,
                    .early_trigger = bad_trigger,
                    .pre_cpu_gpu_cutpoint = local_exp,
                    .ticket_unit_identity = "layer0_pre_cpu_ticket_unit",
                    .pre_cpu_overlap_branches = {shared_ffn},
                    .manual_host_entry = host_dispatch,
                }),
                std::logic_error);
            EXPECT_EQ(graph.topologyGeneration(), gen_before);
        }

        // Defect regression: follower graph with manual_host_entry MUST fail hard!
        {
            ComputeGraph follower;
            follower.setNativeCaptureEnvelope(
                GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction);
            GraphComposer c(follower);
            const auto router = c.add({.name = "router", .stage = gpuStage("router", gpu0), .device = gpu0});
            const auto local_exp = c.add({
                .name = "local_experts",
                .stage = gpuStage("local_experts", gpu0),
                .device = gpu0,
                .data_deps = {router},
            });
            const auto host_dispatch = c.add({
                .name = "cpu_dispatch",
                .stage = manualCPUStage("cpu_dispatch"),
                .device = DeviceId::cpu(),
                .data_deps = {router},
            });

            EXPECT_THROW(
                sealHeterogeneousOverlayTicketSection(follower, {
                    .router = router,
                    .early_trigger = std::nullopt,
                    .pre_cpu_gpu_cutpoint = local_exp,
                    .ticket_unit_identity = "layer0_pre_cpu_ticket_unit",
                    .manual_host_entry = host_dispatch,
                }),
                std::logic_error);
        }

        // Defect regression: manual_host_entry waiting on post_cpu_join (e.g. shared_gate after AR) MUST fail!
        {
            ComputeGraph graph;
            graph.setNativeCaptureEnvelope(
                GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
            GraphComposer c(graph);
            const auto router = c.add({.name = "router", .stage = gpuStage("router", gpu0), .device = gpu0});
            const auto local_exp = c.add({
                .name = "local_experts",
                .stage = gpuStage("local_experts", gpu0),
                .device = gpu0,
                .data_deps = {router},
            });
            const auto post_join = c.add({
                .name = "shared_gate",
                .stage = gpuStage("shared_gate", gpu0),
                .device = gpu0,
                .data_deps = {local_exp},
            });
            const auto host_dispatch = c.add({
                .name = "cpu_dispatch",
                .stage = manualCPUStage("cpu_dispatch"),
                .device = DeviceId::cpu(),
                .data_deps = {post_join},
            });

            EXPECT_THROW(
                sealHeterogeneousOverlayTicketSection(graph, {
                    .router = router,
                    .pre_cpu_gpu_cutpoint = local_exp,
                    .ticket_unit_identity = "layer0_pre_cpu_ticket_unit",
                    .manual_host_entry = host_dispatch,
                    .post_cpu_join = post_join,
                }),
                std::logic_error);
        }
    }

    // =========================================================================
    // 3. LocalMegakernelLowering automatic export & capture-policy preservation
    // =========================================================================

    TEST(GraphComposerContract, LocalMegakernelLoweringPreservesExportsAndTicketCutpoint)
    {
        const DeviceId gpu = DeviceId::rocm(0);
        ComputeGraph graph;
        graph.setNativeCaptureEnvelope(
            GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
        GraphComposer c(graph);

        const auto prev_ar = c.add({.name = "prev_ar", .stage = gpuStage("prev_ar", gpu, true), .device = gpu});
        const auto norm = c.add({.name = "norm", .stage = gpuStage("norm", gpu), .device = gpu, .data_deps = {prev_ar}});
        const auto proj = c.add({.name = "proj", .stage = gpuStage("proj", gpu), .device = gpu, .data_deps = {norm}});
        const auto conv = c.add({.name = "conv", .stage = gpuStage("conv", gpu), .device = gpu, .data_deps = {proj}});
        const auto out = c.add({
            .name = "out_proj",
            .stage = gpuStage("out_proj", gpu),
            .device = gpu,
            .data_deps = {conv},
            .ticket_unit = GraphHeterogeneousTicketUnitContract{
                .identity = "layer0_unit",
                .disposition = GraphHeterogeneousTicketUnitDisposition::BeforeManualBoundary,
            },
        });
        // Independent outside reader of interior `norm` (mirrors hc_injection!)
        const auto side_reader = c.add({
            .name = "hc_injection",
            .stage = gpuStage("hc_injection", gpu),
            .device = gpu,
            .data_deps = {norm},
        });
        const auto next_ar = c.add({
            .name = "next_ar",
            .stage = gpuStage("next_ar", gpu, true),
            .device = gpu,
            .data_deps = {out},
        });

        const auto fused = lowerLocalMegakernelRegion(graph, {
            .members = {norm, proj, conv, out},
            .terminal = out,
            .replacement = gpuStage("gdn_megakernel", gpu),
        });

        EXPECT_EQ(fused.name(), "out_proj");
        EXPECT_EQ(graph.size(), 4u); // prev_ar, out_proj (megakernel), hc_injection, next_ar
        EXPECT_TRUE(graph.hasDependency("out_proj", "prev_ar"));
        EXPECT_TRUE(graph.hasDependency("hc_injection", "out_proj"));
        EXPECT_TRUE(graph.hasDependency("next_ar", "out_proj"));
        ASSERT_TRUE(graph.getNode("out_proj")->heterogeneous_ticket_unit_contract.has_value());
        EXPECT_EQ(
            graph.getNode("out_proj")->heterogeneous_ticket_unit_contract->identity,
            "layer0_unit");
        EXPECT_NO_THROW(graph.validateDeclarativeInvariants());

        // Attempting to absorb a collective stage into a local megakernel must fail cleanly.
        const auto gen_before = graph.topologyGeneration();
        EXPECT_THROW(
            lowerLocalMegakernelRegion(graph, {
                .members = {fused, next_ar},
                .terminal = next_ar,
                .replacement = gpuStage("bad_fused_ar", gpu),
            }),
            std::invalid_argument);
        EXPECT_EQ(graph.topologyGeneration(), gen_before);
        EXPECT_NE(graph.getNode(side_reader.name()), nullptr);
    }

} // namespace
} // namespace llaminar2

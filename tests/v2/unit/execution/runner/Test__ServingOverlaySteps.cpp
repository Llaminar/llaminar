/**
 * @file Test__ServingOverlaySteps.cpp
 * @brief What the other ranks hear of a serving window with experts on CPUs, and in which order.
 *
 * The runner, its step object and the coordinator of the expert ranks are those of production. The MPI context and the
 * publisher of the tickets write every message into one list, so the test needs neither ranks nor devices.
 */
#include "execution/moe/MoEOverlayInferenceTransactionService.h"
#include "execution/runner/OrchestrationRunner.h"
#include "execution/serving/GPUServingSession.h"
#include "execution/serving/IServingHostSteps.h"
#include "mocks/MockMPIContext.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
/** @brief The friend of the runner: gives a runner without a model the owners that a serving window needs. */
class OrchestrationRunnerResolvedAdmissionTestAccess
{
public:
    static void adopt(OrchestrationRunner &runner, std::shared_ptr<MoEOverlayInferenceTransactionCoordinator> coordinator,
        std::shared_ptr<MoEOverlayResidencyAuthority> authority, int seats)
    {
        runner.moe_overlay_inference_transaction_coordinator_ = std::move(coordinator);
        runner.moe_expert_overlay_residency_authority_ = std::move(authority);
        runner.moe_overlay_collective_generation_id_ = 7;
        runner.plan_.runtime.overlay_serving_seats = seats;
    }
    static bool bind(OrchestrationRunner &runner, IServingWindowDevice &window, std::string &error) { return runner.bindServingOverlaySteps(window, error); }
};
} // namespace llaminar2

namespace
{
using namespace llaminar2;
using Log = std::vector<std::string>;
using Role = MoEOverlayInferenceGraphRole;

/** @brief Two ranks, of which this process is the first. Every broadcast becomes a line with its words. */
class LoggedMPI final : public test::MockMPIContext
{
public:
    explicit LoggedMPI(Log &log) : MockMPIContext(0, 2), log_(log) {}
    void broadcast_int32(std::int32_t *data, std::size_t count, int root) const override
    {
        std::string line = "broadcast from " + std::to_string(root) + ":";
        for (std::size_t i = 0; i < count; ++i) line += " " + std::to_string(data[i]);
        log_.push_back(std::move(line));
    }

private:
    Log &log_;
};

/** @brief The ticket lane to the expert rank. */
class LoggedPublisher final : public IMoEOverlayInferenceTransactionPublisher
{
public:
    explicit LoggedPublisher(Log &log) : log_(log) {}
    bool refuses = false;
    bool beginCommand(const MoEOverlayInferenceCommandIdentity &command, std::string *error) override
    {
        log_.push_back("command " + std::to_string(command.command_id) + " begins");
        command_ = command;
        ordinal_ = 1;
        if (refuses && error) *error = "the expert rank is gone";
        return !refuses;
    }
    MoEOverlayPublishedInferenceTransaction publish(const MoEOverlayInferenceExecutionDescriptor &d) override
    {
        log_.push_back((d.graph_role == Role::MainPrefill ? "prompt rows " : "requests ") +
            std::to_string(d.graph_role == Role::MainPrefill ? d.physical_rows_per_request : d.request_count));
        MoEOverlayPublishedInferenceTransaction result;
        result.ticket = makeMoEOverlayInferenceExecutionTicket(topology_, command_, ordinal_++, d.logical_step_id, d.placement_epoch, d.graph_role, d.request_count,
            d.logical_rows_per_request, d.physical_rows_per_request, d.draft_depth, d.sidecar_depth, d.prefill_schedule_workload, d.retired_decode_progress_tokens);
        result.ok = true;
        return result;
    }
    bool retire(const MoEOverlayPublishedInferenceTransaction &, std::string *) override { log_.push_back("experts returned"); return true; }
    bool complete(std::uint64_t, std::uint64_t, std::string *) override { log_.push_back("command ends"); return true; }
    bool abort(std::uint64_t, int, std::string *) override { log_.push_back("command aborted"); return true; }
    const MoEOverlayInferenceTopologyIdentity &topologyIdentity() const noexcept override { return topology_; }

private:
    Log &log_;
    MoEOverlayInferenceTopologyIdentity topology_{.workspace_generation = 71, .topology_fingerprint_low = 1, .topology_fingerprint_high = 2, .source_world_rank = 0, .target_world_rank = 1};
    MoEOverlayInferenceCommandIdentity command_{};
    std::uint64_t ordinal_ = 1;
};

/** @brief The window of the session: only keeps the steps that it is given. */
class Window final : public IServingWindowDevice
{
public:
    explicit Window(bool hosted) : hosted_(hosted) {}
    IServingHostSteps *steps = nullptr;
    bool bindHostSteps(IServingHostSteps *given) override { if (hosted_) steps = given; return hosted_; }
    int seats() const override { return 4; }
    int context() const override { return 64; }
    std::uint64_t arithmeticIdentity() const override { return 1; }
    bool reusesPrefixes() const override { return false; }
    int pageTokens() const override { return 16; }
    std::string refuses(const ServingBatchRequest &) const override { return {}; }
    bool prepareSeat(int, const ServingBatchRequest &, std::span<const std::int32_t>, std::string &) override { return false; }
    bool writeTokens(int, std::uint32_t, std::span<const std::int32_t>, std::string &) override { return false; }
    ServingPageBuffer &staging() override { return buffer_; }
    bool stage(std::uint32_t, bool, bool, std::string &) override { return false; }
    const ServingPageBuffer *collect(int, std::uint32_t, std::uint32_t, ServingStateSource, bool, std::string &) override { return nullptr; }
    bool run(std::span<const serving_step::Command>, std::uint32_t, ServingWindowResult &, std::string &) override { return false; }

private:
    const bool hosted_;
    ServingPageBuffer buffer_;
};

/** @brief One card with the dense layers on rank 0, one CPU expert shard on rank 1. */
MoERoutedExpertPlacementPlan placement()
{
    MoERoutedExpertPlacementPlan plan;
    plan.enabled = true;
    plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
    plan.continuation_domain = plan.shared_expert_domain = "cards";
    plan.residency_policy = RoutedExpertResidencyPolicy::StaticById;
    for (int rank = 0; rank < 2; ++rank)
    {
        RoutedExpertDomain domain;
        domain.name = rank ? "sockets" : "cards";
        domain.scope = ExecutionDomainScope::GLOBAL;
        domain.backend = rank ? CollectiveBackendType::HOST : CollectiveBackendType::NCCL;
        domain.participants = {rank ? GlobalDeviceAddress::cpu(1, "node") : GlobalDeviceAddress::cuda(0, 0, "node")};
        domain.world_ranks = {rank};
        domain.owner_rank = rank;
        domain.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        plan.domains.push_back(domain);
        plan.routed_tiers.push_back({.name = domain.name, .domain = domain.name, .priority = rank, .fallback = rank == 1});
    }
    for (int layer = 0; layer < 2; ++layer) plan.placements.push_back({.layer = layer, .routed_expert_tier = {0, 0, 1, 1}});
    return plan;
}

class ServingOverlaySteps : public ::testing::Test
{
protected:
    ServingOverlaySteps()
    {
        MoERoutedExpertModelMetadata metadata;
        metadata.num_layers = metadata.main_inference_layer_count = 2;
        metadata.num_experts = 4;
        metadata.d_model = 16;
        metadata.routed_intermediate_size = 8;
        metadata.routed_quant_type = "F32";
        authority = std::make_shared<MoEOverlayResidencyAuthority>(MoEOverlayResidencyAuthority::Config{
            .initial_plan = placement(), .model_metadata = metadata, .maintenance_mode = MoERebalanceRuntimeMode::Off});
        using Plan = MoEOverlayInferenceCoordinatorGraphPlan;
        using Segment = MoEOverlayInferenceCoordinatorSegmentRole;
        using Kind = MoEOverlayInferenceSegmentMaterializationKind;
        coordinator = std::make_shared<MoEOverlayInferenceTransactionCoordinator>(MoEOverlayInferenceTransactionCoordinator::Config{
            .publishers = {publisher},
            .graph_plan = Plan::sealAfterSynchronizedMaterialization(71u, {
                {.role = Segment::Continuation, .materialization = Kind::NativeDeviceExecutable, .world_rank = 0, .local_participant_count = 1u},
                {.role = Segment::ExpertFollower, .materialization = Kind::EagerHostGraph, .world_rank = 1, .local_participant_count = 1u}}),
            .continuation_participant_count = 1, .ticket_authority_participant_index = 0,
            .participant_completion_boundaries = {MoEOverlayInferenceCompletionBoundaryKind::HostSynchronous},
            .max_transactions_per_command = 2, .max_mtp_draft_depth = 0, .residency_authority = authority});
        OrchestrationConfig config;
        config.device_for_this_rank = GlobalDeviceAddress::cpu();
        config.prefix_cache.enabled = false;
        RankExecutionPlan plan;
        plan.hostname = "localhost";
        plan.last_layer = 1;
        plan.has_embedding = plan.has_lm_head = true;
        plan.primary_device = GlobalDeviceAddress::cpu();
        plan.runtime.prefix_cache.enabled = false;
        runner = std::make_unique<OrchestrationRunner>(std::move(config), plan, std::unique_ptr<IInferenceRunner>{}, std::make_shared<LoggedMPI>(log));
        runner->setMPICoordinatedMode(true);
        OrchestrationRunnerResolvedAdmissionTestAccess::adopt(*runner, coordinator, authority, 4);
        log.clear();
        EXPECT_TRUE(OrchestrationRunnerResolvedAdmissionTestAccess::bind(*runner, window, error)) << error;
    }
    ~ServingOverlaySteps() override
    {
        log.clear(); // The end of the runner is not part of the test.
    }
    /** @brief What the launch of a body does on the card that owns the tickets. */
    void body(Role role, int requests, int rows)
    {
        ASSERT_TRUE(window.steps->begin(error)) << error;
        EXPECT_EQ(authority->activeTicketCount(), 1u) << "a body holds the placement that it uses";
        const auto graph = coordinator->beginParticipantGraph({.graph_role = role, .placement_epoch = coordinator->currentPlacementEpoch(), .request_count = requests,
            .logical_rows_per_request = rows, .physical_rows_per_request = rows}, 0);
        ASSERT_TRUE(graph.ok) << graph.error;
        ASSERT_TRUE(coordinator->armParticipantGraph(graph));
        ASSERT_TRUE(coordinator->finishParticipantGraph(graph, true));
        ASSERT_TRUE(window.steps->end(role == Role::MainDecode ? requests : 0, error)) << error;
        EXPECT_EQ(authority->activeTicketCount(), 0u) << "between two bodies experts may move";
    }

    Log log;
    std::string error;
    std::shared_ptr<LoggedPublisher> publisher = std::make_shared<LoggedPublisher>(log);
    std::shared_ptr<MoEOverlayResidencyAuthority> authority;
    std::shared_ptr<MoEOverlayInferenceTransactionCoordinator> coordinator;
    Window window{true};
    std::unique_ptr<OrchestrationRunner> runner;
};
const std::string kWindow = "broadcast from 0: " + std::to_string(static_cast<int>(OrchestrationRunner::MPICommand::SERVING_WINDOW));

/** @test A window is one command: its tag, a ticket for each body, its end, and then its decode rows. Binding alone says nothing. */
TEST_F(ServingOverlaySteps, AWindowIsOneCommandWithATicketForEachBody)
{
    ASSERT_NE(window.steps, nullptr);
    EXPECT_EQ(log, Log{});
    ASSERT_TRUE(window.steps->open(true, error)) << error;
    ASSERT_NO_FATAL_FAILURE(body(Role::MainDecode, 3, 1));
    ASSERT_NO_FATAL_FAILURE(body(Role::MainPrefill, 1, 16));
    ASSERT_TRUE(window.steps->close(error)) << error;
    EXPECT_EQ(log, (Log{kWindow, "command 1 begins", "requests 3", "experts returned", "prompt rows 16", "experts returned", "command ends", "broadcast from 0: 3"}));
    log.clear();
    window.steps->abort(); // Without an open window there is nothing to end.
    EXPECT_EQ(log, Log{});
    ASSERT_TRUE(window.steps->open(true, error)) << error;
    ASSERT_NO_FATAL_FAILURE(body(Role::MainDecode, 4, 1));
    ASSERT_TRUE(window.steps->close(error)) << error;
    EXPECT_EQ(log, (Log{kWindow, "command 2 begins", "requests 4", "experts returned", "command ends", "broadcast from 0: 4"}));
}

/** @test An open window that fails aborts its command once, and its tokens are never sent. */
TEST_F(ServingOverlaySteps, AFailedWindowAbortsItsCommand)
{
    ASSERT_TRUE(window.steps->open(true, error)) << error;
    ASSERT_NO_FATAL_FAILURE(body(Role::MainDecode, 2, 1));
    EXPECT_FALSE(window.steps->open(true, error)) << "two windows at once";
    window.steps->abort();
    window.steps->abort();
    EXPECT_EQ(log, (Log{kWindow, "command 1 begins", "requests 2", "experts returned", "command aborted"}));
    EXPECT_FALSE(window.steps->begin(error));
    EXPECT_FALSE(window.steps->close(error));
}

/** @test open() can fail when the tag is already out. Nothing follows it, neither a body nor tokens. */
TEST_F(ServingOverlaySteps, ACommandThatDoesNotBeginIsNotFollowedByAnything)
{
    publisher->refuses = true;
    EXPECT_FALSE(window.steps->open(true, error));
    EXPECT_NE(error, "");
    window.steps->abort();
    ASSERT_GE(log.size(), 2u);
    EXPECT_EQ(log[0], kWindow);
    EXPECT_EQ(log[1], "command 1 begins");
    for (std::size_t i = 2; i < log.size(); ++i) EXPECT_EQ(log[i], "command aborted");
}

/** @test The session and the placement must agree about CPU experts. */
TEST_F(ServingOverlaySteps, AWindowWithoutHostBodiesIsNoSessionOfThisPlacement)
{
    Window other{false};
    EXPECT_FALSE(OrchestrationRunnerResolvedAdmissionTestAccess::bind(*runner, other, error));
    EXPECT_EQ(other.steps, nullptr);
    EXPECT_EQ(log, Log{});
}
} // namespace

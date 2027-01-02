/**
 * @file OrchestrationRunnerServingOverlay.cpp
 * @brief The other ranks of a serving session whose steps need experts on CPUs.
 *
 * One SERVING_WINDOW command covers one window of the session. Its bodies are graph sequences of the ExpertOverlay transaction
 * protocol, as the graphs of an ordinary decode command are: the card that owns the ticket publishes it at the launch, and the
 * expert ranks follow tickets until the command is complete. Every sequence has its own placement epoch, so expert movement can
 * publish a new placement between two bodies, never inside one.
 */
#include "OrchestrationRunnerInternal.h"

#include "execution/serving/GPUServingSession.h"
#include "execution/serving/IServingHostSteps.h"
#include "utils/Logger.h"

#include <limits>
#include <optional>
#include <stdexcept>

namespace llaminar2
{
/** @brief The rank of the session: open, feed and end the command of a window. */
class OrchestrationRunner::ServingOverlaySteps final : public IServingHostSteps
{
public:
    explicit ServingOverlaySteps(OrchestrationRunner &runner) : runner_(runner) {}

    bool open(std::string &error) override
    {
        auto &r = runner_;
        const auto refuse = [&](std::string why) { return fail(error, std::move(why)); };
        const auto &authority = r.moe_expert_overlay_residency_authority_;
        const auto context = r.moe_expert_overlay_mpi_ctx_ ? r.moe_expert_overlay_mpi_ctx_ : r.mpi_ctx_;
        if (window_) return refuse("the window before this one is still open");
        if (!r.moe_overlay_inference_transaction_coordinator_ || !authority || !context || !r.mpi_coordinated_mode_ || !r.mpi_ctx_ ||
            r.mpi_ctx_->rank() != r.mpi_coordinated_root_rank_ || r.moe_overlay_collective_generation_id_ == 0)
            return refuse("this rank does not lead the ranks with CPU experts");
        // That controller takes its progress from fields that this command does not carry. Experts on CPUs have a host authority.
        if (r.moe_overlay_device_controller_graph_service_) return refuse("expert movement on this placement is controlled by the GPUs");
        if (!r.activateMoEOverlayDemandAtRequestBoundary()) return refuse(r.last_error_);
        r.ensureFiniteDevicePlacementArmed();
        const auto placement = authority->snapshot();
        if (!placement || !placement->valid() || r.moe_overlay_inference_command_sequence_ == std::numeric_limits<std::uint64_t>::max())
            return refuse("there is no valid expert placement");

        window_.emplace(*r.mpi_ctx_, r.moe_overlay_inference_transaction_coordinator_, failure_);
        r.broadcastCommand(MPICommand::SERVING_WINDOW);
        window_->all_ranks.markPublished();
        return window_->command.begin(context->rank(), {.request_generation = r.moe_overlay_collective_generation_id_,
            .command_id = ++r.moe_overlay_inference_command_sequence_, .initial_placement_epoch = placement->epoch}, &error) || refuse(error);
    }
    bool begin(std::string &error) override { return (window_ && window_->command.beginGraphSequence(0, &error)) || fail(error, error); }
    bool end(std::string &error) override { return (window_ && window_->command.retireGraphSequence(&error)) || fail(error, error); }
    bool close(std::uint64_t committed, std::string &error) override
    {
        auto &r = runner_;
        if (!window_ || !window_->command.complete(&error)) return fail(error, error);
        // The expert ranks see tickets, not tokens. Their movement needs the same count as the one of this rank.
        auto tokens = static_cast<std::int32_t>(committed);
        r.mpi_ctx_->broadcast_int32(&tokens, 1, r.mpi_coordinated_root_rank_);
        window_->all_ranks.markCompleted();
        window_.reset();
        // The placement of the last body is released, so a new one may be published now.
        return !committed || r.maybeApplyMoERebalance(committed) || fail(error, "expert movement after a serving window failed: " + r.last_error_);
    }
    void abort() noexcept override { window_.reset(); }

private:
    bool fail(std::string &error, std::string why)
    {
        error = why.empty() ? "the command of a serving window is not open" : std::move(why);
        failure_ = error;
        return false;
    }

    /** @brief One command. Destroyed before it is complete, it ends the expert ranks' wait first and then, as every published command, the world. */
    struct Window
    {
        Window(const IMPIContext &mpi, std::shared_ptr<MoEOverlayInferenceTransactionCoordinator> coordinator, const std::string &failure)
            : all_ranks(&mpi, true, "SERVING_WINDOW", &failure), command(std::move(coordinator)) {}
        ScopedMPIRootCommandFailureAbort all_ranks;
        ScopedMoEOverlayRootCommand command;
    };
    OrchestrationRunner &runner_;
    std::string failure_;
    std::optional<Window> window_;
};

void OrchestrationRunner::ServingOverlayStepsDeleter::operator()(ServingOverlaySteps *steps) const noexcept { delete steps; }

bool OrchestrationRunner::bindServingOverlaySteps(IServingWindowDevice &window, std::string &error)
{
    serving_overlay_steps_.reset(new ServingOverlaySteps(*this));
    const bool hosted = window.bindHostSteps(serving_overlay_steps_.get());
    if (!hosted) serving_overlay_steps_.reset();
    if (hosted == (plan_.runtime.overlay_serving_seats > 0)) return true;
    error = "the serving session and the placement disagree about experts on CPUs";
    return false;
}

void OrchestrationRunner::followServingWindow()
{
    const auto check = [this](bool good, const std::string &why) { if (!good) terminateFailedMPIWorkerCommand("SERVING_WINDOW", why); };
    check(moe_overlay_inference_transaction_follower_ != nullptr, "this rank has no experts for a serving window");
    check(activateMoEOverlayDemandAtRequestBoundary(), last_error_);
    const auto followed = moe_overlay_inference_transaction_follower_->runOneCommand();
    check(followed.ok, followed.error);
    std::int32_t committed = 0;
    mpi_ctx_->broadcast_int32(&committed, 1, mpi_coordinated_root_rank_);
    check(committed >= 0, "the session reported a negative number of tokens");
    PerfStatsCollector::addCounter("moe_overlay_transaction", "follower_serving_windows", 1.0, "decode", {},
        {{"transactions", std::to_string(followed.executed_transactions)}, {"token_state_mutated", "false"}});
    if (committed && moe_expert_overlay_maintenance_service_)
        check(maybeApplyMoERebalance(static_cast<std::uint64_t>(committed)), last_error_);
}
} // namespace llaminar2

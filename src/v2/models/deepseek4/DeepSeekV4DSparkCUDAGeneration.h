/**
 * @file DeepSeekV4DSparkCUDAGeneration.h
 * @brief Participant-local native CUDA DSpark generation using one device-controlled parent.
 *
 * The original runner owns that frontier and request lifetime. The exact retained
 * target, draft and accepted-state members share its serial workspace and do not
 * introduce another execution participant or response authority.
 */
#pragma once

#include "DeepSeekV4SpeculativeTicket.h"
#include "DeepSeekV4DSparkCUDAColdRequirements.h"
#include "DeepSeekV4DSparkCPUProposalGraph.h"
#include "execution/config/DecodeStepBudget.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "models/deepseek4/DeepSeekV4PreparedDrafter.h"

#include "kernels/common/SamplingMath.h"
#include "kernels/deepseek4/DeepSeekV4DSparkStatePublication.h"
#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include <functional>
#include <string>
#include <array>
#include <optional>
#include <vector>

namespace llaminar2
{
class BufferArena;
class DeepSeekV4Graph;
class IKVCache;
class FrozenModelWeightSet;
class DeviceGraphExecutor;
class IDeviceContext;
class IGPUGraphCapture;
class IWorkerGPUContext;
class IBackend;
struct WorkspaceGraphParticipant;
}

namespace llaminar2::deepseek4
{
/** @brief Target policy that never reads draft probabilities or a random seed for greedy decisions. */
struct DSparkCUDAGreedyRequest
{
    bool penalties = false; ///< The values are resident request data; only their use is captured.
    bool operator==(const DSparkCUDAGreedyRequest &) const = default;
};


/** @brief Explicit compact target law, independent of the authored compact draft law. */
struct DSparkCUDACompactRequest
{
    int topK; ///< 1 to 256, or 0 for the complete vocabulary.
    float topP, temperature;
    bool penalties = false; ///< See DSparkCUDAGreedyRequest.
    bool operator==(const DSparkCUDACompactRequest &) const = default;
};

/** @brief Target law of one retained parent; its scalars are part of the captured identity. */
using DSparkCUDALaw = std::variant<DSparkCUDAGreedyRequest, DSparkCUDACompactRequest>;

/** @brief The immutable CUDA request law and explicit fixed retained comparison cap. */
struct DSparkCUDAGenerationRequest
{
    DSparkCUDALaw sampling;
    int comparisons;
    std::uint64_t seed;
    std::span<const std::int32_t> stops; ///< Same borrowed immutable stop IDs as the owning request.
    DSparkVerificationPrice price{};     ///< Host curve covering every retained width; adaptive depth only.
};

/** @brief Retired work for one native CUDA publication, excluding future retained capacity. */
struct DSparkCUDAWindowResult
{
    std::span<const std::int32_t> tokens; ///< New response bytes only; valid until the next publication/reset.
    int committed; ///< Newly visible target and draft input rows, which need not equal outputs.
    int transactions, attempted, accepted, rejectedTransactions, verifierRows;
    int lastDepth, lastEmitted;
    bool paused, stopped, contextExhausted;
};

/**
 * @brief Runner side of the target forwards.
 * @details Tensor-parallel members must record their collectives together. A target with CPU experts also needs the
 * host to arm the expert service before each forward, so the runner owns the retained executables of its widths.
 */
class ISpeculativeTargetHost
{
public:
    virtual ~ISpeculativeTargetHost() = default;
    /** @brief Meet all members of the domain at one native capture edge. @return False if a member is missing. */
    [[nodiscard]] virtual bool rendezvous(const std::string &name, void *stream) = 0;
    /** @return The communicator's device-readable abort word; nonzero after a member of the domain failed. */
    [[nodiscard]] virtual const volatile std::uint32_t *abortWord() const = 0;
    /**
     * @brief Retain one serviced forward without launching it.
     * @param width Rows of this forward, in ascending order from one.
     * @param graph Forward graph; it outlives this host's executables.
     * @param stream Generation stream that orders proposals, forwards and commits.
     */
    virtual void materialize(int width, ComputeGraph &graph, void *stream) = 0;
    /**
     * @brief Arm the CPU service, launch one forward and enqueue its commit.
     * @param width Width selected by the accepted ticket.
     * @param tickets Progress of the current window.
     * @param commit Enqueues the commit on the generation stream, after the forward.
     */
    virtual void launch(int width, const SpeculativeTicketCursor &tickets, const std::function<bool(void *)> &commit) = 0;
    /** @brief Retire the last forward of a window whose final ticket was accepted. */
    virtual void finishWindow(const SpeculativeTicketCursor &tickets) = 0;
};

/** @brief All retained CUDA graph members and the one subordinate request controller. */
class DeepSeekV4DSparkCUDAGeneration final
{
public:
    /**
     * @brief Prepare the exact family once on the ordinary target's original owners.
     * @param cold Original admitted CUDA cold declaration.
     * @param original Ordinary paired target and arena; no forwards may yet have been built.
     * @param cache Original committed cache owned by the runner.
     * @param targetWeights Same prepared native target freeze used by that runner.
     * @param sidecar Sole prepared draft owner of the exact paired source.
     * @param memory Exact rank PMA already installed on the original arena and weights.
     */
    DeepSeekV4DSparkCUDAGeneration(const DeepSeekV4DSparkCUDAColdRequirements &cold, DeepSeekV4Graph &original,
        IKVCache &cache, const FrozenModelWeightSet &targetWeights,
        std::shared_ptr<const DeepSeekV4PreparedDrafter> sidecar,
        DSparkDraftHeadPolicy authoredDraft, std::shared_ptr<PhysicalMemoryAuthority> memory);
    ~DeepSeekV4DSparkCUDAGeneration();
    DeepSeekV4DSparkCUDAGeneration(const DeepSeekV4DSparkCUDAGeneration &) = delete;
    DeepSeekV4DSparkCUDAGeneration &operator=(const DeepSeekV4DSparkCUDAGeneration &) = delete;

    /**
     * @brief Build every declarative member graph before the serial workspace family is sealed.
     * @param stream Exact non-null original stream that every member records on.
     * @param enclose Adds the runner's boundaries around each target forward, such as acquiring and releasing the
     *        expert placement that its routed experts read. Empty when the target has no shared placement.
     * @details Builds the fixed draft, each exact target width, the accepted-bank
     * publisher and the accepted draft-context stage. Nothing is captured here,
     * so the original orchestrator can size the shared serial workspace from them.
     */
    void build(void *stream, const std::function<void(ComputeGraph &)> &enclose = {});
    /** @return Whether build() has declared the member graphs. */
    [[nodiscard]] bool built() const noexcept { return stream_ != nullptr; }
    /** @brief Declare actual existing graph consumers for the original serial workspace binding. */
    void appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family);
    /** @return Whether prepare() captured and instantiated the generation parent. */
    [[nodiscard]] bool captured() const noexcept { return greedy_ != nullptr; }
    /** @return Largest exact target width including its anchor; the serial family's compact row bound. */
    [[nodiscard]] int retainedRows() const noexcept { return width_; }
    /**
     * @brief Compose and capture the device-controlled generation parent on the original owners.
     * @param executor Original CUDA graph execution authority.
     * @param context Original exact CUDA execution context.
     * @param worker Original admitted CUDA worker owning the capture stream.
     * @param stream Exact non-null original capture stream, identical to build().
     * @param backend Original participant backend recording the greedy target suffix.
     * @param host Runner side of the target forwards; required for a tensor-parallel member, null for a whole target.
     */
    void prepare(DeviceGraphExecutor &executor, IDeviceContext &context, IWorkerGPUContext &worker, void *stream, IBackend &backend,
        ISpeculativeTargetHost *host = nullptr);
    /**
     * @brief Admit one explicit native request law after retirement and before starting its output.
     * @param worker Original worker, used only when this law has no retained parent yet.
     * @details The model forwards, draft and publishers are captured once. A new
     * compact law records its own decision suffixes and parent over those same
     * children, as the ordinary loop does for its sampler; it is retained until
     * another compact law replaces it.
     */
    void admit(DSparkCUDAGenerationRequest request, IWorkerGPUContext &worker);
    /** @return Whether this program still owns the admitted request law and stop view. */
    [[nodiscard]] bool hasAdmittedRequest() const noexcept { return active_.has_value(); }
    /** @brief Retire only the controller data; every admitted graph and physical root remains stable. */
    void reset() noexcept;

    /**
     * @brief Execute the positive caller budget; only joined state may advance the original frontier.
     * @param executor Original CUDA graph execution authority.
     * @param context Original exact CUDA execution context.
     * @param frontier Owning runner's only next uncommitted position, borrowed for this call.
     * @param budget Authored window vs hard limit, never inferred from its count.
     * @return Immutable retired response observation and actual native work.
     */
    [[nodiscard]] DSparkCUDAWindowResult decode(DeviceGraphExecutor &executor, IDeviceContext &context,
        std::int32_t &frontier, DecodeStepBudget budget);

private:
    /** @brief One sampling law's decision bodies, first condition and generation parent. */
    struct Program
    {
        DSparkCUDALaw law;
        std::vector<std::unique_ptr<IGPUGraphCapture>> bodies;
        std::unique_ptr<IGPUGraphCapture> first; ///< First condition over the ordinary prefill logits.
        std::unique_ptr<IGPUGraphCapture> parent; ///< Imports the bodies, so it is destroyed before them.
        /// Ticketed target only: the first proposal of a window, and per width the commit that also proposes the next
        /// transaction. The bodies then hold the decision of each width.
        std::unique_ptr<IGPUGraphCapture> propose;
        std::vector<std::unique_ptr<IGPUGraphCapture>> commits;
    };
    /** @brief Request-owned sampler law and typed depth cap, not a second live response ledger. */
    struct Active
    {
        int comparisons;
        std::uint64_t seed;
        std::span<const std::int32_t> stops;
        DSparkVerificationPrice price;
        const Program *program;
        bool started = false; ///< A window has launched; the device controller now owns the request.
    };
    /**
     * @brief Terminal observation of the device controller after the last retired window.
     * @details Read only at a window boundary; it never decides device state and
     * is used solely to authenticate the next resume and report retired work.
     */
    struct Observation
    {
        std::array<std::int32_t, sampling_math::kDeviceGenerationControlCount> control{};
        std::int32_t anchor = -1;
        std::vector<std::int32_t> response; ///< Response prefix copied from the device, never written back.
    };
    /** @brief Record one law over the retained children. */
    [[nodiscard]] std::unique_ptr<Program> record(const DSparkCUDALaw &law, IWorkerGPUContext &worker);
    /** @brief Publish the fresh request controller, selector words and first condition on the original stream. */
    void publishFreshWindow(int budget, DSparkBudgetBoundary boundary);
    /** @brief Rearm a paused request from its authenticated terminal observation. */
    void publishResumedWindow(int budget, DSparkBudgetBoundary boundary);
    /** @brief Run one window of a ticketed target: one device ticket and one serviced forward per transaction. */
    void runTicketedWindow(int transactions, int committedRows);
    /** @return The device words of the last proposal or commit. */
    [[nodiscard]] SpeculativeTicket observeTicket();
    /** @brief Copy the terminal controller and the new response interval after the parent retires. */
    void observeTerminal(int first);
    /** @return Current observation as a publication view (host words only). */
    [[nodiscard]] DSparkResponsePublication observedView() noexcept;
    /** @return True only from the cleared not-yet-started canonical request. */
    [[nodiscard]] bool fresh() const noexcept;

    BufferArena &arena_;
    const std::shared_ptr<const DeepSeekV4PreparedDrafter> sidecar_;
    const int contextLimit_, draftLimit_, blockRows_, width_;
    const DSparkVerificationDepthMode depth_;
    const DeviceId device_;
    std::shared_ptr<const DeepSeekV4VerifierWorkspace> verifier_;
    std::unique_ptr<DeepSeekV4Graph> verifierBuilder_; ///< Exact verifier sharing the original arena and weights.
    void *stream_ = nullptr;                           ///< Original stream bound by build().
    bool ticketed_ = false;                            ///< The target forwards are cut by a CPU expert service.
    ISpeculativeTargetHost *host_ = nullptr;           ///< Outlives the captured programs; null for a whole target.
    void *ticketEvent_ = nullptr;                      ///< Marks the end of each ticket copy.
    ComputeGraph draft_, banks_, draftCommit_;
    ComputeGraph prefillContext_; ///< Workspace declaration of the ordinary prefill's counted context stage.
    std::vector<ComputeGraph> targets_;                ///< Indexed by exact width minus one.
    /// Law-independent child definitions; each outlives every parent importing it.
    std::vector<std::unique_ptr<IGPUGraphCapture>> children_, forwards_;
    const IGPUGraphCapture *gateMember_ = nullptr, *draftMember_ = nullptr, *selectMember_ = nullptr;
    const IGPUGraphCapture *banksMember_ = nullptr, *commitMember_ = nullptr, *advanceMember_ = nullptr, *publishMember_ = nullptr;
    std::unique_ptr<Program> greedy_, other_; ///< Plain greedy, and the latest other law.
    IBackend *backend_ = nullptr;             ///< Original participant backend bound by prepare().
    // Stable device roots bound by prepare(); storage is owned by the original arena.
    std::int32_t *controlDevice_ = nullptr, *selectorDevice_ = nullptr, *anchorDevice_ = nullptr;
    std::int32_t *responseDevice_ = nullptr, *stopsDevice_ = nullptr;
    std::uint64_t *seedDevice_ = nullptr;
    DSparkPenaltyHistory history_{}; ///< Token history of the ordinary runner; every round advances it.
    int responseCapacity_ = 0, vocab_ = 0;
    // Admission staging; each copy is retired by the window-boundary stream join before reuse.
    std::array<std::int32_t, sampling_math::kDeviceGenerationControlCount> controlStaging_{};
    std::vector<std::int32_t> selectorStaging_;
    std::uint64_t seedStaging_ = 0;
    std::array<std::int32_t, sampling_math::kSpeculativeBatchMaxStopTokens> stopStaging_{};
    Observation observed_;
    const FrozenModelWeightSet *targetWeights_;
    DeepSeekV4Graph &graph_;
    IKVCache &cache_;
    std::optional<Active> active_;
};
} // namespace llaminar2::deepseek4

/**
 * @file DeepSeekV4DSparkCUDAGeneration.h
 * @brief Participant-local native CUDA DSpark generation using one device-controlled parent.
 *
 * The original runner owns that frontier and request lifetime. The exact retained
 * target, draft and accepted-state members share its serial workspace and do not
 * introduce another execution participant or response authority.
 */
#pragma once

#include "DeepSeekV4DSparkCUDAColdRequirements.h"
#include "DeepSeekV4DSparkCPUProposalGraph.h"
#include "execution/config/DecodeStepBudget.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "models/deepseek4/DeepSeekV4DSparkPreparedSidecar.h"

#include "kernels/common/SamplingMath.h"
#include "kernels/deepseek4/DeepSeekV4DSparkStatePublication.h"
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
struct DSparkCUDAGreedyRequest {};

/** @brief Explicit compact target law, independent of the authored compact draft law. */
struct DSparkCUDACompactRequest { int topK; float topP, temperature; };

/** @brief The immutable CUDA request law and explicit fixed retained comparison cap. */
struct DSparkCUDAGenerationRequest
{
    std::variant<DSparkCUDAGreedyRequest, DSparkCUDACompactRequest> sampling;
    int comparisons;
    std::uint64_t seed;
    std::span<const std::int32_t> stops; ///< Same borrowed immutable stop IDs as the owning request.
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
        std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> sidecar,
        DSparkDraftHeadPolicy authoredDraft, std::shared_ptr<PhysicalMemoryAuthority> memory);
    ~DeepSeekV4DSparkCUDAGeneration();
    DeepSeekV4DSparkCUDAGeneration(const DeepSeekV4DSparkCUDAGeneration &) = delete;
    DeepSeekV4DSparkCUDAGeneration &operator=(const DeepSeekV4DSparkCUDAGeneration &) = delete;

    /**
     * @brief Build every declarative member graph before the serial workspace family is sealed.
     * @param stream Exact non-null original stream that every member records on.
     * @details Builds the fixed draft, each exact target width, the accepted-bank
     * publisher and the accepted draft-context stage. Nothing is captured here,
     * so the original orchestrator can size the shared serial workspace from them.
     */
    void build(void *stream);
    /** @brief Declare actual existing graph consumers for the original serial workspace binding. */
    void appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family);
    /** @return Whether prepare() captured and instantiated the generation parent. */
    [[nodiscard]] bool captured() const noexcept { return parent_ != nullptr; }
    /** @return Largest exact target width including its anchor; the serial family's compact row bound. */
    [[nodiscard]] int retainedRows() const noexcept { return width_; }
    /**
     * @brief Compose and capture the device-controlled generation parent on the original owners.
     * @param executor Original CUDA graph execution authority.
     * @param context Original exact CUDA execution context.
     * @param worker Original admitted CUDA worker owning the capture stream.
     * @param stream Exact non-null original capture stream, identical to build().
     * @param backend Original participant backend recording the greedy target suffix.
     */
    void prepare(DeviceGraphExecutor &executor, IDeviceContext &context, IWorkerGPUContext &worker, void *stream, IBackend &backend);
    /** @brief Admit one explicit native request law after retirement and before starting its output. */
    void admit(DSparkCUDAGenerationRequest request);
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
    /** @brief Request-owned sampler law and typed depth cap, not a second live response ledger. */
    struct Active
    {
        int comparisons;
        std::span<const std::int32_t> stops;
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
    /** @brief Publish the fresh request controller, selector words and first condition on the original stream. */
    void publishFreshWindow(int budget, DSparkBudgetBoundary boundary);
    /** @brief Rearm a paused request from its authenticated terminal observation. */
    void publishResumedWindow(int budget, DSparkBudgetBoundary boundary);
    /** @brief Copy the terminal controller and the new response interval after the parent retires. */
    void observeTerminal(int first);
    /** @return Current observation as a publication view (host words only). */
    [[nodiscard]] DSparkResponsePublication observedView() noexcept;
    /** @return True only from the cleared not-yet-started canonical request. */
    [[nodiscard]] bool fresh() const noexcept;

    BufferArena &arena_;
    const std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> sidecar_;
    const int contextLimit_, draftLimit_, blockRows_, width_, targetSupport_;
    const DeviceId device_;
    std::shared_ptr<const DeepSeekV4VerifierWorkspace> verifier_;
    std::unique_ptr<DeepSeekV4Graph> verifierBuilder_; ///< Exact verifier sharing the original arena and weights.
    void *stream_ = nullptr;                           ///< Original stream bound by build().
    ComputeGraph draft_, banks_, draftCommit_;
    ComputeGraph prefillContext_; ///< Workspace declaration of the ordinary prefill's counted context stage.
    std::vector<ComputeGraph> targets_;                ///< Indexed by exact width minus one.
    /// Every retained child definition; each must outlive the parent importing it.
    std::vector<std::unique_ptr<IGPUGraphCapture>> children_;
    std::unique_ptr<IGPUGraphCapture> parent_;
    std::unique_ptr<IGPUGraphCapture> first_; ///< Executable greedy first condition over ordinary prefill logits.
    IBackend *backend_ = nullptr;             ///< Original participant backend bound by prepare().
    // Stable device roots bound by prepare(); storage is owned by the original arena.
    std::int32_t *controlDevice_ = nullptr, *selectorDevice_ = nullptr, *anchorDevice_ = nullptr;
    std::int32_t *responseDevice_ = nullptr, *stopsDevice_ = nullptr;
    int responseCapacity_ = 0, vocab_ = 0;
    // Admission staging; each copy is retired by the window-boundary stream join before reuse.
    std::array<std::int32_t, sampling_math::kDeviceGenerationControlCount> controlStaging_{};
    std::vector<std::int32_t> selectorStaging_;
    std::array<std::int32_t, sampling_math::kSpeculativeBatchMaxStopTokens> stopStaging_{};
    Observation observed_;
    const FrozenModelWeightSet *targetWeights_;
    DeepSeekV4Graph &graph_;
    IKVCache &cache_;
    std::optional<Active> active_;
};
} // namespace llaminar2::deepseek4

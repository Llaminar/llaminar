/**
 * @file CUDAServingWindowDevice.h
 * @brief The device memory and the captured window of a serving session on one CUDA GPU.
 *
 * Construction allocates everything and captures one graph: open, a loop of { next, one of the bodies with its
 * sampler, after }, close. A window is one launch of that graph. Nothing is allocated, captured or waited for while it
 * runs. The host uploads its orders before the launch and reads one report after it.
 *
 * A card can also be one of a group that computes each body together. Then its window compares what it does with the
 * others in every turn, and CUDAServingWindowGroup drives the parts of run() on all cards.
 *
 * With experts on CPUs (GPUServingGeometry::cpu_experts) no loop on the device can contain the bodies. Then every part is a graph
 * of its own: the device still plans, samples and commits, but the host reads the plan of a turn and launches its body.
 */
#pragma once

#include "backends/DeviceId.h"
#include "collective/PeerPushReduction.h"
#include "execution/serving/GPUServingCodecTables.h"
#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/GPUServingSession.h"
#include "execution/serving/ServingBodySource.h"
#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/common/ServingCostCalibration.h"
#include "kernels/common/ServingGroupRules.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
class GPUServingSeatStates;
class IGPUGraphCapture;
class IRetainedGraphStorageBoundary;
class IWorkerGPUContext;
class PhysicalMemoryAuthority;

/** @brief Optional retained-storage boundary (e.g. Qwen4Exp off-GPU n-gram service) bound to a serving window. */
struct ServingStorageBoundary
{
    std::shared_ptr<IRetainedGraphStorageBoundary> boundary; ///< Armed before window launch; closed in terminal fragment; awaited in finish().
    std::int32_t *healthy = nullptr;                         ///< Device healthy flag (reset to 1 on openWindow; 0 aborts window).
    std::int32_t *error = nullptr;                           ///< Device error code (reset to 0 on openWindow).
};

/** @brief What the report of a card in a group says besides the result. */
struct ServingGroupReport
{
    serving_group::Stop stop = serving_group::Stop::None;
    std::uint32_t failed = 0;       ///< serving_group::Failure bits.
    std::uint64_t fingerprint = 0;  ///< Of seats, tokens, pages and prefix index.
};

/** @brief What the device has planned for one turn: the first words of serving_step::Window. */
struct ServingTurn
{
    std::int32_t healthy = 0, complete = 0;
    std::uint32_t body = 0, steps_left = 0, in_step = 0, decoding = 0, turn = 0, passed = 0, drafting = 0, following = 0;
    std::uint32_t requests = 0, width = 0;
    bool operator==(const ServingTurn &) const = default;
    /** @return Whether a body follows; otherwise the window is to be closed. */
    [[nodiscard]] bool runs() const { return healthy && !complete; }
};

class CUDAServingWindowDevice final : public IServingWindowDevice
{
public:
    /**
     * @brief Allocate, then capture every body. Runs on the worker of the device.
     * @param codec What anchored KV codecs need from the model.
     * @param source Outlives the window. @param recurrent State of the seats besides their pages, or null; outlives the window.
     * @param exchange Between the cards of a group, if GPUServingGeometry::cards is more than one; its storage outlives the window.
     * @param storage Optional retained-storage boundary (off-GPU n-gram table) and device health/error slots.
     * @throws std::exception with the reason if the session cannot be built.
     */
    CUDAServingWindowDevice(GPUServingGeometry geometry, IWorkerGPUContext &context, std::shared_ptr<PhysicalMemoryAuthority> authority,
                            const GPUServingCodecParameters &codec, IServingBodySource &source, GPUServingSeatStates *recurrent,
                            const PeerPushBinding &exchange = {}, ServingStorageBoundary storage = {});
    ~CUDAServingWindowDevice() override;

    int seats() const override;
    int context() const override;
    std::uint64_t arithmeticIdentity() const override;
    bool reusesPrefixes() const override;
    int pageTokens() const override;
    int mostDrafts() const override;
    std::string refuses(const ServingBatchRequest &request) const override;
    bool usesPromptRows(const ServingBatchRequest &request) const override;
    bool prepareSeat(int seat, const ServingBatchRequest &request, std::span<const std::int32_t> depth, std::string &error) override;
    bool writeTokens(int seat, std::uint32_t first, std::span<const std::int32_t> tokens, std::string &error) override;
    ServingPageBuffer &staging() override;
    bool stage(std::uint32_t rows, bool image, bool logits, std::string &error) override;
    const ServingPageBuffer *collect(int seat, std::uint32_t first_page, std::uint32_t rows, ServingStateSource state, bool logits, std::string &error) override;
    bool run(std::span<const serving_step::Command> commands, std::uint32_t steps, ServingWindowResult &result, std::string &error) override;

    /** @name The parts of run(), for a group: what can fail on one card alone comes before any card is launched. */
    ///@{
    bool begin(std::span<const serving_step::Command> commands, std::uint32_t steps, std::string &error);
    bool launch(std::string &error);
    /** @return Whether the launched window has ended, also if the device failed. Never waits. */
    bool ended();
    /** @brief Wait for the window and read its report. @param group What a card of a group reports besides, also if the window failed. */
    bool finish(ServingWindowResult &result, std::string &error, ServingGroupReport *group = nullptr);
    ///@}

    /**
     * @name The turns of a window with CPU experts. launch() opens it and plans the first turn.
     * Call each of these only after ended(), on all cards of the group.
     */
    ///@{
    /** @return The turn that the device has planned. */
    ServingTurn planned() const;
    /** @return Whether the body of @p turn needs the host; copying rows of a lower tier does not. */
    bool needsHost(const ServingTurn &turn) const;
    /** @return Rows of a decode step, or zero for a piece of a prompt. @p turn must need the host. */
    std::uint32_t decodeRows(const ServingTurn &turn) const;
    /** @brief Run the body of @p turn, take its tokens and plan the next turn. Returns when the host has served the body. */
    bool runTurn(const ServingTurn &turn, std::string &error);
    /** @brief Close the window behind the last turn; finish() reads its report. */
    bool close(std::string &error);
    ///@}

    /** @name Startup runtime cost-curve calibration helpers (do not record serving PerfStats). */
    ///@{
    bool launchCalibration(std::string &error);
    bool finishCalibration(double &elapsed_us, std::string &error, ServingGroupReport *group = nullptr);
    bool runCalibrationWindow(std::span<const serving_step::Command> commands, std::uint32_t steps, double &elapsed_us, std::string &error);
    void setStepCostLedger(const serving_cost::StepCostLedger &ledger);
    void resetAfterCalibration();
    serving_cost::StepCostLedger calibrateStepCostLedger();
    ///@}

    /** @return Kernels of the captured window as the limit counts them: with its largest body. */
    std::size_t kernels() const;
    /** @return Free GPU memory that the driver lost while all bodies were captured and the window was built. */
    std::size_t graphBytes() const;
    /** @return Frames that no request holds, read after the last window. For tests and statistics. */
    std::uint32_t freeFrames() const;
    const GPUServingGeometry &geometry() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace llaminar2

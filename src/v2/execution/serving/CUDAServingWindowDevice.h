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

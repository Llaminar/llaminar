/**
 * @file CUDAServingWindowGroup.h
 * @brief The windows of several CUDA cards that compute each body together, as one device of a serving session.
 *
 * Every card has its own seats, pages and captured window. They get the same commands and prove in every turn that they do
 * the same, see ServingGroupRules.h. The host gives a result to the session only if the reports of all cards are equal.
 *
 * A window that fails on any card ends the session: its pages can no longer be trusted. If the cards may wait for each
 * other, the host ends their exchange first, and that cannot be taken back.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "execution/serving/CUDAServingWindowDevice.h"

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
class CUDAServingWindowGroup final : public IServingWindowDevice
{
public:
    /** @brief What one card brings. Everything it refers to outlives the group. */
    struct Card
    {
        IWorkerGPUContext *context = nullptr;
        std::shared_ptr<PhysicalMemoryAuthority> authority;
        IServingBodySource *source = nullptr;             ///< Its part of the model.
        GPUServingSeatStates *recurrent = nullptr;
        PeerPushBinding exchange{};
    };
    /** @brief How the host ends a wait of the cards for each other. */
    struct Limits
    {
        std::function<bool()> abort;                      ///< Set the abort word of the exchange on every card.
        std::function<bool(std::string &error)> poll;     ///< Optional host-side work (e.g. hosted expert tickets) interleaved while waiting for cards; return false to abort the window (ignored during abort teardown so in-flight tickets can drain).
        std::chrono::milliseconds window{60000};          ///< Longer than any legal window.
        std::chrono::milliseconds after_abort{10000};     ///< Until all cards have ended then.
    };
    /**
     * @brief Build and capture the windows of all cards at the same time, because their bodies can hold exchanges.
     * @param geometry Of each card; GPUServingGeometry::cards is their number.
     * @throws std::exception with the reason if any card cannot be built.
     */
    CUDAServingWindowGroup(const GPUServingGeometry &geometry, std::vector<Card> cards, const GPUServingCodecParameters &codec, Limits limits);
    ~CUDAServingWindowGroup() override;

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
    /** @return Pages that hold the frames of all cards one after another; the image holds their states in the same order. */
    ServingPageBuffer &staging() override;
    bool stage(std::uint32_t rows, bool image, bool logits, std::string &error) override;
    const ServingPageBuffer *collect(int seat, std::uint32_t first_page, std::uint32_t rows, ServingStateSource state, bool logits, std::string &error) override;
    bool run(std::span<const serving_step::Command> commands, std::uint32_t steps, ServingWindowResult &result, std::string &error) override;

    /** @return The window of one card. For tests and statistics; use it on the worker of that card. */
    CUDAServingWindowDevice &card(std::size_t i) const;

    /** @name Startup runtime cost-curve calibration across all cards in lockstep. */
    ///@{
    bool runCalibrationWindow(std::span<const serving_step::Command> commands, std::uint32_t steps, double &elapsed_us, std::string &error);
    void setStepCostLedger(const serving_cost::StepCostLedger &ledger);
    void resetAfterCalibration();
    serving_cost::StepCostLedger calibrateStepCostLedger();
    ///@}

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace llaminar2

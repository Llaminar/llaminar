/**
 * @file GPUServingSession.h
 * @brief Serving session of a runner whose requests live in seats on one GPU.
 *
 * The device plans, computes, samples and commits on its own for a window of steps. Between two windows the host
 * only says what it wants (admit, permit, force, cancel, release) and reads what the window produced. It keeps no copy of
 * pages, positions or sampling state: the seats of the last result are all it knows about a running request.
 */
#pragma once

#include "execution/serving/IServingSession.h"
#include "kernels/common/ServingStepRules.h"

#include <chrono>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
/** @brief What the device reports after a window. */
struct ServingWindowResult
{
    std::vector<serving_step::Seat> seats;           ///< Every seat after the window.
    std::vector<std::vector<std::int32_t>> outputs;  ///< Of each seat, the outputs that this window added.
    std::vector<std::vector<float>> logits;          ///< Of each seat, those behind its outputs one after another; empty unless recorded.
    std::uint32_t late = 0;                          ///< Commands that no longer fitted their seat.
};

/** @brief The captured window of one GPU as the session drives it. All calls come from the worker of the device. */
class IServingWindowDevice
{
public:
    virtual ~IServingWindowDevice() = default;
    virtual int seats() const = 0;
    virtual int context() const = 0;
    /** @return Whether a prompt can start with pages of earlier ones, and the tokens of a page. */
    virtual bool reusesPrefixes() const = 0;
    virtual int pageTokens() const = 0;
    /** @return Why this server cannot run the request, or empty. Asked before the request is accepted. */
    virtual std::string refuses(const ServingBatchRequest &request) const = 0;
    /** @brief Put prompt, sampling settings and empty states into a seat, ordered before the next window. */
    virtual bool prepareSeat(int seat, const ServingBatchRequest &request, std::string &error) = 0;
    /** @brief Write outputs that the client chose into the token list of a seat, from position @p first on. */
    virtual bool writeTokens(int seat, std::uint32_t first, std::span<const std::int32_t> tokens, std::string &error) = 0;
    /** @brief Apply @p commands in order, run up to @p steps steps and read the result. @return False if the device failed. */
    virtual bool run(std::span<const serving_step::Command> commands, std::uint32_t steps, ServingWindowResult &result, std::string &error) = 0;
};

class GPUServingSession final : public IServingSession
{
public:
    /**
     * @param device Owns the seats; outlives the session.
     * @param queue_capacity Requests that may wait besides those in seats.
     * @param window_steps Steps of a window. New requests and cancellations wait for its end.
     */
    GPUServingSession(IServingWindowDevice &device, int queue_capacity, std::uint32_t window_steps);

    ServingSubmissionOutcome submit(ServingBatchRequest request, std::string &error) override;
    void cancel(std::uint64_t id) override;
    void grant(std::uint64_t id, int tokens) override;
    void force(std::uint64_t id, int32_t token) override;
    std::vector<ServingBatchEvent> step() override;
    bool idle() const override { return requests_.empty(); }
    bool hasRunnableWork() const override;
    ServingBatchOccupancy occupancy() const override;
    const std::string &failure() const override { return failure_; }
    void end() override;
    /** @brief Traces record forwards of a host executor, which this session has none of. */
    void setTraceRecorder(std::shared_ptr<IServingTraceRecorder>) override {}

private:
    /** @brief A request that waits or runs. */
    struct Request
    {
        ServingBatchRequest request;
        std::uint64_t incarnation = 0;       ///< Its identity on the device; an id may come back after the request has ended.
        std::uint32_t granted = 0;           ///< Outputs allowed since the last window.
        std::deque<std::int32_t> forced;     ///< Outputs chosen by the client that are not in the token list yet.
        int seat = -1;
        bool cancelled = false;
        serving_step::Seat known{};          ///< Its seat after the last window.
        std::optional<std::chrono::steady_clock::time_point> started_at, prompt_ready_at;
    };
    Request *find(std::uint64_t id);
    ServingBatchEvent eventOf(const Request &request) const;
    bool mayProgress(const Request &request) const;
    /** @brief Give free seats to waiting requests in their order. */
    void admit(std::vector<ServingBatchEvent> &events);
    /** @brief Collect what changed since the last window. */
    void command(Request &request);
    void fail(std::string why, std::vector<ServingBatchEvent> &events);

    IServingWindowDevice &device_;
    const std::size_t queue_capacity_;
    const std::uint32_t window_steps_;
    std::deque<Request> requests_;                ///< In arrival order; those in seats and those that wait.
    std::vector<bool> taken_;                     ///< Seats with a request.
    std::vector<serving_step::Command> commands_; ///< For the next window, in order.
    std::uint64_t last_incarnation_ = 0;
    std::uint32_t last_order_ = 0;
    std::string failure_;
};
} // namespace llaminar2

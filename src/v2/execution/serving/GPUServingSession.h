/**
 * @file GPUServingSession.h
 * @brief Serving session of a runner whose requests live in seats on one GPU.
 *
 * The device plans, computes, samples and commits on its own for a window of steps. Between two windows the host
 * only says what it wants (admit, permit, force, cancel, release) and reads what the window produced. It keeps no copy of
 * pages, positions or sampling state: the seats of the last result are all it knows about a running request.
 */
#pragma once

#include "execution/config/RuntimeConfig.h"
#include "execution/serving/IServingHostSteps.h"
#include "execution/serving/IServingLowerTier.h"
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

/**
 * @brief Host memory in which pages of the device wait for one direction of a copy.
 *
 * A page has the bytes of a frame, and its sections lie as in GPUServingPages. The memory belongs to the device; its
 * content is valid between two calls that use it.
 */
struct ServingPageBuffer
{
    std::span<std::uint8_t> pages;   ///< Empty without a lower tier.
    std::size_t page_bytes = 0;
    std::span<std::uint8_t> image;   ///< Recurrent state of one request; empty for a model without it.
    std::span<float> logits;         ///< Behind the last token of a prompt.
    std::uint32_t image_tokens = 0;  ///< Collected: the tokens behind which the state is, or zero for none.
    [[nodiscard]] std::size_t capacity() const { return page_bytes ? pages.size() / page_bytes : 0; }
    [[nodiscard]] std::span<std::uint8_t> page(std::size_t i) const { return pages.subspan(i * page_bytes, page_bytes); }
};
/** @brief Which recurrent state to collect: none, that of the seat now, or the one saved behind the last full page of the prompt. */
enum class ServingStateSource { None, Seat, Checkpoint };

/** @brief The captured window of one GPU as the session drives it. All calls come from the worker of the device. */
class IServingWindowDevice
{
public:
    virtual ~IServingWindowDevice() = default;
    virtual int seats() const = 0;
    virtual int context() const = 0;
    /** @return What the bytes of a page depend on besides the program: backend, architecture and the way prompts are cut. */
    virtual std::uint64_t arithmeticIdentity() const = 0;
    /** @return Whether a prompt can start with pages of earlier ones, and the tokens of a page. */
    virtual bool reusesPrefixes() const = 0;
    virtual int pageTokens() const = 0;
    /** @return Drafts of a request in one step at most; zero for a model without a predictor. */
    virtual int mostDrafts() const { return 0; }
    /** @return Why this server cannot run the request, or empty. Asked before the request is accepted. */
    virtual std::string refuses(const ServingBatchRequest &request) const = 0;
    /** @return Whether the prompt needs the image rows of the device, or needs them empty. There is one set, so one such prompt is computed at a time. */
    virtual bool usesPromptRows(const ServingBatchRequest &request) const { (void)request; return false; }
    /**
     * @brief Put prompt, sampling settings and empty states into a seat, ordered before the next window.
     * @param depth The depth policy of the request, a row of the generation controller; empty without a predictor.
     */
    virtual bool prepareSeat(int seat, const ServingBatchRequest &request, std::span<const std::int32_t> depth, std::string &error) = 0;
    /** @brief Write outputs that the client chose into the token list of a seat, from position @p first on. */
    virtual bool writeTokens(int seat, std::uint32_t first, std::span<const std::int32_t> tokens, std::string &error) = 0;
    /** @return Where pages for the device are put before stage(). */
    virtual ServingPageBuffer &staging() = 0;
    /** @brief Give the first @p rows rows of staging() to the device, ordered before the next window; a Stage command names their request. */
    virtual bool stage(std::uint32_t rows, bool image, bool logits, std::string &error) = 0;
    /**
     * @brief Copy rows of a request to the host, from the start of a page on, and wait for them.
     * @param logits Also those behind its prompt.
     * @return Their place, valid until the next call, or null if the device failed.
     */
    virtual const ServingPageBuffer *collect(int seat, std::uint32_t first_page, std::uint32_t rows, ServingStateSource state, bool logits, std::string &error) = 0;
    /** @brief Apply @p commands in order, run up to @p steps steps and read the result. @return False if the device failed. */
    virtual bool run(std::span<const serving_step::Command> commands, std::uint32_t steps, ServingWindowResult &result, std::string &error) = 0;
    /**
     * @brief Name the other ranks that take part in the bodies of this window; null takes them away again.
     * @return False if its bodies need no host. Then @p steps is not kept. Otherwise run() fails without one.
     */
    virtual bool bindHostSteps(IServingHostSteps *steps) { (void)steps; return false; }
    /** @brief Until now the session had nothing to run. Called before the next run(). */
    virtual void resumeAfterIdle() {}
};

class GPUServingSession final : public IServingSession
{
public:
    /**
     * @param device Owns the seats; outlives the session.
     * @param queue_capacity Requests that may wait besides those in seats.
     * @param window_steps Steps of a window. New requests and cancellations wait for its end.
     * @param tier RAM and disk below the device, or null; outlives the session.
     * @param mtp How requests choose their drafts. While it is off, a device with a predictor drafts as many as it can.
     */
    GPUServingSession(IServingWindowDevice &device, int queue_capacity, std::uint32_t window_steps, IServingLowerTier *tier = nullptr,
        const MTPRuntimeConfig &mtp = {});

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
        bool opening = false;                ///< Its seat is taken, but it still waits for the lower tier.
        IServingLowerTier::Found found;      ///< What it can start with from there.
        std::uint32_t copied = 0;            ///< Rows of its prompt that are in its slot of the lower tier.
        bool whole = false;                  ///< Its whole prompt came from there.
        bool settles_now = false;            ///< That happened since the last window: what is granted can go to the device now.
        bool settled = false;                ///< Its prompt is complete on the device and in the tier.
        serving_step::Seat known{};          ///< Its seat after the last window.
        std::optional<std::chrono::steady_clock::time_point> started_at, prompt_ready_at;
    };
    Request *find(std::uint64_t id);
    ServingBatchEvent eventOf(const Request &request) const;
    bool mayProgress(const Request &request) const;
    /** @brief Give free seats to waiting requests in their order. */
    void admit(std::vector<ServingBatchEvent> &events);
    /** @brief Put a request whose slot is open into its seat. @return False if the device cannot take it. */
    bool enter(Request &request, std::string &error);
    /** @return Whether the slot is open; otherwise the request waits, or it ends with an event. */
    bool open(Request &request, IServingLowerTier::Opening state, std::string &error);
    /** @brief Copy down what suspended requests give up, and finished prompts; stage rows for the oldest request that asks. */
    void exchange();
    /** @brief Copy the rows of a request that its slot lacks, up to @p end. */
    void copyDown(Request &request, std::uint32_t end);
    /** @brief Copy down a prompt that is complete, with its recurrent state and its logits. */
    void copyPrompt(Request &request);
    /** @brief Collect what changed since the last window. */
    void command(Request &request);
    void fail(std::string why, std::vector<ServingBatchEvent> &events);

    IServingWindowDevice &device_;
    IServingLowerTier *const tier_;
    const std::size_t queue_capacity_;
    const std::uint32_t window_steps_;
    /** Of requests without and with sampling, within what the device can draft. */
    sampling_math::DeviceGenerationPolicy greedy_depth_, sampled_depth_;
    std::deque<Request> requests_;                ///< In arrival order; those in seats and those that wait.
    std::vector<bool> taken_;                     ///< Seats with a request.
    std::vector<serving_step::Command> commands_; ///< For the next window, in order.
    std::uint64_t last_incarnation_ = 0;
    std::uint32_t last_order_ = 0;
    std::uint64_t suspensions_ = 0;
    bool idle_ = true;                            ///< Nothing could run at some point since the last window.
    bool releases_first_ = false;                 ///< The commands let a request produce its first output.
    double last_step_ms_ = 0.0;                   ///< Smoothed wall ms per executed step for streaming flush cadence.
    std::string failure_;
};
} // namespace llaminar2

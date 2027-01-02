/**
 * @file ServingBatchDriver.h
 * @brief Drives the runner-owned continuous-batching session for HTTP serving.
 *
 * The runner is the sole lifecycle authority; this driver is only its thread
 * and transport adapter. One thread exclusively owns the runner session:
 * it applies lane commands (submit/grant/force/cancel), runs shared execution
 * steps while any request can progress, and routes each request's committed
 * tokens to that request's mailbox. Each HTTP request runs its unchanged chat
 * handler on its own thread through a BatchedGenerationLane, which pulls
 * tokens with one-window grants so slow consumers never stall other requests.
 *
 * Exactly-once outcome: every mailbox handed out by submit() reaches exactly
 * one terminal state — admission failure, a runner finish event, or a driver
 * failure (shutdown, sealed session, exception) — so no lane can wait forever.
 */
#pragma once

#include "app/modes/RequestGenerationLane.h"
#include "app/modes/ServingResponseLeasePool.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "utils/Logger.h"
#include "utils/OpenMPUtils.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace llaminar2
{
    /** @brief Token stream of one request, filled by the driver thread. */
    struct ServingMailbox
    {
        std::mutex mutex;
        std::condition_variable cv;
        std::deque<int32_t> tokens;
        ServingFinishReason finish = ServingFinishReason::None;
        std::string error;
        std::optional<std::chrono::steady_clock::time_point> started_at, prompt_ready_at; ///< From the latest event.
        bool admitted = false;          ///< Submission resolved (accepted or failed).
        std::string admission_error;    ///< Non-empty when admission failed.
        int prompt_tokens = 0;          ///< From the latest event.
        int cached_prompt_tokens = 0;   ///< Prefix-cache restored prompt tokens.
        bool prefix_cache_enabled = false;
        int prefix_matched_blocks = 0;
        /// §8.3 pooled observations (pooled serving): the request was
        /// restored from the pooled store and the source tier it read.
        bool pooled_hit = false;
        bool recurrent_restored = false;
        std::string pooled_source_tier;
        std::optional<ServingMTPReport> mtp; ///< With the terminal event of a server that runs MTP.
        std::optional<RequestRuntimeSummary> runtime; ///< The runner's own report of a request that had it alone.
        /// Response lease whose execution claim ends at the terminal event.
        std::shared_ptr<ServingResponseLeasePool::Lease> lease;

        /**
         * @brief The request's row retired (terminal event): free its
         *        execution claim. Only the runner's terminal outcome releases
         *        it, so resident + queued never exceeds S + Q.
         */
        void releaseExecution() noexcept
        {
            if (const auto claimed = std::exchange(lease, nullptr))
                claimed->executionFinished();
        }

        /** @brief Resolve as failed unless already terminal; wakes the lane. */
        void fail(const std::string &reason)
        {
            std::lock_guard lock(mutex);
            releaseExecution();
            if (!admitted)
            {
                admitted = true;
                admission_error = reason;
            }
            if (finish == ServingFinishReason::None)
            {
                finish = ServingFinishReason::Error;
                error = reason;
            }
            cv.notify_all();
        }
    };

    /**
     * @brief Cancellation handle of one HTTP request.
     *
     * The transport owns it; the request's lane binds its serving id when it
     * submits. Cancelling before submission makes the lane refuse to submit;
     * cancelling after posts a runner cancellation immediately, whether the
     * request is queued, resident or blocked on its consumer.
     */
    class ServingRequestCancellation
    {
    public:
        void cancel()
        {
            std::function<void()> action;
            {
                std::lock_guard lock(mutex_);
                if (cancelled_)
                    return;
                cancelled_ = true;
                action = std::move(on_cancel_);
            }
            if (action)
                action();
        }

        /** @brief Bind the cancel action; false (unbound) when already cancelled. */
        bool bind(std::function<void()> on_cancel)
        {
            std::lock_guard lock(mutex_);
            if (cancelled_)
                return false;
            on_cancel_ = std::move(on_cancel);
            return true;
        }

        bool cancelled() const
        {
            std::lock_guard lock(mutex_);
            return cancelled_;
        }

        /**
         * @brief Transport liveness probe (true once the client is gone).
         *
         * Waiting lanes poll it, so a disconnect is noticed while the request
         * is queued or between tokens even when nothing is written.
         */
        void setConnectionProbe(std::function<bool()> connection_closed)
        {
            std::lock_guard lock(mutex_);
            connection_closed_ = std::move(connection_closed);
        }

        /** @brief Cancel when the probe reports a closed connection; true when cancelled. */
        bool pollConnection()
        {
            std::function<bool()> probe;
            {
                std::lock_guard lock(mutex_);
                if (cancelled_)
                    return true;
                probe = connection_closed_;
            }
            if (probe && probe())
            {
                cancel();
                return true;
            }
            return false;
        }

    private:
        mutable std::mutex mutex_;
        bool cancelled_ = false;
        std::function<void()> on_cancel_;
        std::function<bool()> connection_closed_;
    };

    class ServingBatchDriver
    {
    public:
        /**
         * @param runner Initialized runner; owned exclusively by the driver
         *        thread while the driver lives.
         * @param capacity Resident request slots of the session.
         * @param context_tokens Admitted context; bounds each request's output.
         */
        ServingBatchDriver(IOrchestrationRunner &runner, int capacity, int context_tokens,
                           std::shared_ptr<PhysicalMemorySuballocationLease> decision_storage = nullptr)
            : runner_(runner), capacity_(capacity), context_tokens_(context_tokens),
              decision_storage_(std::move(decision_storage))
        {
        }

        ~ServingBatchDriver() { stop(); }

        ServingBatchDriver(const ServingBatchDriver &) = delete;
        ServingBatchDriver &operator=(const ServingBatchDriver &) = delete;

        /** @brief Open the session on the driver thread; false with @p error. */
        bool start(std::string &error)
        {
            std::promise<std::string> opened;
            auto result = opened.get_future();
            thread_ = std::thread([this, &opened, team = llaminar::v2::OpenMPTeamSettings()] {
                team.adopt(); // The runner has sized its workspaces for the team of the starting thread.
                std::string refusal;
                try
                {
                    // An empty command makes the loop look again for runnable work.
                    if (!runner_.beginServingBatch(capacity_, decision_storage_, [this] { (void)post([] {}); }))
                        refusal = runner_.lastError().empty() ? "serving batch rejected" : runner_.lastError();
                    first_token_alone_ = refusal.empty() && runner_.servesFirstTokenAlone();
                }
                catch (const std::exception &failure)
                {
                    refusal = std::string("serving batch rejected: ") + failure.what();
                }
                opened.set_value(refusal);
                if (!refusal.empty()) return;
                loop();
                runner_.endServingBatch();
            });
            error = result.get();
            if (!error.empty())
            {
                thread_.join();
                std::lock_guard lock(mutex_);
                closed_ = true;
                close_reason_ = "serving session failed to open: " + error;
                return false;
            }
            return true;
        }

        /**
         * @brief Close the session: join the driver thread, then fail every
         *        unresolved mailbox. Idempotent; later commands fail at once.
         */
        void stop()
        {
            {
                std::lock_guard lock(mutex_);
                closed_ = true;
                if (close_reason_.empty())
                    close_reason_ = "server shutting down";
            }
            cv_.notify_all();
            if (thread_.joinable())
                thread_.join();
            failAll(closeReason());
        }

        /** @brief Lane factory for the chat handler (binds the calling thread's cancellation). */
        std::unique_ptr<IRequestGenerationLane> makeLane();

        /**
         * @brief Binds a request's cancellation to lanes created on this thread.
         *
         * The HTTP producer thread installs its request's handle while running
         * the handler, so makeLane() needs no extra handler plumbing.
         */
        /** @brief Transport-owned handles of the request running on this thread. */
        struct RequestContext
        {
            std::shared_ptr<ServingRequestCancellation> cancellation;
            /// Response lease whose execution claim ends when the row finishes.
            std::shared_ptr<ServingResponseLeasePool::Lease> lease;
        };

        class RequestScope
        {
        public:
            explicit RequestScope(std::shared_ptr<ServingRequestCancellation> cancellation,
                                  std::shared_ptr<ServingResponseLeasePool::Lease> lease = {})
                : previous_(current())
            {
                current() = RequestContext{std::move(cancellation), std::move(lease)};
            }
            ~RequestScope() { current() = std::move(previous_); }
            RequestScope(const RequestScope &) = delete;
            RequestScope &operator=(const RequestScope &) = delete;

            static RequestContext &current()
            {
                thread_local RequestContext context;
                return context;
            }

        private:
            RequestContext previous_;
        };

        // ----- Lane commands (any thread) -----

        /** @brief Submit; the returned mailbox always reaches a terminal state. */
        std::shared_ptr<ServingMailbox> submit(ServingBatchRequest request,
                                               std::shared_ptr<ServingResponseLeasePool::Lease> lease = {})
        {
            auto mailbox = std::make_shared<ServingMailbox>();
            mailbox->lease = std::move(lease);
            const std::uint64_t id = request.id;
            const bool posted = post([this, mailbox, id, request = std::move(request)]() mutable {
                // The mailbox stays in unadmitted_ until it is resolved, so a
                // throwing submission is still failed by seal()/stop().
                const bool ok = runner_.submitServingRequest(std::move(request));
                if (ok)
                {
                    mailboxes_[id] = mailbox;
                    std::lock_guard lock(mailbox->mutex);
                    mailbox->admitted = true;
                    mailbox->cv.notify_all();
                }
                else
                {
                    mailbox->fail(runner_.lastError().empty() ? "serving submission rejected"
                                                              : runner_.lastError());
                }
                std::lock_guard lock(mutex_);
                unadmitted_.erase(id);
            }, [&] { unadmitted_[id] = mailbox; });
            if (!posted)
                mailbox->fail(closeReason());
            return mailbox;
        }

        void grant(std::uint64_t id, int tokens)
        {
            (void)post([this, id, tokens] { runner_.grantServingTokens(id, tokens); });
        }

        void force(std::uint64_t id, int32_t token)
        {
            (void)post([this, id, token] { runner_.forceServingToken(id, token); });
        }

        void cancel(std::uint64_t id)
        {
            // Transport teardown can arrive after the final event. Only
            // the driver thread knows whether the runner still owns a row.
            (void)post([this, id] {
                if (mailboxes_.contains(id))
                    runner_.cancelServingRequest(id);
            });
        }

        std::uint64_t nextRequestId() { return next_id_.fetch_add(1) + 1; }

        /**
         * @brief Run @p access on the driver thread (the runner's owner) and wait.
         *
         * For reads/maintenance of mutable runner state from handler threads.
         * An exception from @p access is rethrown to the caller without
         * sealing the session.
         * @throws std::runtime_error when the driver is closed.
         */
        void call(const std::function<void(IOrchestrationRunner &)> &access)
        {
            auto promise = std::make_shared<std::promise<void>>();
            auto result = promise->get_future();
            // The command must own the only reference: when stop() or seal()
            // drops it before it runs, the future resolves as a broken promise.
            if (!post([this, &access, done = std::move(promise)] {
                    try
                    {
                        access(runner_);
                        done->set_value();
                    }
                    catch (...)
                    {
                        done->set_exception(std::current_exception());
                    }
                }))
                throw std::runtime_error("serving session closed: " + closeReason());
            try
            {
                result.get();
            }
            catch (const std::future_error &)
            {
                throw std::runtime_error("serving session closed: " + closeReason());
            }
        }

        /** @brief Occupancy published by the driver thread after its last step. */
        ServingBatchOccupancy occupancy() const
        {
            return {resident_.load(), queued_.load(), suspended_.load(), suspensions_.load()};
        }

        int capacity() const { return capacity_; }

        /** @brief See IOrchestrationRunner::servesFirstTokenAlone(); fixed when the session opens. */
        bool servesFirstTokenAlone() const { return first_token_alone_; }

        /** @brief Why serving failed (sealed); empty while healthy or after an orderly stop. */
        std::string failure() const
        {
            std::lock_guard lock(mutex_);
            return failure_;
        }

        /** @brief True once stopped or sealed by a failure. */
        bool closed() const
        {
            std::lock_guard lock(mutex_);
            return closed_;
        }

    private:
        /**
         * @brief Queue a command; false when the driver is closed.
         * @param while_locked Runs under the queue lock on success, so
         *        bookkeeping is atomic with acceptance.
         */
        bool post(std::function<void()> command, const std::function<void()> &while_locked = {})
        {
            {
                std::lock_guard lock(mutex_);
                if (closed_)
                    return false;
                commands_.push_back(std::move(command));
                if (while_locked)
                    while_locked();
            }
            cv_.notify_all();
            return true;
        }

        std::string closeReason() const
        {
            std::lock_guard lock(mutex_);
            return close_reason_;
        }

        /** @brief Seal after a failure: nothing more is accepted or stepped. */
        void seal(const std::string &reason)
        {
            {
                std::lock_guard lock(mutex_);
                if (!closed_)
                {
                    close_reason_ = reason;
                    failure_ = reason;
                }
                closed_ = true;
            }
            LOG_ERROR("[ServingBatchDriver] session sealed: " << reason);
            failAll(reason);
        }

        /** @brief Fail every unresolved mailbox (driver thread joined or sealing on it). */
        void failAll(const std::string &reason)
        {
            std::map<std::uint64_t, std::shared_ptr<ServingMailbox>> pending;
            {
                std::lock_guard lock(mutex_);
                pending.swap(unadmitted_);
                commands_.clear();
            }
            for (auto &[id, mailbox] : pending)
                mailbox->fail(reason);
            for (auto &[id, mailbox] : mailboxes_)
                mailbox->fail(reason);
            mailboxes_.clear();
        }

        /** @brief Driver thread: apply commands, step while anything can progress. */
        void loop()
        {
            for (;;)
            {
                std::deque<std::function<void()>> commands;
                {
                    std::unique_lock lock(mutex_);
                    cv_.wait(lock, [&] { return closed_ || !commands_.empty() || runnable_; });
                    if (closed_)
                        return;
                    commands.swap(commands_);
                }
                try
                {
                    for (auto &command : commands)
                        command();
                    if (runner_.servingBatchHasRunnableWork())
                    {
                        for (const auto &event : runner_.stepServingBatch())
                            dispatch(event);
                    }
                    // A sealed runner session (failed shared forward) is
                    // fatal for serving: close the driver too, so new
                    // requests and /health report the failure.
                    if (const auto failure = runner_.servingBatchFailure(); !failure.empty())
                    {
                        seal("serving session failed: " + failure);
                        return;
                    }
                    runnable_ = runner_.servingBatchHasRunnableWork();
                    const auto occupancy = runner_.servingBatchOccupancy();
                    resident_.store(occupancy.resident);
                    queued_.store(occupancy.queued);
                    suspended_.store(occupancy.suspended);
                    suspensions_.store(occupancy.suspensions);
                    if (!runnable_ && occupancy.resident == 0 &&
                        occupancy.queued == 0 && occupancy.suspended == 0)
                    {
                        (void)runner_.maybeExportRoutingPriorOnIdle();
                    }
                }
                catch (const std::exception &error)
                {
                    seal(std::string("serving step failed: ") + error.what());
                    return;
                }
                catch (...)
                {
                    seal("serving step failed with an unknown exception");
                    return;
                }
            }
        }

        void dispatch(const ServingBatchEvent &event)
        {
            auto it = mailboxes_.find(event.id);
            if (it == mailboxes_.end())
                return;
            std::shared_ptr<ServingMailbox> mailbox = it->second;
            if (event.finished())
                mailboxes_.erase(it);
            std::lock_guard lock(mailbox->mutex);
            mailbox->started_at = event.started_at;
            mailbox->prompt_ready_at = event.prompt_ready_at;
            mailbox->tokens.insert(mailbox->tokens.end(), event.tokens.begin(), event.tokens.end());
            mailbox->prompt_tokens = event.prompt_tokens;
            mailbox->cached_prompt_tokens = event.cached_prompt_tokens;
            mailbox->prefix_cache_enabled = event.prefix_cache_enabled;
            mailbox->prefix_matched_blocks = event.prefix_matched_blocks;
            mailbox->pooled_hit = event.pooled_hit;
            mailbox->recurrent_restored = event.recurrent_restored;
            mailbox->pooled_source_tier = event.pooled_source_tier;
            if (event.mtp) mailbox->mtp = event.mtp;
            if (event.runtime) mailbox->runtime = event.runtime;
            if (event.finished() && mailbox->finish == ServingFinishReason::None)
            {
                mailbox->finish = event.finish;
                mailbox->error = event.error;
                mailbox->releaseExecution();
            }
            mailbox->cv.notify_all();
        }

        IOrchestrationRunner &runner_;
        const int capacity_;
        const int context_tokens_;
        std::shared_ptr<PhysicalMemorySuballocationLease> decision_storage_;
        std::thread thread_;
        mutable std::mutex mutex_;
        std::condition_variable cv_;
        std::deque<std::function<void()>> commands_;
        bool closed_ = false;
        std::string close_reason_;
        std::string failure_;
        /** @brief Submitted, not yet applied by the driver thread (mutex_). */
        std::map<std::uint64_t, std::shared_ptr<ServingMailbox>> unadmitted_;
        bool runnable_ = false; ///< Driver-thread only.
        bool first_token_alone_ = false; ///< Written before start() returns.
        /** @brief Admitted requests (driver thread; read by stop() after join). */
        std::map<std::uint64_t, std::shared_ptr<ServingMailbox>> mailboxes_;
        std::atomic<std::uint64_t> next_id_{0};
        std::atomic<int> resident_{0};
        std::atomic<int> queued_{0};
        std::atomic<int> suspended_{0};
        std::atomic<std::uint64_t> suspensions_{0};
    };

    /**
     * @brief Lane of one HTTP request into the shared serving session.
     *
     * Tokens are pulled with one-window grants: decodeStep(n) grants at most n
     * tokens and returns as soon as committed tokens arrive, so the request
     * executes only as fast as its consumer reads.
     */
    class BatchedGenerationLane final : public IRequestGenerationLane
    {
    public:
        BatchedGenerationLane(ServingBatchDriver &driver, int context_tokens,
                              ServingBatchDriver::RequestContext context)
            : driver_(driver), context_tokens_(context_tokens),
              cancellation_(std::move(context.cancellation)), lease_(std::move(context.lease))
        {
        }

        /** @brief Retires an unfinished request (cancellation is idempotent). */
        ~BatchedGenerationLane() override
        {
            // Never submitted: nothing executes for this request. Otherwise
            // the execution claim ends only at the runner's terminal event
            // (dispatch or failure), after the posted cancel retired the row.
            if (!mailbox_ && lease_)
                lease_->executionAbandoned();
            if (id_ == 0 || !mailbox_)
                return;
            {
                std::lock_guard lock(mailbox_->mutex);
                if (mailbox_->finish != ServingFinishReason::None)
                    return;
            }
            driver_.cancel(id_);
        }

        BatchedGenerationLane(const BatchedGenerationLane &) = delete;
        BatchedGenerationLane &operator=(const BatchedGenerationLane &) = delete;

        void beginRequest(const std::string &retention, const std::string &cache_key) override
        {
            retention_ = retention;
            cache_key_ = cache_key;
        }
        void setSamplingParams(const SamplingParams &params) override { sampling_ = params; }
        void setStopTokens(const std::vector<int32_t> &tokens) override { stop_tokens_ = tokens; }
        void setPromptRows(std::shared_ptr<const PromptEmbeddingRows> rows) override { prompt_rows_ = std::move(rows); }
        void setOutputBudget(int tokens) override { output_budget_ = tokens; }

        bool prefill(const std::vector<int32_t> &tokens, const PromptProgress &progress) override
        {
            if (mailbox_)
            {
                error_ = "prefill called twice for one serving request";
                return false;
            }
            ServingBatchRequest request;
            request.id = driver_.nextRequestId();
            request.prompt = tokens;
            request.sampling = sampling_;
            request.stop_tokens = stop_tokens_;
            request.prompt_rows = std::move(prompt_rows_);
            // A grant is only pacing. The session needs the actual HTTP
            // limit to finish and retain the prompt instead of waiting for
            // a grant that never comes and being cancelled on lane teardown.
            const int remaining = std::max(1, context_tokens_ - static_cast<int>(tokens.size()));
            request.max_new_tokens = output_budget_ > 0 ? std::min(output_budget_, remaining) : remaining;
            context_bounded_ = request.max_new_tokens == remaining;
            request.paced = true;
            request.prompt_cache_retention = retention_;
            request.prompt_cache_key = cache_key_;
            if (cancellation_ && cancellation_->cancelled())
            {
                error_ = "request cancelled by the client";
                return false;
            }
            if (lease_ && !lease_->beginExecution())
            {
                error_ = "no serving slot or queue place is free for another attempt";
                return false;
            }
            id_ = request.id;
            mailbox_ = driver_.submit(std::move(request), lease_);
            // A transport close from now on cancels the serving request at
            // once, whether it is queued, resident or waiting on its consumer.
            if (cancellation_ && !cancellation_->bind([driver = &driver_, id = id_] { driver->cancel(id); }))
                driver_.cancel(id_);
            std::unique_lock lock(mailbox_->mutex);
            mailbox_->cv.wait(lock, [&] { return mailbox_->admitted; });
            if (!mailbox_->admission_error.empty())
            {
                error_ = mailbox_->admission_error;
                return false;
            }
            const auto ended = [&] { return mailbox_->finish != ServingFinishReason::None; };
            waitFor(lock, [&] { return mailbox_->started_at || ended(); });
            if (mailbox_->started_at && progress.started) progress.started(*mailbox_->started_at);
            waitFor(lock, [&] { return mailbox_->prompt_ready_at || ended(); });
            if (!mailbox_->prompt_ready_at)
            {
                error_ = !mailbox_->error.empty() ? mailbox_->error : "request cancelled by the client";
                return false;
            }
            if (progress.ready) progress.ready(*mailbox_->prompt_ready_at);
            return true;
        }

        GenerationResult decodeStep(int max_tokens) override
        {
            GenerationResult result;
            if (!mailbox_)
            {
                result.error = "decodeStep before prefill";
                return result;
            }
            max_tokens = std::max(1, max_tokens);
            std::unique_lock lock(mailbox_->mutex);
            // Keep streaming pacing credits topped up ahead of multi-step GPU
            // windows so active concurrent requests never hit permitted==0 and
            // split into desynchronized sub-batches. Single-token budgets keep
            // strict one-token pacing for forceDecodeToken() handoffs.
            if (mailbox_->finish == ServingFinishReason::None &&
                (max_tokens > 1 ? outstanding_ < max_tokens
                                : (mailbox_->tokens.empty() && outstanding_ == 0)))
            {
                const int top_up = max_tokens - outstanding_;
                outstanding_ = max_tokens;
                lock.unlock();
                driver_.grant(id_, top_up);
                lock.lock();
            }
            waitForOutput(lock);
            return drain(max_tokens, result);
        }

        bool servesFirstTokenAlone() const override { return driver_.servesFirstTokenAlone(); }

        GenerationResult forceDecodeToken(int32_t token) override
        {
            GenerationResult result;
            if (!mailbox_)
            {
                result.error = "forceDecodeToken before prefill";
                return result;
            }
            std::unique_lock lock(mailbox_->mutex);
            // A forced token must be the very next output. With a live grant
            // or undelivered sampled tokens it would not be: fail fast.
            if (outstanding_ > 0 || !mailbox_->tokens.empty())
            {
                result.error = "forceDecodeToken with an outstanding sampled-token grant";
                return result;
            }
            if (mailbox_->finish != ServingFinishReason::None)
                return drain(1, result);
            lock.unlock();
            driver_.force(id_, token);
            lock.lock();
            waitForOutput(lock);
            return drain(1, result);
        }

        std::string lastError() const override { return error_; }

        /** @brief Publish the runner's stage timeline on its owning (driver) thread. */
        void flushStageTimeline() override
        {
            try
            {
                driver_.call([](IOrchestrationRunner &runner) { runner.flushStageTimeline(); });
            }
            catch (const std::exception &error)
            {
                LOG_WARN("[ServingBatchDriver] stage timeline not published: " << error.what());
            }
        }

        /** @brief Distinguish full terminal restores from KV-only partial hits. */
        RequestRuntimeSummary requestRuntimeSummary() const override
        {
            RequestRuntimeSummary summary;
            if (!mailbox_)
                return summary;
            std::lock_guard lock(mailbox_->mutex);
            if (mailbox_->runtime)
                return *mailbox_->runtime;
            auto &prefix = summary.prefix_request;
            prefix.enabled = mailbox_->prefix_cache_enabled;
            prefix.requested_tokens = mailbox_->prompt_tokens;
            prefix.matched_tokens = mailbox_->cached_prompt_tokens;
            prefix.matched_blocks = mailbox_->prefix_matched_blocks;
            prefix.hit = mailbox_->pooled_hit && mailbox_->prompt_tokens > 0 &&
                mailbox_->cached_prompt_tokens == mailbox_->prompt_tokens;
            prefix.terminal_logits_restored = prefix.hit;
            prefix.hybrid_state_restored = mailbox_->recurrent_restored;
            if (const auto &mtp = mailbox_->mtp)
            {
                prefix.mtp_state_restored = mailbox_->pooled_hit;
                prefix.terminal_hidden_restored = prefix.hit;
                summary.mtp_request = mtp->summary;
                summary.mtp_verifier_runs = mtp->verifier_runs;
                summary.mtp_verifier_token_count = mtp->verifier_tokens;
            }
            prefix.partial_hit = !prefix.hit && (mailbox_->pooled_hit || mailbox_->cached_prompt_tokens > 0);
            prefix.storage_tier = mailbox_->pooled_hit
                ? mailbox_->pooled_source_tier
                : (mailbox_->cached_prompt_tokens > 0 ? "ram" : "none");
            return summary;
        }

    private:
        /** @brief Poll interval of the transport probe while waiting for output. */
        static constexpr std::chrono::milliseconds kConnectionPoll{200};

        /** @brief Wait (mailbox lock held) for output or a terminal state. */
        void waitForOutput(std::unique_lock<std::mutex> &lock)
        {
            waitFor(lock, [&] { return !mailbox_->tokens.empty() || mailbox_->finish != ServingFinishReason::None; });
        }

        /** @brief Wait (mailbox lock held), polling the transport so a vanished client cancels the request. */
        template <typename Ready>
        void waitFor(std::unique_lock<std::mutex> &lock, const Ready &ready)
        {
            while (!mailbox_->cv.wait_for(lock, kConnectionPoll, ready))
            {
                if (!cancellation_)
                    continue;
                lock.unlock();
                (void)cancellation_->pollConnection(); // posts the runner cancellation once
                lock.lock();
            }
        }

        /** @brief Move up to @p max_tokens delivered tokens out (mailbox lock held). */
        GenerationResult &drain(int max_tokens, GenerationResult &result)
        {
            while (!mailbox_->tokens.empty() && static_cast<int>(result.tokens.size()) < max_tokens)
            {
                result.tokens.push_back(mailbox_->tokens.front());
                mailbox_->tokens.pop_front();
            }
            outstanding_ = mailbox_->finish != ServingFinishReason::None
                               ? 0
                               : std::max(0, outstanding_ - static_cast<int>(result.tokens.size()));
            if (mailbox_->finish == ServingFinishReason::Error)
                result.error = mailbox_->error.empty() ? "serving request failed" : mailbox_->error;
            if (mailbox_->finish == ServingFinishReason::Cancelled && result.tokens.empty())
                result.error = "serving request cancelled";
            // Only EOS is filtered by the response formatter. The last
            // length-limited token is content, including for a one-token
            // request. Authored limits end the handler's own budget loop.
            if (mailbox_->tokens.empty())
            {
                result.is_complete = mailbox_->finish == ServingFinishReason::Stop;
                result.reached_context_limit = context_bounded_ && mailbox_->finish == ServingFinishReason::Length;
            }
            return result;
        }

        ServingBatchDriver &driver_;
        const int context_tokens_;
        std::shared_ptr<ServingRequestCancellation> cancellation_;
        std::shared_ptr<ServingResponseLeasePool::Lease> lease_;
        std::string retention_;
        std::string cache_key_;
        SamplingParams sampling_;
        std::vector<int32_t> stop_tokens_;
        std::shared_ptr<const PromptEmbeddingRows> prompt_rows_;
        std::uint64_t id_ = 0;
        std::shared_ptr<ServingMailbox> mailbox_;
        int output_budget_ = 0;
        bool context_bounded_ = false;
        int outstanding_ = 0;
        std::string error_;
    };

    inline std::unique_ptr<IRequestGenerationLane> ServingBatchDriver::makeLane()
    {
        return std::make_unique<BatchedGenerationLane>(*this, context_tokens_, RequestScope::current());
    }
} // namespace llaminar2

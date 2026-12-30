/**
 * @file IServingSession.h
 * @brief A serving session as its runner and the HTTP driver see it.
 *
 * ServingSession runs up to N requests through shared forwards of a runner with
 * serving rows. SingleRequestSession serves on every other runner, whose graphs
 * hold one request at a time. Both queue, pace, cancel and report requests in
 * the same way.
 */
#pragma once

#include "execution/serving/ServingBatch.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
    class IServingTraceRecorder;

    class IServingSession
    {
    public:
        virtual ~IServingSession() = default;

        /**
         * @brief Submit one immutable request.
         *
         * Direct when it can start with the next step, Queued when it waits for
         * a running request to end, Refused otherwise (invalid request, live id,
         * full queue, failed session), with the reason in @p error.
         */
        virtual ServingSubmissionOutcome submit(ServingBatchRequest request, std::string &error) = 0;
        /** @brief End a queued or running request at the next step. Other ids are ignored. */
        virtual void cancel(std::uint64_t id) = 0;
        /** @brief Allow a paced request to produce @p tokens more tokens. */
        virtual void grant(std::uint64_t id, int tokens) = 0;
        /** @brief Commit @p token as the next output instead of sampling. */
        virtual void force(std::uint64_t id, int32_t token) = 0;

        /**
         * @brief Advance the running requests, start waiting ones, and report what changed.
         *
         * Includes the maintenance that the runner needs after every committed decode
         * step. It runs before the runner drops the state of a finished request.
         */
        virtual std::vector<ServingBatchEvent> step() = 0;
        /** @return Whether no request runs or waits. */
        virtual bool idle() const = 0;
        /** @return Whether the next step can make progress without a new command. */
        virtual bool hasRunnableWork() const = 0;
        virtual ServingBatchOccupancy occupancy() const = 0;
        /** @return Why the session serves nothing any more; empty while healthy. */
        virtual const std::string &failure() const = 0;
        /** @brief Drop every request and release all state. */
        virtual void end() = 0;
        virtual void setTraceRecorder(std::shared_ptr<IServingTraceRecorder> recorder) = 0;
    };
} // namespace llaminar2

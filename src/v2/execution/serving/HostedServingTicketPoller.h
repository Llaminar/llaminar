/**
 * @file HostedServingTicketPoller.h
 * @brief Non-blocking host ticket poll loop for hosted CPU+GPU serving windows.
 *
 * Bridges mapped GPU-to-host dispatch ticket publication (polled via
 * MoEOverlayDispatchTicketStorage::pollCapturedPublication()) with
 * CUDAServingWindowGroup::Limits::poll so a single captured CUDA serving window
 * can interleave CPU expert execution without blocking or leaving the graph.
 */
#pragma once

#include "execution/moe/MoEOverlaySparseCollective.h"

#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{

/** @brief Non-blocking round-robin poller for hosted CPU+GPU MoE dispatch tickets. */
class HostedServingTicketPoller final
{
public:
    using ServiceFn = std::function<bool(std::string &error)>;

    struct Entry
    {
        const MoEOverlayDispatchTicketStorage *outbound = nullptr;
        ServiceFn service;
    };

    /** @brief Register one hosted layer/device endpoint before opening the serving window. */
    void add(const MoEOverlayDispatchTicketStorage *outbound, ServiceFn service)
    {
        if (!outbound || !service)
            throw std::invalid_argument("HostedServingTicketPoller::add requires a valid ticket and service callback");
        entries_.push_back(Entry{.outbound = outbound, .service = std::move(service)});
    }

    /** @return Number of registered hosted endpoints. */
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }

    /** @return Total number of published tickets serviced so far. */
    [[nodiscard]] std::uint64_t servicedCount() const noexcept { return serviced_; }

    /**
     * @brief Poll all registered endpoints once without blocking.
     * @param error Populated only on fatal protocol or service failure.
     * @return True when healthy (whether 0 or more tickets were serviced); false to abort the window.
     */
    [[nodiscard]] bool poll(std::string &error)
    {
        error.clear();
        const std::size_t count = entries_.size();
        if (count == 0) return true;
        for (std::size_t step = 0; step < count; ++step)
        {
            const std::size_t idx = (cursor_ + step) % count;
            const auto &entry = entries_[idx];
            std::string poll_error;
            const auto status = entry.outbound->pollCapturedPublication(&poll_error);
            if (status == MoEOverlayDispatchTicketStorage::CapturedPublicationPollStatus::Pending)
                continue;
            if (status == MoEOverlayDispatchTicketStorage::CapturedPublicationPollStatus::Error)
            {
                error = poll_error.empty()
                    ? "hosted serving ticket poll reported a protocol error"
                    : std::move(poll_error);
                return false;
            }
            if (!entry.service(error))
            {
                if (error.empty()) error = "hosted serving ticket service failed";
                return false;
            }
            ++serviced_;
            cursor_ = (idx + 1) % count;
        }
        return true;
    }

private:
    std::vector<Entry> entries_;
    std::size_t cursor_ = 0;
    std::uint64_t serviced_ = 0;
};

} // namespace llaminar2

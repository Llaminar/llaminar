/**
 * @file SpeculativeDomainFinish.h
 * @brief Bound the time between the first and the last member that finishes one operation of a tensor-parallel domain.
 *
 * All members run the same transactions, so they finish almost together. If one
 * ends early without an error, its siblings wait in their next sum for ever. The
 * members that did finish notice this here, and their error cancels the domain.
 */
#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string>

namespace llaminar2
{
/** @brief One operation of a domain; every member calls run() once from its own worker. */
class SpeculativeDomainFinish final
{
public:
    /**
     * @param members Members of the domain.
     * @param limit Longest wait of a finished member for its siblings.
     */
    SpeculativeDomainFinish(std::size_t members, std::chrono::milliseconds limit) : members_(members), limit_(limit) {}

    /**
     * @brief Run one member's work, then wait for the other members.
     * @throws std::runtime_error If a sibling neither finished nor failed in time. An error of @p work passes through.
     */
    template <class Work>
    void run(Work &&work)
    {
        try { work(); }
        catch (...)
        {
            // The failed member reports the reason; finished siblings need not wait for it.
            const std::lock_guard lock(mutex_);
            failed_ = true;
            changed_.notify_all();
            throw;
        }
        std::unique_lock lock(mutex_);
        ++finished_;
        changed_.notify_all();
        if (!changed_.wait_for(lock, limit_, [&] { return failed_ || finished_ == members_; }))
            throw std::runtime_error("DeepSeek-V4 speculation diverged: " + std::to_string(finished_) + " of " +
                std::to_string(members_) + " tensor-parallel members finished");
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    const std::size_t members_;
    const std::chrono::milliseconds limit_;
    std::size_t finished_ = 0;
    bool failed_ = false;
};
} // namespace llaminar2

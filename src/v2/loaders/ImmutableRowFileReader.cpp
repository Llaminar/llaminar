/**
 * @file ImmutableRowFileReader.cpp
 * @brief Scattered row reads over the page cache, without a mapping and without allocation per call.
 */
#include "ImmutableRowFileReader.h"

#include "utils/ScopedOpenMPPartitionAffinity.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <stdexcept>
#include <sys/uio.h>
#include <unistd.h>
#include <utility>

namespace llaminar2
{
/** @brief One large batch. Threads take blocks of rows until none is left or one thread failed. */
struct ImmutableRowFileReader::Job
{
    const Batch &batch;
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    // Guarded by mutex_ once the job is listed:
    std::size_t helpers = 0;
    ImmutableRowGatherObservation seen;
    std::exception_ptr error;
    Job *following = nullptr;

    bool open() const { return !failed.load(std::memory_order_relaxed) && next.load(std::memory_order_relaxed) < batch.count; }
};

ImmutableRowFileReader::ImmutableRowFileReader(int fd, std::string path, std::uint64_t first_byte, std::size_t row_bytes)
    : fd_(fd), path_(std::move(path)), first_byte_(first_byte), page_bytes_(static_cast<std::uint64_t>(::sysconf(_SC_PAGESIZE))), row_bytes_(row_bytes)
{
    // Rows are scattered: what lies around them is not worth reading. This is advice, so a file system may refuse it.
    (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    // The helpers may run on every core of this rank, not only on the one of the thread that loads the model.
    const ScopedOpenMPPartitionAffinity rank_cores;
    helpers_.reserve(kHelpers);
    try
    {
        for (std::size_t i = 0; i < kHelpers; ++i) helpers_.emplace_back(&ImmutableRowFileReader::help, this);
    }
    catch (...)
    {
        { std::lock_guard lock(mutex_); stop_ = true; }
        opened_.notify_all();
        for (auto &helper : helpers_) helper.join();
        throw;
    }
}

ImmutableRowFileReader::~ImmutableRowFileReader()
{
    { std::lock_guard lock(mutex_); stop_ = true; }
    opened_.notify_all();
    for (auto &helper : helpers_) helper.join();
}

ImmutableRowGatherObservation ImmutableRowFileReader::read(std::span<const std::int64_t> ids, std::byte *destination)
{
    return run({ids.size(), ids.data(), nullptr, destination});
}

ImmutableRowGatherObservation ImmutableRowFileReader::read(std::span<const ImmutableRowTableScatterRow> rows, std::byte *destination)
{
    return run({rows.size(), nullptr, rows.data(), destination});
}

ImmutableRowGatherObservation ImmutableRowFileReader::run(const Batch &batch)
{
    if (batch.count <= 2 * kBlockRows)
    {
        ImmutableRowGatherObservation seen;
        readBlock(batch, 0, batch.count, seen);
        return seen;
    }
    Job job{.batch = batch};
    {
        std::lock_guard lock(mutex_);
        job.following = std::exchange(jobs_, &job);
    }
    opened_.notify_all();
    work(job);
    std::unique_lock lock(mutex_);
    // No helper can find the job from here on. Those that have it still write rows.
    auto **link = &jobs_;
    while (*link != &job) link = &(*link)->following;
    *link = job.following;
    finished_.wait(lock, [&] { return job.helpers == 0; });
    if (job.error) std::rethrow_exception(job.error);
    return job.seen;
}

void ImmutableRowFileReader::work(Job &job)
{
    ImmutableRowGatherObservation seen;
    std::exception_ptr error;
    try
    {
        while (!job.failed.load(std::memory_order_relaxed))
        {
            const auto begin = job.next.fetch_add(kBlockRows, std::memory_order_relaxed);
            if (begin >= job.batch.count) break;
            readBlock(job.batch, begin, std::min(begin + kBlockRows, job.batch.count), seen);
        }
    }
    catch (...)
    {
        error = std::current_exception();
        job.failed.store(true, std::memory_order_relaxed);
    }
    std::lock_guard lock(mutex_);
    job.seen.readyRows += seen.readyRows;
    job.seen.waitedRows += seen.waitedRows;
    if (error && !job.error) job.error = error;
}

ImmutableRowFileReader::Job *ImmutableRowFileReader::openJob() const
{
    Job *best = nullptr; // Two cards ask at the same time; the one with fewer helpers gets the next.
    for (auto *job = jobs_; job; job = job->following)
        if (job->open() && (!best || job->helpers < best->helpers)) best = job;
    return best;
}

void ImmutableRowFileReader::help()
{
    std::unique_lock lock(mutex_);
    while (true)
    {
        Job *job = nullptr;
        opened_.wait(lock, [&] { return stop_ || (job = openJob()); });
        if (stop_) return;
        ++job->helpers;
        lock.unlock();
        work(*job);
        lock.lock();
        if (--job->helpers == 0) finished_.notify_all();
    }
}

void ImmutableRowFileReader::readBlock(const Batch &batch, std::size_t begin, std::size_t end, ImmutableRowGatherObservation &seen) const
{
    struct Missing { std::uint64_t offset; std::byte *out; };
    std::array<Missing, kRowsInFlight> flight; // A ring; the oldest row has had the most time to arrive.
    std::size_t oldest = 0, newest = 0;
    for (auto i = begin; i < end; ++i)
    {
        const auto id = static_cast<std::uint64_t>(batch.ids ? batch.ids[i] : batch.scattered[i].source_row);
        const Missing row{first_byte_ + id * row_bytes_, batch.destination + (batch.ids ? i : batch.scattered[i].response_row) * row_bytes_};
        const iovec part{row.out, row_bytes_};
        // Anything but a whole row, also an error, is settled by the reading that waits.
        if (::preadv2(fd_, &part, 1, static_cast<off_t>(row.offset), RWF_NOWAIT) == static_cast<ssize_t>(row_bytes_))
        {
            ++seen.readyRows;
            continue;
        }
        const auto page = row.offset / page_bytes_ * page_bytes_;
        (void)::posix_fadvise(fd_, static_cast<off_t>(page), static_cast<off_t>(row.offset + row_bytes_ - page), POSIX_FADV_WILLNEED);
        if (newest - oldest == flight.size())
        {
            const auto &due = flight[oldest++ % flight.size()];
            readRow(due.offset, due.out);
        }
        flight[newest++ % flight.size()] = row;
        ++seen.waitedRows;
    }
    for (; oldest != newest; ++oldest) readRow(flight[oldest % flight.size()].offset, flight[oldest % flight.size()].out);
}

void ImmutableRowFileReader::readRow(std::uint64_t offset, std::byte *out) const
{
    for (std::size_t done = 0; done < row_bytes_;)
    {
        const auto n = ::pread(fd_, out + done, row_bytes_ - done, static_cast<off_t>(offset + done));
        if (n > 0) done += static_cast<std::size_t>(n);
        else if (n == 0)
            throw std::runtime_error("immutable row table: " + path_ + " ends inside the row at byte " + std::to_string(offset) + "; the file was cut");
        else if (errno != EINTR)
            throw std::runtime_error("immutable row table: reading " + path_ + " at byte " + std::to_string(offset) + " failed: " + std::strerror(errno));
    }
}
} // namespace llaminar2

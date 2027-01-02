/**
 * @file ImmutableRowFileReader.h
 * @brief Reads scattered table rows from a file with many reads in flight.
 *
 * Rows go from the page cache straight into the memory of the caller. The file is never mapped: a mapping of the whole table would count
 * its cached pages as used memory of the process, small mappings cost an unmapping per row, which interrupts every core of the process,
 * and a disk error in a mapping ends the process instead of the request.
 *
 * A row is first read without waiting. Only for a missing row the kernel is asked to fetch its pages, and the thread goes on; the row is
 * read when enough others are on their way. So one thread keeps the queue of a disk filled. A large batch, a prompt, also wakes a few
 * helper threads that live as long as the table and sleep between batches. A small one, a decoded token, stays in the calling thread.
 */
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace llaminar2
{
/** @brief One selected source row and its position in a caller-owned native response; targets must be strictly ordered. */
struct ImmutableRowTableScatterRow final
{
    std::int64_t source_row;
    std::size_t response_row;
};

/** @brief How the rows of one successful gather came out of the file; RAM and empty gathers report zero. */
struct ImmutableRowGatherObservation
{
    std::uint64_t readyRows = 0;  ///< Read at once: the page cache held them.
    std::uint64_t waitedRows = 0; ///< Not available at once: read from the disk, or a file system that cannot tell.
};

/** @brief Concurrent reader of fixed-size rows of one open file. Every call is independent; several threads may call. */
class ImmutableRowFileReader final
{
public:
    /**
     * @param fd Open file, owned by the caller and open until this reader is gone.
     * @param path Its name, for messages.
     * @param first_byte File offset of row 0.
     */
    ImmutableRowFileReader(int fd, std::string path, std::uint64_t first_byte, std::size_t row_bytes);
    ~ImmutableRowFileReader();
    ImmutableRowFileReader(const ImmutableRowFileReader &) = delete;
    ImmutableRowFileReader &operator=(const ImmutableRowFileReader &) = delete;

    /** @brief Read row ids[i] to position i. Ids may repeat; ids and destination were checked by the caller. */
    ImmutableRowGatherObservation read(std::span<const std::int64_t> ids, std::byte *destination);
    /** @brief Read every source row to its response position. */
    ImmutableRowGatherObservation read(std::span<const ImmutableRowTableScatterRow> rows, std::byte *destination);
    // Both throw std::runtime_error for a disk error or a file that ends inside a row. The destination is then incomplete.

    /** @brief Memory that a reader keeps: the used part of the helpers' stacks. The page cache belongs to the system. */
    static constexpr std::size_t physicalBytes() noexcept { return kHelpers * kHelperStackBytes; }

private:
    struct Batch
    {
        std::size_t count;
        const std::int64_t *ids;                     ///< Null for scattered rows.
        const ImmutableRowTableScatterRow *scattered;
        std::byte *destination;
    };
    struct Job;
    // More threads read a cold prompt hardly faster, but cost twice the processor time.
    static constexpr std::size_t kHelpers = 3, kHelperStackBytes = 64 * 1024;
    static constexpr std::size_t kBlockRows = 512, kRowsInFlight = 64;

    ImmutableRowGatherObservation run(const Batch &batch);
    void work(Job &job);
    void readBlock(const Batch &batch, std::size_t begin, std::size_t end, ImmutableRowGatherObservation &seen) const;
    void readRow(std::uint64_t offset, std::byte *out) const;
    void help();
    Job *openJob() const;

    const int fd_;
    const std::string path_;
    const std::uint64_t first_byte_, page_bytes_;
    const std::size_t row_bytes_;
    std::mutex mutex_;                         ///< Guards the jobs, their results and stop_.
    std::condition_variable opened_, finished_;
    Job *jobs_ = nullptr;                      ///< Running large batches; each lives on the stack of its caller.
    bool stop_ = false;
    std::vector<std::thread> helpers_;
};
} // namespace llaminar2

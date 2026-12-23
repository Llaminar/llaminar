/**
 * @file PrefixDiskHooks.h
 * @brief Replaces the disk calls of the pooled prefix store in one test binary.
 *
 * The worker thread of the store calls pread, pwrite and fdatasync. A test can
 * observe them, fail any single call, or hold the worker at a known point.
 * Include this from exactly one source file of a test executable.
 */
#pragma once

#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <sys/syscall.h>
#include <unistd.h>

namespace llaminar2::test
{
/** @brief What the replaced calls do first. Each hook returns 0 to continue, or the errno to fail with. */
class PrefixDiskHooks
{
public:
    using Write = std::function<int(std::span<const std::byte>, std::uint64_t)>;
    using Read = std::function<int(std::uint64_t)>;
    using Sync = std::function<int()>;

    static PrefixDiskHooks &instance()
    {
        static PrefixDiskHooks hooks;
        return hooks;
    }
    void set(Write write, Read read, Sync sync)
    {
        std::lock_guard lock(mutex_);
        write_ = std::move(write);
        read_ = std::move(read);
        sync_ = std::move(sync);
    }
    Write write() const { std::lock_guard lock(mutex_); return write_; }
    Read read() const { std::lock_guard lock(mutex_); return read_; }
    Sync sync() const { std::lock_guard lock(mutex_); return sync_; }

private:
    mutable std::mutex mutex_;
    Write write_;
    Read read_;
    Sync sync_;
};

/** @brief Installs hooks for one scope. */
struct ScopedPrefixDiskHooks
{
    ScopedPrefixDiskHooks(PrefixDiskHooks::Write write, PrefixDiskHooks::Read read, PrefixDiskHooks::Sync sync)
    {
        PrefixDiskHooks::instance().set(std::move(write), std::move(read), std::move(sync));
    }
    ~ScopedPrefixDiskHooks() { clear(); }
    static void clear() { PrefixDiskHooks::instance().set({}, {}, {}); }
    ScopedPrefixDiskHooks(const ScopedPrefixDiskHooks &) = delete;
    ScopedPrefixDiskHooks &operator=(const ScopedPrefixDiskHooks &) = delete;
};

/** @brief A slow disk: calls that pass through stop here until open(). */
class DiskGate
{
public:
    /** @brief Called on the worker thread. */
    int pass()
    {
        std::unique_lock lock(mutex_);
        waiting_ = true;
        changed_.notify_all();
        changed_.wait(lock, [&] { return open_; });
        return 0;
    }
    /** @brief Block until the worker has reached the gate. */
    void reached()
    {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return waiting_; });
    }
    void open()
    {
        std::lock_guard lock(mutex_);
        open_ = true;
        changed_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool waiting_ = false, open_ = false;
};
} // namespace llaminar2::test

extern "C" ssize_t pwrite(int fd, const void *data, std::size_t bytes, off_t offset)
{
    if (const auto hook = llaminar2::test::PrefixDiskHooks::instance().write())
        if (const int error = hook({static_cast<const std::byte *>(data), bytes}, static_cast<std::uint64_t>(offset)))
        {
            errno = error;
            return -1;
        }
    return ::syscall(SYS_pwrite64, fd, data, bytes, offset);
}

extern "C" ssize_t pread(int fd, void *data, std::size_t bytes, off_t offset)
{
    if (const auto hook = llaminar2::test::PrefixDiskHooks::instance().read())
        if (const int error = hook(static_cast<std::uint64_t>(offset)))
        {
            errno = error;
            return -1;
        }
    return ::syscall(SYS_pread64, fd, data, bytes, offset);
}

extern "C" int fdatasync(int)
{
    if (const auto hook = llaminar2::test::PrefixDiskHooks::instance().sync())
        if (const int error = hook())
        {
            errno = error;
            return -1;
        }
    return 0; // Tests check the order of syncs, not the disk.
}

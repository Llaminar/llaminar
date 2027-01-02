/**
 * @file CpuDirectIORing.h
 * @brief Zero-dependency raw Linux io_uring wrapper for batched O_DIRECT routed-expert reads.
 *
 * Uses raw `linux/io_uring.h` syscalls (`__NR_io_uring_setup`, `__NR_io_uring_enter`)
 * with zero external library dependencies (no `liburing` required). Automatically
 * degrades cleanly when compiled on non-Linux hosts or run in kernels/sandboxes
 * where `io_uring_setup` returns ENOSYS/EPERM.
 *
 * Threading model: each `CpuDirectIORing` instance is owned and driven by a single
 * I/O dispatcher thread (no internal locking on the hot submit/reap path).
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#define LLAMINAR_HAS_LINUX_IO_URING_HEADER 1
#include <linux/io_uring.h>
// <linux/io_uring.h> transitively includes <linux/fs.h>, which defines BLOCK_SIZE.
// Undefine it immediately so it never collides with TensorBlock::BLOCK_SIZE constants.
#ifdef BLOCK_SIZE
#undef BLOCK_SIZE
#endif
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#endif

#ifndef LLAMINAR_HAS_LINUX_IO_URING_HEADER
#define LLAMINAR_HAS_LINUX_IO_URING_HEADER 0
#endif

namespace llaminar2
{
    /** @brief Single positioned file read request for batched async submission. */
    struct DirectIOReadOp
    {
        int fd = -1;
        std::uint8_t *dst = nullptr;
        std::uint64_t offset = 0u;
        std::size_t length = 0u;
        std::uint64_t user_data = 0u;
    };

    /**
     * @brief Lightweight RAII raw Linux io_uring ring for batched `IORING_OP_READ`.
     *
     * Guarantees exact-length completion (automatically resubmits short reads) and
     * reports fatal errors (negative errno or premature EOF) without silent fallback.
     */
    class CpuDirectIORing final
    {
    public:
        CpuDirectIORing() noexcept = default;
        ~CpuDirectIORing() noexcept { shutdown(); }

        CpuDirectIORing(const CpuDirectIORing &) = delete;
        CpuDirectIORing &operator=(const CpuDirectIORing &) = delete;

        /**
         * @brief Attempt to initialize an io_uring instance with at least @p min_entries SQEs.
         * @return true if io_uring is active; false if unsupported/blocked (caller falls back to pread).
         */
        [[nodiscard]] bool init(std::uint32_t min_entries = 64u) noexcept
        {
            shutdown();
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
            std::uint32_t entries = 32u;
            while (entries < min_entries && entries < 1024u)
                entries <<= 1u;

            io_uring_params params{};
            const long fd = ::syscall(__NR_io_uring_setup, entries, &params);
            if (fd < 0)
                return false;
            ring_fd_ = static_cast<int>(fd);

            sq_ring_bytes_ = params.sq_off.array + params.sq_entries * sizeof(std::uint32_t);
            cq_ring_bytes_ = params.cq_off.cqes + params.cq_entries * sizeof(io_uring_cqe);
            if ((params.features & IORING_FEAT_SINGLE_MMAP) != 0u)
            {
                if (cq_ring_bytes_ > sq_ring_bytes_)
                    sq_ring_bytes_ = cq_ring_bytes_;
                cq_ring_bytes_ = sq_ring_bytes_;
            }

            sq_ptr_ = ::mmap(
                nullptr, sq_ring_bytes_, PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
            if (sq_ptr_ == MAP_FAILED)
            {
                shutdown();
                return false;
            }
            if ((params.features & IORING_FEAT_SINGLE_MMAP) != 0u)
            {
                cq_ptr_ = sq_ptr_;
            }
            else
            {
                cq_ptr_ = ::mmap(
                    nullptr, cq_ring_bytes_, PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
                if (cq_ptr_ == MAP_FAILED)
                {
                    shutdown();
                    return false;
                }
            }

            sqes_bytes_ = params.sq_entries * sizeof(io_uring_sqe);
            sqes_ = static_cast<io_uring_sqe *>(::mmap(
                nullptr, sqes_bytes_, PROT_READ | PROT_WRITE,
                MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
            if (sqes_ == MAP_FAILED)
            {
                sqes_ = nullptr;
                shutdown();
                return false;
            }

            auto *sq_base = static_cast<std::uint8_t *>(sq_ptr_);
            sq_head_ = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.head);
            sq_tail_ = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.tail);
            sq_ring_mask_ = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.ring_mask);
            sq_array_ = reinterpret_cast<std::uint32_t *>(sq_base + params.sq_off.array);

            auto *cq_base = static_cast<std::uint8_t *>(cq_ptr_);
            cq_head_ = reinterpret_cast<std::uint32_t *>(cq_base + params.cq_off.head);
            cq_tail_ = reinterpret_cast<std::uint32_t *>(cq_base + params.cq_off.tail);
            cq_ring_mask_ = reinterpret_cast<std::uint32_t *>(cq_base + params.cq_off.ring_mask);
            cqes_ = reinterpret_cast<io_uring_cqe *>(cq_base + params.cq_off.cqes);
            sq_entries_ = params.sq_entries;
            active_.store(true, std::memory_order_release);
            return true;
#else
            (void)min_entries;
            return false;
#endif
        }

        void shutdown() noexcept
        {
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER
            if (sqes_ != nullptr && sqes_ != MAP_FAILED)
                ::munmap(sqes_, sqes_bytes_);
            if (cq_ptr_ != nullptr && cq_ptr_ != MAP_FAILED && cq_ptr_ != sq_ptr_)
                ::munmap(cq_ptr_, cq_ring_bytes_);
            if (sq_ptr_ != nullptr && sq_ptr_ != MAP_FAILED)
                ::munmap(sq_ptr_, sq_ring_bytes_);
            if (ring_fd_ >= 0)
                ::close(ring_fd_);
            sqes_ = nullptr;
            sq_ptr_ = nullptr;
            cq_ptr_ = nullptr;
            sq_ring_bytes_ = 0u;
            cq_ring_bytes_ = 0u;
            sqes_bytes_ = 0u;
            ring_fd_ = -1;
            sq_entries_ = 0u;
            sq_head_ = nullptr;
            sq_tail_ = nullptr;
            sq_ring_mask_ = nullptr;
            sq_array_ = nullptr;
            cq_head_ = nullptr;
            cq_tail_ = nullptr;
            cq_ring_mask_ = nullptr;
            cqes_ = nullptr;
#endif
            active_.store(false, std::memory_order_release);
            pending_submit_ = 0u;
        }

        [[nodiscard]] bool active() const noexcept { return active_.load(std::memory_order_acquire); }
        [[nodiscard]] std::uint32_t capacity() const noexcept { return sq_entries_; }
        [[nodiscard]] std::uint32_t pendingSubmit() const noexcept
        {
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER
            if (!active_.load(std::memory_order_acquire))
                return 0u;
            return unsubmittedSqes();
#else
            return pending_submit_;
#endif
        }

        /**
         * @brief Queue one non-blocking `IORING_OP_READ` SQE without entering the kernel.
         * @return true if enqueued; false if the submission queue is currently full or ring inactive.
         */
        [[nodiscard]] bool trySubmitRead(
            int fd,
            std::uint8_t *dst,
            std::uint64_t offset,
            std::size_t length,
            std::uint64_t user_data) noexcept
        {
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER && defined(__NR_io_uring_enter)
            if (!active_.load(std::memory_order_acquire) || length == 0u)
                return false;
            const std::uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            const std::uint32_t tail = *sq_tail_;
            if ((tail - head) >= sq_entries_)
                return false;
            const std::uint32_t mask = *sq_ring_mask_;
            const std::uint32_t sq_idx = tail & mask;
            const std::uint32_t chunk = static_cast<std::uint32_t>(
                length > (1u << 30u) ? (1u << 30u) : length);

            io_uring_sqe &sqe = sqes_[sq_idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode = IORING_OP_READ;
            sqe.fd = fd;
            sqe.off = offset;
            sqe.addr = reinterpret_cast<std::uint64_t>(dst);
            sqe.len = chunk;
            sqe.user_data = user_data;
            sq_array_[sq_idx] = sq_idx;
            __atomic_store_n(sq_tail_, tail + 1u, __ATOMIC_RELEASE);
            pending_submit_ = unsubmittedSqes();
            return true;
#else
            (void)fd; (void)dst; (void)offset; (void)length; (void)user_data;
            return false;
#endif
        }

        /**
         * @brief Submit all queued SQEs and optionally block until @p min_complete CQEs are ready.
         *
         * Computes remaining unsubmitted SQEs directly from `(*sq_tail_ - *sq_head_)` on both
         * partial returns (`0 <= rc < to_submit`) and `EINTR` so no SQE is ever dropped.
         *
         * @return 0 on success, or positive errno on fatal `io_uring_enter` failure.
         */
        [[nodiscard]] int enter(std::uint32_t min_complete) noexcept
        {
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER && defined(__NR_io_uring_enter)
            if (!active_.load(std::memory_order_acquire))
                return EINVAL;
            for (;;)
            {
                const std::uint32_t to_submit = unsubmittedSqes();
                pending_submit_ = to_submit;
                const std::uint32_t ready = readyCqes();
                const std::uint32_t wait_for = (min_complete > ready) ? min_complete : 0u;
                if (to_submit == 0u && wait_for == 0u)
                    return 0;

                const long rc = ::syscall(
                    __NR_io_uring_enter,
                    ring_fd_,
                    to_submit,
                    wait_for,
                    wait_for > 0u ? IORING_ENTER_GETEVENTS : 0u,
                    nullptr,
                    0u);
                pending_submit_ = unsubmittedSqes();

                if (rc < 0)
                {
                    if (errno == EINTR)
                        continue;
                    return errno;
                }
                if (pending_submit_ == 0u && (min_complete == 0u || readyCqes() >= min_complete))
                    return 0;
                if (rc == 0 && to_submit > 0u && pending_submit_ == to_submit && wait_for == 0u)
                    return 0;
            }
#else
            (void)min_complete;
            return ENOSYS;
#endif
        }

        /**
         * @brief Reap all currently ready CQEs without blocking and invoke `on_cqe(user_data, res)`.
         * @return Number of CQEs reaped.
         */
        template <typename OnCqeFn>
        std::size_t reapCqes(OnCqeFn &&on_cqe) noexcept
        {
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER
            if (!active_.load(std::memory_order_acquire))
                return 0u;
            std::uint32_t cq_head = *cq_head_;
            const std::uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            const std::uint32_t cq_mask = *cq_ring_mask_;
            std::size_t count = 0u;
            while (cq_head != cq_tail)
            {
                const io_uring_cqe &cqe = cqes_[cq_head & cq_mask];
                const std::uint64_t ud = cqe.user_data;
                const std::int32_t res = cqe.res;
                ++cq_head;
                ++count;
                on_cqe(ud, res);
            }
            if (count > 0u)
                __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);
            return count;
#else
            (void)on_cqe;
            return 0u;
#endif
        }

        /**
         * @brief Execute a batch of positioned reads concurrently at up to @p max_qd in flight.
         *
         * Automatically handles short reads and `EINTR`/`EAGAIN` retries. Calls
         * `on_complete(op_index, err_errno)` once for each finished operation (where
         * `err_errno == 0` on exact full-length success, or positive errno / `EIO` on EOF/error).
         * Stops submitting new operations after the first fatal error while draining any
         * already-submitted in-flight SQEs cleanly so buffers remain valid until kernel release.
         *
         * @return true if every operation succeeded with exact length; false if any failed.
         */
        template <typename OnCompleteFn>
        bool executeBatch(
            std::span<const DirectIOReadOp> ops,
            std::size_t max_qd,
            OnCompleteFn &&on_complete)
        {
            if (ops.empty())
                return true;
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER && defined(__NR_io_uring_enter)
            if (!active_.load(std::memory_order_acquire))
                return false;

            const std::size_t qd_limit = std::max<std::size_t>(
                1u, std::min<std::size_t>(max_qd, static_cast<std::size_t>(sq_entries_)));

            struct OpState
            {
                std::size_t done = 0u;
            };
            std::vector<OpState> states(ops.size());
            std::vector<std::size_t> retry_queue;
            retry_queue.reserve(qd_limit);

            std::size_t next_new = 0u;
            std::size_t inflight = 0u;
            bool any_error = false;

            const auto submitOne = [&](std::size_t op_idx) -> bool
            {
                const std::uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                std::uint32_t tail = *sq_tail_;
                if ((tail - head) >= sq_entries_)
                    return false;
                const std::uint32_t mask = *sq_ring_mask_;
                const std::uint32_t sq_idx = tail & mask;
                const auto &op = ops[op_idx];
                const std::size_t done = states[op_idx].done;
                const std::size_t rem = op.length - done;
                // Kernel IORING_OP_READ len is uint32_t; cap single chunk at 1 GiB.
                const std::uint32_t chunk = static_cast<std::uint32_t>(
                    rem > (1u << 30u) ? (1u << 30u) : rem);

                io_uring_sqe &sqe = sqes_[sq_idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = IORING_OP_READ;
                sqe.fd = op.fd;
                sqe.off = op.offset + static_cast<std::uint64_t>(done);
                sqe.addr = reinterpret_cast<std::uint64_t>(op.dst + done);
                sqe.len = chunk;
                sqe.user_data = static_cast<std::uint64_t>(op_idx);
                sq_array_[sq_idx] = sq_idx;
                __atomic_store_n(sq_tail_, tail + 1u, __ATOMIC_RELEASE);
                ++inflight;
                return true;
            };

            while ((!any_error && (next_new < ops.size() || !retry_queue.empty())) || inflight > 0u)
            {
                std::uint32_t to_submit = 0u;
                if (!any_error)
                {
                    while (inflight < qd_limit && !retry_queue.empty())
                    {
                        const std::size_t op_idx = retry_queue.back();
                        if (!submitOne(op_idx))
                            break;
                        retry_queue.pop_back();
                        ++to_submit;
                    }
                    while (inflight < qd_limit && next_new < ops.size())
                    {
                        if (!submitOne(next_new))
                            break;
                        ++next_new;
                        ++to_submit;
                    }
                }

                const std::uint32_t min_complete = (inflight > 0u) ? 1u : 0u;
                if (to_submit > 0u || min_complete > 0u)
                {
                    const int err = enter(min_complete);
                    if (err != 0)
                    {
                        any_error = true;
                        // Tear down the ring so kernel async I/O is cancelled before caller buffers are reused/freed.
                        shutdown();
                        on_complete(ops.size(), err);
                        return false;
                    }
                }

                // Reap all available CQEs.
                std::uint32_t cq_head = *cq_head_;
                const std::uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                const std::uint32_t cq_mask = *cq_ring_mask_;
                while (cq_head != cq_tail)
                {
                    const io_uring_cqe &cqe = cqes_[cq_head & cq_mask];
                    const std::size_t op_idx = static_cast<std::size_t>(cqe.user_data);
                    const std::int32_t res = cqe.res;
                    ++cq_head;
                    if (inflight > 0u)
                        --inflight;

                    if (res > 0)
                    {
                        states[op_idx].done += static_cast<std::size_t>(res);
                        if (states[op_idx].done < ops[op_idx].length)
                        {
                            if (!any_error)
                                retry_queue.push_back(op_idx);
                        }
                        else
                        {
                            on_complete(op_idx, 0);
                        }
                    }
                    else if (res == -EAGAIN || res == -EINTR)
                    {
                        if (!any_error)
                            retry_queue.push_back(op_idx);
                    }
                    else
                    {
                        const int err = (res < 0) ? -res : EIO; // res == 0 means unexpected premature EOF
                        any_error = true;
                        on_complete(op_idx, err);
                    }
                }
                __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);
            }

            return !any_error;
#else
            (void)max_qd;
            (void)on_complete;
            return false;
#endif
        }

        /**
         * @brief Execute an arbitrary-length batch of positioned reads using a bounded sliding-window buffer pool.
         *
         * Keeps up to `min(buffer_pool.size(), sq_entries_)` reads continuously in flight across
         * the entire @p ops span with zero drain-per-chunk bubbles and zero extra staging RAM.
         * As each read completes, `on_complete(op_idx, buf_ptr, err_errno)` consumes `buf_ptr`
         * inline, returns the buffer to the free pool, and immediately refills the SQ so NVMe
         * stays saturated across multi-expert waves.
         *
         * @return true if every operation succeeded with exact length; false if any failed.
         */
        template <typename OnCompleteFn>
        bool executeBatchPooled(
            std::span<const DirectIOReadOp> ops,
            std::span<std::uint8_t *const> buffer_pool,
            OnCompleteFn &&on_complete)
        {
            if (ops.empty())
                return true;
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER && defined(__NR_io_uring_enter)
            if (!active_.load(std::memory_order_acquire) || buffer_pool.empty())
                return false;

            const std::size_t qd_limit = std::max<std::size_t>(
                1u, std::min<std::size_t>(buffer_pool.size(), static_cast<std::size_t>(sq_entries_)));

            struct OpState
            {
                std::size_t done = 0u;
                std::size_t buf_idx = 0u;
            };
            struct ReapedCqe
            {
                std::size_t op_idx = 0u;
                std::int32_t res = 0;
            };

            std::vector<OpState> states(ops.size());
            std::vector<std::size_t> free_bufs;
            free_bufs.reserve(qd_limit);
            for (std::size_t b = qd_limit; b > 0u; --b)
                free_bufs.push_back(b - 1u);
            std::vector<std::size_t> retry_queue;
            retry_queue.reserve(qd_limit);
            std::vector<ReapedCqe> reaped;
            reaped.reserve(qd_limit);

            std::size_t next_new = 0u;
            std::size_t inflight = 0u;
            bool any_error = false;

            const auto submitOp = [&](std::size_t op_idx) -> bool
            {
                const std::uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
                const std::uint32_t tail = *sq_tail_;
                if ((tail - head) >= sq_entries_)
                    return false;
                const std::uint32_t mask = *sq_ring_mask_;
                const std::uint32_t sq_idx = tail & mask;
                const auto &op = ops[op_idx];
                const std::size_t done = states[op_idx].done;
                const std::size_t rem = op.length - done;
                const std::uint32_t chunk = static_cast<std::uint32_t>(
                    rem > (1u << 30u) ? (1u << 30u) : rem);
                std::uint8_t *const dst = buffer_pool[states[op_idx].buf_idx];

                io_uring_sqe &sqe = sqes_[sq_idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode = IORING_OP_READ;
                sqe.fd = op.fd;
                sqe.off = op.offset + static_cast<std::uint64_t>(done);
                sqe.addr = reinterpret_cast<std::uint64_t>(dst + done);
                sqe.len = chunk;
                sqe.user_data = static_cast<std::uint64_t>(op_idx);
                sq_array_[sq_idx] = sq_idx;
                __atomic_store_n(sq_tail_, tail + 1u, __ATOMIC_RELEASE);
                ++inflight;
                pending_submit_ = unsubmittedSqes();
                return true;
            };

            const auto refillQueue = [&]()
            {
                if (any_error)
                    return;
                while (inflight < qd_limit && !retry_queue.empty())
                {
                    const std::size_t op_idx = retry_queue.back();
                    if (!submitOp(op_idx))
                        break;
                    retry_queue.pop_back();
                }
                while (inflight < qd_limit && next_new < ops.size() && !free_bufs.empty())
                {
                    const std::size_t buf_idx = free_bufs.back();
                    states[next_new].buf_idx = buf_idx;
                    if (!submitOp(next_new))
                        break;
                    free_bufs.pop_back();
                    ++next_new;
                }
            };

            const auto enterRing = [&](std::uint32_t min_complete) -> bool
            {
                const int err = enter(min_complete);
                if (err != 0)
                {
                    any_error = true;
                    // Tear down the ring so kernel async I/O is cancelled before caller buffers are reused/freed.
                    shutdown();
                    on_complete(ops.size(), nullptr, err);
                    return false;
                }
                return true;
            };

            while ((!any_error && (next_new < ops.size() || !retry_queue.empty())) || inflight > 0u)
            {
                refillQueue();
                const std::uint32_t min_complete = (inflight > 0u) ? 1u : 0u;
                if (!enterRing(min_complete))
                    return false;

                reaped.clear();
                std::uint32_t cq_head = *cq_head_;
                const std::uint32_t cq_tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
                const std::uint32_t cq_mask = *cq_ring_mask_;
                while (cq_head != cq_tail)
                {
                    const io_uring_cqe &cqe = cqes_[cq_head & cq_mask];
                    reaped.push_back(ReapedCqe{
                        .op_idx = static_cast<std::size_t>(cqe.user_data),
                        .res = cqe.res,
                    });
                    ++cq_head;
                    if (inflight > 0u)
                        --inflight;
                }
                __atomic_store_n(cq_head_, cq_head, __ATOMIC_RELEASE);

                for (const auto &item : reaped)
                {
                    const std::size_t op_idx = item.op_idx;
                    const std::int32_t res = item.res;
                    if (res > 0)
                    {
                        states[op_idx].done += static_cast<std::size_t>(res);
                        if (states[op_idx].done < ops[op_idx].length)
                        {
                            if (!any_error)
                                retry_queue.push_back(op_idx);
                            else
                                free_bufs.push_back(states[op_idx].buf_idx);
                        }
                        else
                        {
                            std::uint8_t *const buf = buffer_pool[states[op_idx].buf_idx];
                            on_complete(op_idx, buf, 0);
                            free_bufs.push_back(states[op_idx].buf_idx);
                        }
                    }
                    else if (res == -EAGAIN || res == -EINTR)
                    {
                        if (!any_error)
                            retry_queue.push_back(op_idx);
                        else
                            free_bufs.push_back(states[op_idx].buf_idx);
                    }
                    else
                    {
                        const int err = (res < 0) ? -res : EIO;
                        any_error = true;
                        std::uint8_t *const buf = buffer_pool[states[op_idx].buf_idx];
                        on_complete(op_idx, buf, err);
                        free_bufs.push_back(states[op_idx].buf_idx);
                    }

                    // Keep NVMe saturated while consuming a burst of CQEs inline:
                    // immediately queue replacement SQEs and kick the kernel non-blockingly.
                    if (!any_error && (!retry_queue.empty() || next_new < ops.size()))
                    {
                        refillQueue();
                        const std::uint32_t queued_sqes = unsubmittedSqes();
                        if (queued_sqes >= 4u || (queued_sqes > 0u && inflight * 2u < qd_limit))
                        {
                            if (!enterRing(/*min_complete=*/0u))
                                return false;
                        }
                    }
                }
            }

            return !any_error;
#else
            (void)buffer_pool;
            (void)on_complete;
            return false;
#endif
        }

    private:
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER
        [[nodiscard]] std::uint32_t unsubmittedSqes() const noexcept
        {
            const std::uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            const std::uint32_t tail = *sq_tail_;
            return tail - head;
        }

        [[nodiscard]] std::uint32_t readyCqes() const noexcept
        {
            const std::uint32_t head = *cq_head_;
            const std::uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            return tail - head;
        }
#endif

        std::atomic<bool> active_{false};
        std::uint32_t sq_entries_ = 0u;
        std::uint32_t pending_submit_ = 0u;
#if LLAMINAR_HAS_LINUX_IO_URING_HEADER
        int ring_fd_ = -1;
        void *sq_ptr_ = nullptr;
        std::size_t sq_ring_bytes_ = 0u;
        void *cq_ptr_ = nullptr;
        std::size_t cq_ring_bytes_ = 0u;
        io_uring_sqe *sqes_ = nullptr;
        std::size_t sqes_bytes_ = 0u;

        std::uint32_t *sq_head_ = nullptr;
        std::uint32_t *sq_tail_ = nullptr;
        std::uint32_t *sq_ring_mask_ = nullptr;
        std::uint32_t *sq_array_ = nullptr;

        std::uint32_t *cq_head_ = nullptr;
        std::uint32_t *cq_tail_ = nullptr;
        std::uint32_t *cq_ring_mask_ = nullptr;
        io_uring_cqe *cqes_ = nullptr;
#endif
    };
} // namespace llaminar2

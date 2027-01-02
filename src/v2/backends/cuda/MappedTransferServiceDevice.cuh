/**
 * @file MappedTransferServiceDevice.cuh
 * @brief Graph-bounded CUDA transfer service with device-owned claims.
 *
 * Native future-event consumers can occupy all queues used by independent copy
 * submissions. A root branch of the inference graph is already admitted and
 * can progress its mapped inbox in that situation. One co-resident CTA scans
 * the bounded physical inbox until the inference terminal; independently queued
 * finite passes share the same per-lane claims and cannot duplicate work.
 */
#pragma once

#include "../../transfer/MappedTransferProgressABI.h"
#include <cuda/atomic>
#include <cuda_runtime.h>

namespace llaminar2
{
    /** Read the device nanosecond timer; SM clocks are not a wall-time authority. */
    __device__ __forceinline__ std::uint64_t mappedTransferNanoseconds()
    {
        std::uint64_t value;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
        return value;
    }

    /**
     * @brief Publish whether inference runs, ordered in its captured graph.
     *
     * Only kernels of the same GPU exchange this word, so it lives in device memory.
     */
    static __global__ void mappedTransferWakeStateKernel(
        std::uint64_t *wake, MappedTransferWakeState value)
    {
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_device>(*wake)
            .store(static_cast<std::uint64_t>(value), ::cuda::memory_order_release);
    }

    /**
     * @return Whether this worker must leave: a graph-owned one when its graph has ended, a finite one when a graph runs.
     * @param wake Device word of the epoch.
     * @param captured Whether a graph owns the worker.
     */
    __device__ __forceinline__ bool mappedTransferMustLeave(const std::uint64_t *wake, bool captured)
    {
        const auto state = ::cuda::atomic_ref<const std::uint64_t, ::cuda::thread_scope_device>(*wake)
                               .load(::cuda::memory_order_acquire);
        const bool complete = (state & static_cast<std::uint64_t>(MappedTransferWakeState::InferenceComplete)) != 0u;
        return complete == captured;
    }

    /**
     * @brief Progress independent inboxes under an explicit bounded lifetime.
     * @tparam Payload Allocation-free operation sharing this claim/completion protocol.
     * @param commands Immutable host publications, one per physical inbox.
     * @param completions GPU release receipts acquired by the maintenance owner.
     * @param cursors Device-only locks and partial byte positions shared by workers.
     * @param capacity Bounded physical inbox count, unrelated to model layer count.
     * @param maximum_bytes Admission-time extent limit for every command.
     * @param wake Device word of the epoch, telling whether an inference graph runs.
     * @param run Typed lifetime; no mode waits for another worker's lock.
     *
     * Every copying thread system-fences before releasing its claim or publishing
     * completion. A fence only in thread zero does not publish other threads'
     * mapped writes. While retaining a claim, successive 64 KiB copy quanta need
     * no system fence or PCIe cursor writes: only retirement/completion publishes.
     *
     * A graph-owned worker spends most of its life without work, beside inference
     * that talks to the host over the same PCIe link. While idle it therefore reads
     * only the doorbell there, and ever less often. Its lifetime word is in device
     * memory. It visits the inboxes on entry, after a ring, and again while another
     * worker holds one of them. CapturedWhileOutstanding returns instead of idling.
     */
    template <typename Payload>
    __global__ void mappedTransferServiceKernel(
        const MappedTransferProgressCommand *commands,
        MappedTransferProgressCompletion *completions,
        MappedTransferServiceCursor *cursors,
        std::size_t capacity, std::size_t maximum_bytes,
        const std::uint64_t *wake, MappedTransferServiceRun run)
    {
        constexpr std::uint64_t quantum = 64u * 1024u;
        constexpr unsigned minimum_idle_sleep_nanoseconds = 128u;
        constexpr unsigned maximum_idle_sleep_nanoseconds = 16u * 1024u;
        // A move lasts milliseconds, so this delay before its first command costs it little.
        constexpr unsigned maximum_poll_nanoseconds = 256u * 1024u;
        __shared__ MappedTransferProgressCommand command;
        __shared__ std::uint64_t position;
        __shared__ std::uint64_t started_nanoseconds;
        __shared__ unsigned admitted;
        __shared__ unsigned closed;
        __shared__ unsigned error;
        __shared__ unsigned visit;
        const auto &doorbell = *reinterpret_cast<const MappedTransferServiceDoorbell *>(completions + capacity);
        const bool captured = run != MappedTransferServiceRun::FinitePass;
        std::uint64_t rings = 0u;
        bool revisit = true; // Work may have been left by an interval that closed during a copy.
        std::uint64_t next_poll = 0u;
        unsigned poll_interval = 0u;
        unsigned idle_sleep_nanoseconds = minimum_idle_sleep_nanoseconds;
        do
        {
            bool observed_work = false;
            if (threadIdx.x == 0u)
            {
                closed = mappedTransferMustLeave(wake, captured);
                visit = 1u;
                if (captured)
                {
                    const auto now = mappedTransferNanoseconds();
                    visit = 0u;
                    if (revisit || now >= next_poll)
                    {
                        // Acquire the count before the visit, so a later command always causes another one.
                        const auto count = ::cuda::atomic_ref<const std::uint64_t,
                            ::cuda::thread_scope_system>(doorbell.published).load(::cuda::memory_order_acquire);
                        if (run == MappedTransferServiceRun::CapturedWhileOutstanding &&
                            ::cuda::atomic_ref<const std::uint64_t, ::cuda::thread_scope_system>(doorbell.retired)
                                    .load(::cuda::memory_order_relaxed) == count)
                            closed = 1u;
                        visit = revisit || count != rings;
                        rings = count;
                        revisit = false;
                        poll_interval = visit ? 0u : min(maximum_poll_nanoseconds,
                            max(minimum_idle_sleep_nanoseconds, poll_interval * 2u));
                        next_poll = now + poll_interval;
                    }
                }
            }
            __syncthreads();
            if (closed)
                return;
            for (std::size_t slot = visit ? blockIdx.x : capacity; slot < capacity; slot += gridDim.x)
            {
                if (threadIdx.x == 0u)
                {
                    closed = mappedTransferMustLeave(wake, captured);
                    admitted = 0u;
                    if (!closed)
                    {
                        auto &cursor = cursors[slot];
                        unsigned expected = 0u;
                        auto lock = ::cuda::atomic_ref<std::uint32_t,
                            ::cuda::thread_scope_device>(cursor.claimed);
                        if (lock.compare_exchange_strong(expected, 1u,
                                ::cuda::memory_order_acquire, ::cuda::memory_order_relaxed))
                        {
                            const auto generation = ::cuda::atomic_ref<const std::uint64_t,
                                ::cuda::thread_scope_system>(commands[slot].generation)
                                .load(::cuda::memory_order_acquire);
                            // Never reread a completed command body: the host is
                            // allowed to publish its successor after the receipt.
                            if (generation != 0u &&
                                (cursor.generation != generation ||
                                 cursor.copied_bytes < cursor.command_bytes))
                            {
                                command = commands[slot];
                                command.generation = generation;
                                error = static_cast<unsigned>(MappedTransferProgressError::None);
                                if (command.generation_magic != (kMappedTransferProgressMagic ^ static_cast<std::uint32_t>(generation)) ||
                                    command.generation_version != (kMappedTransferProgressVersion ^ static_cast<std::uint32_t>(generation >> 32u)) ||
                                    command.source_complement != ~command.source_address ||
                                    command.destination_complement != ~command.destination_address ||
                                    command.bytes_complement != ~command.bytes)
                                    error = static_cast<unsigned>(MappedTransferProgressError::InvalidIdentity);
                                else if (!command.source_address || !command.destination_address)
                                    error = static_cast<unsigned>(MappedTransferProgressError::InvalidAddress);
                                else if (!command.bytes || command.bytes > maximum_bytes)
                                    error = static_cast<unsigned>(MappedTransferProgressError::InvalidByteCount);
                                for (unsigned word = 0u; word < kMappedTransferWorkWords; ++word)
                                    if (command.work_complements[word] != ~command.work[word])
                                        error = static_cast<unsigned>(MappedTransferProgressError::InvalidIdentity);
                                if (!error)
                                    error = static_cast<unsigned>(Payload::validationError(command));
                                if (cursor.generation != generation)
                                {
                                    cursor.generation = generation;
                                    cursor.copied_bytes = 0u;
                                    cursor.command_bytes = command.bytes;
                                    cursor.active_nanoseconds = 0u;
                                }
                                position = cursor.copied_bytes;
                                started_nanoseconds = mappedTransferNanoseconds();
                                admitted = 1u;
                            }
                            else
                                lock.store(0u, ::cuda::memory_order_release);
                        }
                        else
                            revisit = true;
                    }
                }
                __syncthreads();
                if (closed)
                    return;
                if (!admitted)
                    continue;
                observed_work = true;

                while (position < command.bytes && !error)
                {
                    // Reformatting and transport own one quantum. Neither may
                    // enqueue a future native kernel outside this admitted CTA.
                    const auto count = Payload::advance(command, position, quantum);
                    __syncthreads();
                    if (threadIdx.x == 0u)
                    {
                        position += count;
                        closed = mappedTransferMustLeave(wake, captured);
                    }
                    __syncthreads();
                    if (closed)
                        break;
                }
                // Publish all participating threads' payload stores before the
                // next claimant or host consumer can observe the byte cursor.
                __threadfence_system();
                __syncthreads();
                if (threadIdx.x == 0u)
                {
                    auto &cursor = cursors[slot];
                    cursor.active_nanoseconds += mappedTransferNanoseconds() - started_nanoseconds;
                    cursor.copied_bytes = error ? command.bytes : position;
                    if (error || position == command.bytes)
                    {
                        auto &receipt = completions[slot];
                        receipt.error = error;
                        receipt.completed_bytes = error ? 0u : command.bytes;
                        receipt.device_active_nanoseconds = cursor.active_nanoseconds;
                        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system>(
                            receipt.completed_generation)
                            .store(command.generation, ::cuda::memory_order_release);
                    }
                    ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_device>(cursor.claimed)
                        .store(0u, ::cuda::memory_order_release);
                }
                __syncthreads();
                if (closed)
                    return;
            }
            // Back off only while every inbox is empty. This bounds PCIe reads
            // of system-visible command words during long decode intervals,
            // yet returns to the minimum latency immediately after useful
            // work. Every lane observes the same admitted flag after the CTA
            // barrier, so the warp follows one uniform sleep schedule.
            if (captured)
            {
                if (observed_work)
                    idle_sleep_nanoseconds = minimum_idle_sleep_nanoseconds;
                else
                    idle_sleep_nanoseconds = min(
                        idle_sleep_nanoseconds * 2u,
                        maximum_idle_sleep_nanoseconds);
                __nanosleep(idle_sleep_nanoseconds);
            }
        } while (captured);
    }
} // namespace llaminar2

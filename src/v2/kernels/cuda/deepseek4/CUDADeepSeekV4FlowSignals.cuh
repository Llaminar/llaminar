/** @file CUDADeepSeekV4FlowSignals.cuh
 * @brief Named arrivals and self-announcing packets inside one cooperative launch.
 *
 * A grid barrier makes every block take part, so the slowest unrelated work delays the critical one. Here producers add themselves to an
 * event and consumers wait for the number they need; nobody else is involved. Small results travel as packets that carry the number of
 * their launch: the reader polls the value itself, which saves the trip for a separate flag. A wait that never ends traps.
 *
 * The counters and packets live in a bank that the participant owns, see DeepSeekV4DecodeFlow.h. Launches that share a bank are ordered by
 * their stream. Every launch must be cooperative: all its blocks are resident, so a block that waits never keeps its producer out.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace llaminar2::deepseek4::cuda::flow
{
    using decode_flow::Packet;
    using decode_flow::Signals;
    constexpr unsigned kPollLimit = 4000000u; ///< About two seconds. A shorter wait only ends early when a producer has failed.

    // The orderings that cooperative_groups uses for its grid barrier.
    __device__ __forceinline__ void addRelease(std::uint32_t *p)
    {
        [[maybe_unused]] unsigned old;
        asm volatile("atom.add.release.gpu.u32 %0,[%1],1;" : "=r"(old) : "l"(p) : "memory");
    }
    __device__ __forceinline__ unsigned loadAcquire(const std::uint32_t *p)
    {
        unsigned v;
        asm volatile("ld.acquire.gpu.u32 %0,[%1];" : "=r"(v) : "l"(p) : "memory");
        return v;
    }

    /**
     * @return Nonzero number of this launch for its packets. Read it before this block reports anything: the launch may be closed soon after.
     * The previous launch has ended before this one began, so nothing has to be acquired. An acquiring load would keep back all other first
     * requests of the kernel for one memory trip.
     */
    __device__ __forceinline__ unsigned launchTag(const Signals &s)
    {
        unsigned finished;
        asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(finished) : "l"(&s.launches.value) : "memory");
        return decode_flow::tagOf(finished);
    }

    __device__ __forceinline__ void send(Packet *to, unsigned tag, float value)
    {
        const auto packet = (static_cast<unsigned long long>(tag) << 32) | __float_as_uint(value);
        asm volatile("st.relaxed.gpu.global.u64 [%0],%1;" :: "l"(to), "l"(packet) : "memory");
    }
    __device__ __forceinline__ void sendWord(Packet *to, unsigned tag, unsigned bits) { send(to, tag, __uint_as_float(bits)); }
    /**
     * @brief Collect N packets, thread by thread. All of them are requested at once; only those that are not current are requested again.
     * Threads leave this loop one by one. Put a barrier before the next warp-wide operation, or the warp keeps running in pieces.
     */
    template <unsigned N, class Address>
    __device__ __forceinline__ void collect(float (&value)[N], unsigned tag, const Address &address)
    {
        unsigned open = (1u << N) - 1u;
        for (unsigned polls = 0; open; ++polls)
        {
            unsigned long long got[N];
#pragma unroll
            for (unsigned n = 0; n < N; ++n)
                if (open >> n & 1u) asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];" : "=l"(got[n]) : "l"(address(n)) : "memory");
#pragma unroll
            for (unsigned n = 0; n < N; ++n)
                if ((open >> n & 1u) && static_cast<unsigned>(got[n] >> 32) == tag)
                {
                    value[n] = __uint_as_float(static_cast<unsigned>(got[n]));
                    open &= ~(1u << n);
                }
            if (polls > kPollLimit) __trap();
        }
    }
    __device__ __forceinline__ unsigned collectWord(const Packet *from, unsigned tag)
    {
        float v[1];
        collect(v, tag, [&](unsigned) { return from; });
        return __float_as_uint(v[0]);
    }

    /** @brief The same number, but new to the compiler: an address computed from it is not kept in registers from an earlier use. */
    __device__ __forceinline__ unsigned again(unsigned v)
    {
        unsigned w;
        asm volatile("mov.u32 %0,%1;" : "=r"(w) : "r"(v));
        return w;
    }

    /**
     * @brief Contract on the arguments of a launch. They are the same for every block, so one block tests them, and a trap there ends the grid.
     * Tested by all blocks, the contracts of a decode grid kept every SM busy for more than a microsecond before the first request left.
     * The last block does it: in both flows it has nothing on the critical path at the start.
     * The others only tell the compiler, which relies on these values as constants.
     */
    template <class Valid>
    __device__ __forceinline__ void require(const Valid &valid)
    {
        if (again(blockIdx.x + 1u) == gridDim.x) // Opaque, or the compiler evaluates the contract everywhere and only guards the trap.
        {
            if (!valid()) __trap();
            asm volatile("" ::: "memory");
        }
        __builtin_assume(valid());
    }

    /** @brief Arrivals of one launch. Only thread zero of a block signals and polls. */
    struct Phase
    {
        Signals &signals;
        unsigned tag; ///< See launchTag(). Kept here and nowhere else: a second form of the number would occupy one more register everywhere.

        /** @return Counter of @p event in the bank of this launch. Computed for every use, or the offset of the bank would occupy that register, too. */
        __device__ __forceinline__ std::uint32_t *counter(unsigned event) const { return &signals.arrivals[again(tag) & 1u][event].value; }
        /** @brief Publish everything this block wrote. */
        __device__ __forceinline__ void arrive(unsigned event) const
        {
            __syncthreads();
            if (!threadIdx.x) addRelease(counter(event));
        }
        /**
         * @brief Count without publishing anything: the reader only learns when, and must not use data of this block. One thread.
         * An arrival would wait until all earlier stores of its thread are visible, which the critical path cannot afford.
         */
        __device__ __forceinline__ void hint(unsigned event) const
        {
            [[maybe_unused]] unsigned old;
            asm volatile("atom.add.relaxed.gpu.u32 %0,[%1],1;" : "=r"(old) : "l"(counter(event)) : "memory");
        }
        /** @brief Continue after @p count arrivals, with all their writes visible to the whole block. */
        __device__ __forceinline__ void await(unsigned event, unsigned count) const
        {
            if (!threadIdx.x)
            {
                const std::uint32_t *const arrived = counter(event);
                for (unsigned polls = 0; loadAcquire(arrived) < count; ++polls)
                    if (polls > kPollLimit) __trap();
            }
            __syncthreads();
        }
        /** @brief Wait for two independent events for the price of one: each has a polling thread of its own. */
        __device__ __forceinline__ void awaitBoth(unsigned event, unsigned count, unsigned other, unsigned otherCount) const
        {
            if (threadIdx.x < 2u)
            {
                const std::uint32_t *const arrived = counter(threadIdx.x ? other : event);
                const unsigned expected = threadIdx.x ? otherCount : count;
                for (unsigned polls = 0; loadAcquire(arrived) < expected; ++polls)
                    if (polls > kPollLimit) __trap();
            }
            __syncthreads();
        }
        /** @brief Publish one arrival from the calling thread (caller must have already __syncthreads()'d). */
        __device__ __forceinline__ void arriveLane(unsigned event) const
        {
            addRelease(counter(event));
        }
        /** @brief Close this phase from the calling thread (for parallel multi-row close across threads of one CTA). */
        __device__ __forceinline__ void closeLane() const
        {
#pragma unroll
            for (unsigned e = 0; e < Signals::kEvents; ++e) signals.arrivals[~tag & 1u][e].value = 0u;
            asm volatile("st.release.gpu.u32 [%0],%1;" :: "l"(&signals.launches.value), "r"(decode_flow::finishedAfter(tag)) : "memory");
        }
        /** @brief Prepare the next launch. One block, once every block has read the launch number and will not signal in the other bank. */
        __device__ __forceinline__ void close() const
        {
            if (threadIdx.x) return;
            closeLane();
        }
    };
}

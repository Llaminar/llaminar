/**
 * @file ROCmResidentTeam.cuh
 * @brief Barrier domain made only of work groups that are actually running.
 *
 * Every group registers when it starts. The team is sealed as soon as the
 * whole wanted team is present, or once no further group has started for a short
 * quiet period. Sealed members split the work by (rank, size) and meet at
 * barriers; a group that starts later finds the seal and leaves at once.
 * Nobody waits for a group that is not resident, so a partly placed grid
 * finishes with fewer members instead of hanging.
 *
 * Work must be split by rank and size only. Results may not depend on the
 * team size: every output cell needs exactly one owner and a fixed order of
 * operations.
 */
#pragma once

#include "ROCmResidentTeam.h"
#include "kernels/common/NativeCooperativeKernel.cuh"

#include <hip/hip_runtime.h>

namespace llaminar2::rocm
{
    /** @brief Member view of a sealed team. A late group has size zero and may only leave(). */
    struct ResidentTeam
    {
        static constexpr std::uint32_t kSealed = 0x80000000u;
        static constexpr unsigned kQuietTicks = 2000u; ///< 20 us of the 100 MHz real-time counter.

        ResidentTeamState *state;
        unsigned rank;
        unsigned size;

        /**
         * @brief Register this group and wait only for groups that keep arriving.
         * @param state Zeroed state, ordered by the launching stream.
         * @param scratch Two shared words, reusable after return.
         * @param wanted Largest useful team for the live work, equal in all groups. Groups beyond it
         *        do not register: they get size zero and may only leave().
         */
        [[nodiscard]] static __device__ __forceinline__ ResidentTeam join(ResidentTeamState *state, unsigned (&scratch)[2],
            unsigned wanted = ~0u)
        {
            const unsigned expected = min(wanted, static_cast<unsigned>(gridDim.x));
            if (blockIdx.x >= expected) return {state, 0u, 0u};
            if (threadIdx.x == 0u)
            {
                const unsigned ticket = atomicAdd(&state->arrived, 1u);
                unsigned members = 0u;
                if (!(ticket & kSealed))
                {
                    const auto seal = [&] {
                        const unsigned present = atomicOr(&state->arrived, kSealed);
                        if (!(present & kSealed)) store(&state->size, present);
                    };
                    if (ticket + 1u == expected) seal();
                    else if (!ticket)
                    {
                        unsigned seen = 1u;
                        auto since = wall_clock64();
                        for (;;)
                        {
                            const unsigned now = load(&state->arrived);
                            if (now & kSealed) break;
                            const auto clock = wall_clock64();
                            if (now != seen)
                            {
                                seen = now;
                                since = clock;
                            }
                            else if (clock - since > kQuietTicks)
                            {
                                seal();
                                break;
                            }
                        }
                    }
                    while (!(members = load(&state->size))) __builtin_amdgcn_s_sleep(1);
                }
                scratch[0] = ticket;
                scratch[1] = members;
            }
            __syncthreads();
            const ResidentTeam team{state, scratch[0], scratch[1]};
            __syncthreads();
            refreshScalarCache();
            return team;
        }

        /** @brief Make every member's earlier writes visible to every member's later reads. */
        __device__ __forceinline__ void sync() const
        {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __syncthreads();
            if (threadIdx.x == 0u)
            {
                const unsigned epoch = load(&state->epoch);
                if (atomicAdd(&state->joined, 1u) + 1u == size)
                {
                    store(&state->joined, 0u);
                    store(&state->epoch, epoch + 1u);
                }
                else
                    while (load(&state->epoch) == epoch) __builtin_amdgcn_s_sleep(1);
            }
            __syncthreads();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            refreshScalarCache();
        }

        /** @brief Every group of the grid ends here exactly once; the last one re-arms the state. */
        __device__ __forceinline__ void leave() const
        {
            __syncthreads();
            if (threadIdx.x == 0u && atomicAdd(&state->left, 1u) + 1u == gridDim.x)
            {
                store(&state->arrived, 0u);
                store(&state->size, 0u);
                store(&state->joined, 0u);
                store(&state->epoch, 0u);
                store(&state->left, 0u);
            }
        }

    private:
        /** @brief An acquire fence covers vector loads only; tiles read activations through the scalar cache. */
        static __device__ __forceinline__ void refreshScalarCache()
        {
#if defined(__HIP_DEVICE_COMPILE__)
            __asm__ volatile("s_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
#endif
        }
        static __device__ __forceinline__ unsigned load(const std::uint32_t *word)
        { return __hip_atomic_load(word, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT); }
        static __device__ __forceinline__ void store(std::uint32_t *word, std::uint32_t value)
        { __hip_atomic_store(word, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT); }
    };

    /** @brief Same cold residency admission as a cooperative program, submitted as an ordinary grid. */
    struct ResidentTeamBoundary
    {
        [[nodiscard]] static NativeCooperativeKernelAdmission prepare(DeviceId device, const void *function,
            unsigned threads, std::uint64_t generation,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none(), std::size_t dynamicShared = 0u)
        {
            return NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(device, function, threads, dynamicShared,
                generation, NativeResidentLaunchPolicy::Ordinary, reserve);
        }

        static void launch(const NativeCooperativeKernelAdmission &admission, void **parameters, unsigned grid,
            void *stream, std::uint64_t generation)
        {
            const auto native = static_cast<hipStream_t>(stream);
            if (admission.policy() != NativeResidentLaunchPolicy::Ordinary || !native || native == hipStreamLegacy ||
                native == hipStreamPerThread || !parameters || !grid || grid > admission.maximumGrid())
                throw std::invalid_argument("Resident team launch has an invalid stream, arguments or grid");
            if (generation != admission.generation()) throw std::logic_error("Resident team launch generation changed");
            const auto status = hipLaunchKernel(admission.function(), dim3(grid), dim3(admission.threads()), parameters,
                admission.dynamicSharedBytes(), native);
            if (status != hipSuccess)
                throw std::runtime_error(std::string("Resident team launch: ") + hipGetErrorString(status));
        }
    };
} // namespace llaminar2::rocm

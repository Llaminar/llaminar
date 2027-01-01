/**
 * @file CUDADeepSeekV41GridClock.cuh
 * @brief The clock of a timed decode grid. Without timing it is empty, and the grid has the code of a build without it.
 */
#pragma once

#include "CUDADeepSeekV41Common.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
/** @brief One thread of the grid adds the time since its last reading to a word of the record. */
template <bool Timed> struct GridClock
{
    const GridTimes &times;
    __device__ __forceinline__ static std::uint64_t now()
    {
        std::uint64_t value;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value)); // Nanoseconds.
        return value;
    }
    __device__ __forceinline__ static bool keeper() { return blockIdx.x == 0 && threadIdx.x == 0; }
    /** @brief First instruction of the grid. */
    __device__ __forceinline__ void begin() const
    {
        if constexpr (Timed)
            if (keeper())
            {
                volatile std::uint64_t *const record = times.record;
                const std::uint64_t at = now(), before = *static_cast<const volatile std::uint64_t *>(times.before + GridTimes::kLast);
                // Both copies of the decode graph, and a prompt between two steps, leave an older end or none.
                if (before && at > before && at - before < 50'000'000u) record[GridTimes::kBetween] += at - before;
                record[GridTimes::kLast] = at;
                record[GridTimes::kForwards] += 1;
            }
    }
    /** @brief The time since the last reading belongs to @p word. */
    __device__ __forceinline__ void lap(int word) const
    {
        if constexpr (Timed)
            if (keeper())
            {
                volatile std::uint64_t *const record = times.record;
                const std::uint64_t at = now();
                record[word] += at - record[GridTimes::kLast];
                record[GridTimes::kLast] = at;
            }
    }
    __device__ __forceinline__ void lapWave(int wave) const { lap(GridTimes::kWaves + wave); }
};
} // namespace llaminar2::deepseek41::cuda_grid

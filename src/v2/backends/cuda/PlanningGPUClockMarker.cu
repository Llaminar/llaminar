/**
 * @file PlanningGPUClockMarker.cu
 * @brief One-thread captured CUDA wall-clock stamp without native timing-event scheduling.
 * The original worker selects the device and owns the exact stream and PMA slot.
 */
#include "backends/PlanningGPUClockMarker.h"
#include <cuda_runtime.h>
namespace llaminar2
{
    namespace
    {
        /**
         * @brief Publish one consistent device-wide constant nanosecond clock tick.
         *
         * On Ampere mobile GPUs (e.g. RTX 3080 Laptop, sm_86), a single unsynchronized
         * `CS2R R, SR_GLOBALTIMERLO` read can transiently return a corrupted upper
         * 32-bit word (observed as 0x12492492/0x12492493 while the low 27 bits keep
         * advancing). Cross-check two `mov.u64 %globaltimer` reads against an
         * independent `mov.u32 %globaltimer_hi` read (`S2UR` + `DEPBAR`) and, for
         * window-stop markers, causal monotonicity against the same-stream start slot.
         * Exhausting the bounded budget writes the raw observed tick so callers still
         * fail closed rather than masking a broken clock.
         */
        __global__ void planningClockMarker(
            std::uint64_t *destination,
            const std::uint64_t *causal_predecessor)
        {
            const std::uint64_t minimum_tick =
                causal_predecessor != nullptr ? *causal_predecessor : 0u;
            std::uint64_t last_tick = 0u;
#pragma unroll 1
            for (int attempt = 0; attempt < kPlanningClockMaxReadAttempts; ++attempt)
            {
                std::uint64_t first_tick = 0u;
                std::uint32_t middle_hi = 0u;
                std::uint64_t second_tick = 0u;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(first_tick));
                asm volatile("mov.u32 %0, %%globaltimer_hi;" : "=r"(middle_hi));
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(second_tick));
                last_tick = second_tick;
                if (isConsistentPlanningClockRead(
                        first_tick, middle_hi, second_tick, minimum_tick))
                {
                    *destination = second_tick;
                    return;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(64u);
#endif
            }
            *destination = last_tick;
        }
    }
    bool prepareCUDAPlanningClock()
    {
        // Function resolution is setup work. Native module/context ownership
        // remains the cache authority; no process-global ready flag survives reset.
        cudaFuncAttributes attributes{};
        return cudaFuncGetAttributes(&attributes, reinterpret_cast<const void *>(planningClockMarker)) == cudaSuccess;
    }

    bool recordCUDAPlanningClock(
        std::uint64_t *destination,
        void *stream,
        const std::uint64_t *causal_predecessor)
    {
        if (!destination || !stream) return false;
        planningClockMarker<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
            destination, causal_predecessor);
        return cudaGetLastError() == cudaSuccess;
    }
}

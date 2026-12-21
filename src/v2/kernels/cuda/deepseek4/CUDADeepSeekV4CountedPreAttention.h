/** @file CUDADeepSeekV4CountedPreAttention.h
 * @brief Cooperative counted ingress through local projection, before the TP reduction.
 */
#pragma once
#include "config/DeepSeekV4RoutedPrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4IndexQueryImage.h"

namespace llaminar2::deepseek4::cuda::pre_attention
{
    /** @brief The residual and Wo partial have distinct physical lifetimes.
     * A grouped terminal still reads a compact residual, but returns an FP32
     * partial. Neither shortlist presence nor query layout identifies that edge.
     */
    enum class Ingress : std::uint8_t { Exact, GroupedInterior, GroupedTerminal, Original, HopperGeneral };

    // Retired ingress, sparse and output rings overlap. Reserve the largest, not their sum.
    inline constexpr unsigned kDynamicBytes = 110u * 1024u;
    /** @brief RDC can place the dynamic bank between 1 KiB boundaries. */
    inline constexpr unsigned kGeneralDynamicBytes = kDynamicBytes + 1023u;
    /** @return The device-linked, single-CTA-per-SM original-weight projection member. */
    const void *prepareGeneralJoined(CompressedAccess access);

#if defined(__CUDACC__)
    // Re-read immutable launch coordinates at consumption instead of holding them across
    // the grid joins. Extending those lifetimes into WGMMA loops spills at two CTAs/SM.
    /** @return This lane's linear thread index in the one-dimensional CTA. */
    __device__ __forceinline__ unsigned thread()
    {
        unsigned x;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(x));
        return x;
    }
    /** @return Ordinal of this resident CTA. */
    __device__ __forceinline__ unsigned block()
    {
        unsigned x;
        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(x));
        return x;
    }
    /** @return Grid stride for the entire cooperative launch. */
    __device__ __forceinline__ unsigned stride()
    {
        unsigned x;
        asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(x));
        return x;
    }
#endif
    /** @return The window, exhaustive or indexed entry after cold resource validation on the owning device. */
    const void *prepareJoined(CompressedAccess access, SparseQueryImage image, CountedRoutedArithmetic family);
}

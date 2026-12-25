/** @file CUDADeepSeekV4CountedPreAttention.h
 * @brief Cooperative counted ingress through local projection, before the TP reduction.
 */
#pragma once
#include "config/DeepSeekV4RoutedPrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4IndexQueryImage.h"

namespace llaminar2::deepseek4::cuda::post_attention { enum class PrefillOutputStripeReader : std::uint8_t; }

namespace llaminar2::deepseek4::cuda::pre_attention
{
    /** @brief The residual and Wo partial have distinct physical lifetimes.
     * A grouped terminal still reads a compact residual, but returns an FP32
     * partial. Neither shortlist presence nor query layout identifies that edge.
     */
    enum class Ingress : std::uint8_t
    {
        Exact, GroupedInterior, GroupedTerminal, Original, HopperGeneral, HopperVariable,
        HopperNativeHot, HopperNativeGeneral, HopperNativeGrouped ///< FP32 attention followed by original Wo-A/B readers.
    };

    /** @return True for the Hopper grids that retain the FP32 attention edge. */
    constexpr bool hopperNativeWo(Ingress ingress) noexcept
    {
        return ingress == Ingress::HopperNativeHot || ingress == Ingress::HopperNativeGeneral ||
            ingress == Ingress::HopperNativeGrouped;
    }

    /** @return Whether the projection sees the original FP32 attention, not a split operand. */
    constexpr bool originalWo(Ingress ingress) noexcept
    { return ingress == Ingress::Original || hopperNativeWo(ingress); }

    // Retired ingress, sparse and output rings overlap. Reserve the largest, not their sum.
    inline constexpr unsigned kDynamicBytes = 110u * 1024u;
    /** @brief RDC can place the dynamic bank between 1 KiB boundaries. */
    inline constexpr unsigned kGeneralDynamicBytes = kDynamicBytes + 1023u;
    /** @return The device-linked, single-CTA-per-SM original-weight projection member. */
    const void *prepareGeneralJoined(CompressedAccess access, Ingress contract);
    /** @return The device-linked grid selected by the original low-rank stripe reader. */
    const void *prepareNativeWoJoined(CompressedAccess access, Ingress member, post_attention::PrefillOutputStripeReader reader);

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

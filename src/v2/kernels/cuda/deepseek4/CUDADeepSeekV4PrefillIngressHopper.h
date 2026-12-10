/**
 * @file CUDADeepSeekV4PrefillIngressHopper.h
 * @brief Host interface to the sm_90a counted ingress work node.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4PrefillIngressWorkspace.h"
#include <cuda.h>
#include <cstdint>
#include <span>

namespace llaminar2::deepseek4::cuda::ingress
{
    struct PrefillIngressArgs;

    /** @brief Stable descriptor image, bound once at admission and copied as an immutable graph argument. */
    struct HopperIngressMaps
    {
        std::uint16_t *activation = nullptr, *mixerWeights = nullptr;
        CUtensorMap a[3]{};
        CUtensorMap mixer{};
        struct Weight
        {
            CUtensorMap narrow{}, wide{};
            bool mapped = false;
        } normalized[7], query[2];
    };

    // The wide ring owns peak CTA storage; narrower rings and the HC,
    // head and compressor scratch overlay it at their existing joins.
    inline constexpr unsigned kIngressWideTileN = 256, kIngressWideRingSlots = 2;
    inline constexpr unsigned kHopperIngressDynamicShared =
        kIngressWideRingSlots * (kIngressTileRows + kIngressWideTileN) * kIngressTileK * sizeof(std::uint16_t);

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    /** @brief Bind original immutable operands and the retained PMA plane storage before native capture. */
    HopperIngressMaps bindHopperIngressMaps(const PrefillIngressArgs &a, std::span<std::uint16_t> bank);
    /** @brief The sm_90a handle; common native admission opts it into the exact dynamic shared envelope. */
    const void *hopperIngressEntry();
#endif
}

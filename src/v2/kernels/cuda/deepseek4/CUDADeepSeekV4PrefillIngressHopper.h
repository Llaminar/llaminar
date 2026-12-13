/**
 * @file CUDADeepSeekV4PrefillIngressHopper.h
 * @brief Host interface to the sm_90a counted ingress work node.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4PrefillIngressWorkspace.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedResidentBK64.cuh"
#include <cuda.h>
#include <cstdint>
#include <span>

namespace llaminar2::deepseek4::cuda::ingress
{
    struct PrefillIngressArgs;
    enum class IngressMember : std::uint8_t;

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
        CUtensorMap pairedQuery[2]{}; ///< N128 weight panel shared by two adjacent row tiles.
    };

    /** @brief The cold member borrows IQ tables from the primary CUDA image. */
    struct HopperGeneralIngressOperands
    {
        HopperIngressMaps maps;
        ::llaminar2::cuda::prefill::BorrowedResidentBK64IQ iq;
        ::llaminar2::cuda::prefill::ResidentDenseK32Bank hcK32; ///< Exclusive during the packed HC cut.
    };

    // The wide ring owns peak CTA storage; narrower rings and the HC,
    // head and compressor scratch overlay it at their existing joins.
    inline constexpr unsigned kIngressWideTileN = 256, kIngressWideRingSlots = 2;

    /** @brief Pair only full row tiles in the wide BF16 query wave; work count is unchanged. */
    __host__ __device__ constexpr bool pairedQueryGeometry(unsigned rows, unsigned columns, unsigned reduction)
    {
        return rows > 512u && rows % 128u == 0 && columns > 1024u && columns % 256u == 0 &&
            reduction != 0 && reduction % 128u == 0;
    }
    inline constexpr unsigned kHopperIngressDynamicShared =
        kIngressWideRingSlots * (kIngressTileRows + kIngressWideTileN) * kIngressTileK * sizeof(std::uint16_t);
    // The device linker can drop extern-shared alignment in the RDC member.
    // Reserve room to align its actual physical start, not its ELF section.
    inline constexpr unsigned kHopperIngressSharedAlignment = 1024u;
    inline constexpr unsigned kHopperGeneralIngressDynamicShared =
        kHopperIngressDynamicShared + kHopperIngressSharedAlignment - 1u;
#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr unsigned hopperIngressSharedPadding(unsigned start)
    {
        return (0u - start) & (kHopperIngressSharedAlignment - 1u);
    }

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    /** @brief Bind original immutable operands and the retained PMA plane storage before native capture. */
    HopperIngressMaps bindHopperIngressMaps(const PrefillIngressArgs &a, std::span<std::uint16_t> bank);
    /** @brief The sm_90a handle; common native admission opts it into the exact dynamic shared envelope. */
    const void *hopperIngressEntry(IngressMember member);
    /** @brief Internal host handle from the separately linked sm_90a general image. */
    const void *hopperIngressGeneralEntry();
#endif
}

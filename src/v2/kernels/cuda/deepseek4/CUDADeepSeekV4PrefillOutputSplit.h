/**
 * @file CUDADeepSeekV4PrefillOutputSplit.h
 * @brief Immutable Hopper-only counted Wo program ABI (no private allocations).
 */
#pragma once

#include "collective/PeerPushBank.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4PrefillOutputWorkspace.h"
#include "kernels/deepseek4/DeepSeekV4FusedWoAOperandLayout.h"
#include <cuda.h>
#include <cstdint>

namespace llaminar2::deepseek4::cuda::split_output
{
    /** @brief Two serial projections over the same exactly admitted split bank.
     * Each role borrows its original FP32 values and native BF16 weights. */
    struct Matrix
    {
        const float *input;
        const std::uint16_t *weights;
        float *output;
        unsigned groups, columns, reduction;
    };
    struct Arguments
    {
        DeviceRowRange rows;
        RawStoreArgs raw;
        Matrix stripe, full;
        std::uint16_t *planes;
        bool bf16Sum = false; ///< publish the Wo-b partial as compact BF16 in the leading half of its bank.
        PeerPushBankBinding sum{}; ///< Active: the tiles also go to the peer, whose next kernel adds them. Requires bf16Sum.
    };

    /** @brief Complete local fused output operands from the exact original retained owners. */
    struct FusedWoOutputCut
    {
        Arguments projection;
        FusedWoAOperandLayout stripeLayout;
        std::uint16_t *stripeActivation;
    };

    /** @brief Map encodings and operand addresses are sealed before recording.
     * Passed by value in the captured node, never rebuilt against live rows. */
    struct Maps
    {
        CUtensorMap a, b, pairedWeight;
        bool pairedWeightBound; ///< N128 descriptor encoded before capture for an admitted fused projection.
        bool mappedWeight; ///< Tight BF16 strides that cannot encode a TMA map use the same MMA via scalar staging.
    };
    struct Descriptors
    {
        Maps stripe, full;
        CUtensorMap decodedKeys; ///< [records][512] BF16 image in SW128 boxes of 64 keys by 64 dims; only the transposed reader has one.
    };

    // One A tile and one B tile per arriving slot. Raw retirement uses
    // this same bank before the ring is initialized.
    constexpr unsigned kRingSlots = 2;
    constexpr unsigned kDynamicShared = kRingSlots * kSplitOutputReduction *
        (kSplitOutputRows + kSplitOutputColumns) * sizeof(std::uint16_t);
    // Quote the raw bank plus one worst-case address correction, not a second ring.
    inline constexpr unsigned kCountedWoSharedAlignment = 1024;
    inline constexpr unsigned kCountedWoDynamicShared = kDynamicShared + kCountedWoSharedAlignment - 1;

    /** @return A 3D [K,row,group] activation map and 2D weight maps per role.
     * The caller authenticates all backing before binding, outside capture. */
    [[nodiscard]] Descriptors bindDescriptors(const Arguments &a);

    /** @brief Bind Wo-a to the already-published fused attention plane;
     * Wo-b still uses the original serial split bank after sparse retirement.
     * @param decodedKeys Operand image of the transposed sparse reader, or null for every other member.
     * @param records Physical 1,024-byte records of that image. */
    [[nodiscard]] Descriptors bindFusedDescriptors(const Arguments &a, const std::uint16_t *stripeActivation,
        const std::uint16_t *decodedKeys, unsigned records);

    /** @return Exact sm_90a entry with opt-in dynamic shared enabled. */
    [[nodiscard]] const void *prepareEntry();
}

/**
 * @file DeviceCohortRouteFold.h
 * @brief Two distinct rounding boundaries for a mixed intermediate-shard cohort.
 *
 * Only the first operation is a collective: reduce one raw slot in participant
 * order, inserting the local fragment at its original ordinal. CPU service
 * slots are already complete and never participate in that reduction. The
 * consumer, not the transport, weights each completed GPU slot exactly once
 * and adds slots in router order starting with positive zero.
 */
#pragma once

#include "kernels/common/DeviceFP32NumericalContract.h"
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_COHORT_INLINE __device__ __forceinline__
#else
#define LLAMINAR_COHORT_INLINE inline
#endif

namespace llaminar2::device_cohort_route_fold
{
    /** @brief Peer descriptors exclude the root and are sorted by participant.
     * @param read Load the original FP32 operand from the admitted transport.
     * Do not seed this reduction with zero: a single negative zero is significant.
     */
    template<class Peer, class Read>
    LLAMINAR_COHORT_INLINE float reduceSlot(float local, int root, const Peer *peers,
        std::uint32_t count, Read read) noexcept
    {
        bool inserted = false;
        float value = local;
        for (std::uint32_t p = 0; p < count; ++p)
        {
            if (!inserted && root < peers[p].producer_participant)
            {
                if (p) value = device_fp32_contract::add(value, local);
                inserted = true;
            }
            const float partial = read(peers[p]);
            value = (p || inserted) ? device_fp32_contract::add(value, partial) : partial;
        }
        return inserted || !count ? value : device_fp32_contract::add(value, local);
    }

    /** @brief Fold a single hidden column using the final device assignment ledger.
     * @param first Original row's first slot (not a compact CPU packet index).
     * @param read Returns the raw GPU sum or the preweighted external value.
     * A negative assignment must not access the route weight or any GPU peer.
     */
    template<class Read>
    LLAMINAR_COHORT_INLINE float fold(std::uint32_t first, std::uint32_t topK,
        const std::int32_t *participants, const float *weights, Read read) noexcept
    {
        float result = 0.0f;
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll 1
#endif
        for (std::uint32_t k = 0; k < topK; ++k)
        {
            const auto slot = first + k;
            const bool local = participants[slot] >= 0;
            float value = read(slot, local);
            if (local) value = device_fp32_contract::multiply(value, weights[slot]);
            result = device_fp32_contract::add(result, value);
        }
        return result;
    }
}

#undef LLAMINAR_COHORT_INLINE

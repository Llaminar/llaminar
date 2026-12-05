/**
 * @file CUDAResidentOwnerGrouping.cuh
 * @brief Linkable resident grouping of original whole expert routes for one CUDA participant.
 *
 * Every member is borrowed from the original runtime or its admitted arena.
 * The device acquires the original execution bank, not a copied participant
 * map. Group offsets and route positions remain in original stable order.
 */
#pragma once

#include "execution/moe/MoEGroupedPlanDemand.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include <cuda_runtime.h>

namespace llaminar2
{
    struct DeviceMoELayerRuntime;

    namespace cuda::moe
    {
        /** @brief Original device runtime ownership, never inferred from descriptor presence. */
        enum class ResidentWholeExpertOwnership : unsigned char
        {
            FullyReplicated,
            AcquiredRuntimeOwner,
            AcquiredRuntimeOwnerWithHostedMembers, ///< Original nonlocal experts may have no homogeneous GPU owner.
            LocalIntermediateShard, ///< Original closed family authenticates the participant's source-native F interval.
        };

        /** @brief Original route planes, device placement authority and exact physical descriptor writes. */
        struct ResidentOwnerGrouping
        {
            DeviceMoELayerRuntime *runtime;
            const float *ids;
            const float *weights;
            int *originalToGrouped;
            const int *counts, *offsets, *slots; ///< Exact original runtime-owned grouping publications.
            const float *groupedWeights;        ///< The sole original grouped weight plane.
            void *gate, *up, *down; ///< Cold checked typed spans at the original runtime descriptor stride.
            DeviceMoEWeightFormat format; ///< Original descriptor ABI, used by the shared publisher.
            int experts, topK;
            ResidentWholeExpertOwnership ownership;
            MoEGroupedPlanDemand demand; ///< Original ordinary-prefill counter publication or None.
        };

        /**
         * @brief Stage the original live route binding and clear its expert counts.
         * @param a Original router/runtime/descriptor owners and admitted dimensions.
         * @param rows Exact active prefix after the router join.
         * @pre All lanes of uniform 256-thread CTAs in one cooperative parent participate.
         * @post Every warp of the calling CTA is reconverged, so aligned barriers may follow.
         */
        __device__ void resetResidentOwnerCounts(const ResidentOwnerGrouping &a, unsigned rows);

        /**
         * @brief Publish each live route and count its local expert demand.
         * @param a Same binding used to clear counts, with the original captured runtime.
         * @param rows Same exact active prefix.
         * @pre Counts have globally joined; runtime execution-bank ownership is unchanged.
         * @post Every warp of the calling CTA is reconverged, so aligned barriers may follow.
         */
        __device__ void countResidentOwnerRoutes(const ResidentOwnerGrouping &a, unsigned rows);

        /**
         * @brief Publish original descriptors consumed by one positive-count expert.
         * @param a Same owner binding and planner-provided descriptor destinations.
         * @param expert Logical expert assigned to the caller.
         * @pre Counts have globally joined. One lane of the owning CTA calls this.
         */
        __device__ void publishResidentOwnerDescriptors(const ResidentOwnerGrouping &a, unsigned expert);
    }
}

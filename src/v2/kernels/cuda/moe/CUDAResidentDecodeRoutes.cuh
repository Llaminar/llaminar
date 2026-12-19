/**
 * @file CUDAResidentDecodeRoutes.cuh
 * @brief Device-local decode route planning for a resident whole-expert CUDA region.
 *
 * Selected model routes already exist in the original FP32 router planes.
 * The device acquires its original placement bank and publishes the usual
 * local-only exact IDs and weighted routes into its runtime. The resident view
 * borrows only those live slots; it does not allocate another descriptor bank.
 */
#pragma once

#include "execution/config/RoutedExpertPolicy.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace llaminar2
{
    struct DeviceMoELayerRuntime;

    namespace cuda::moe
    {
        /** @brief Exact consumer policy declared independently of the current expert owners. */
        enum class ResidentDecodePeer : std::uint8_t { DeviceOnly, ColocatedCPU, MappedShard };
        /** @brief Original placement and FP32 selected top-k owner for one exact ordinary decode row. */
        struct ResidentDecodeRoutes
        {
            DeviceMoELayerRuntime *runtime;
            const float *ids, *weights;
            int experts, topK;
            RoutedExpertRowExecutionPolicy ownership;
            ResidentDecodePeer peer;
            bool publishHistogram;
            DeviceMoEWeightFormat expectedFormat = DeviceMoEWeightFormat::NativeQuantised; ///< Cold-proven original projection family.
        };

        namespace detail
        {
            /**
             * @brief Lane-only body of publishResidentDecodeRoutePlan; may return a diverged warp.
             * @param routes Original selected slot and acquired placement binding.
             * @warning Only the force-inlined parent wrapper may call this relocatable ABI.
             */
            __device__ void publishResidentDecodeRoutePlanLanes(const ResidentDecodeRoutes &routes);
        }

        /**
         * @brief Publish the ordinary decode local ID/weight and assignment banks.
         * @param routes Original selected IDs, probabilities and request-pinned placement table.
         * @pre The scored route planes are complete. Exactly one CTA calls this role uniformly.
         * @details The parent joins this publication before any sibling CTA reads the local ledger.
         * A CPU-owned slot is left inactive only in the explicitly declared colocated service role.
         * @post Every warp of the calling CTA is reconverged, so aligned barriers may follow.
         */
        __device__ __forceinline__ void publishResidentDecodeRoutePlan(const ResidentDecodeRoutes &routes)
        {
            detail::publishResidentDecodeRoutePlanLanes(routes);
            // Only the publishing CTA enters this transaction; every lane joins here.
            // Keep the warp join outside the relocatable frame: SM8x spills
            // when the externally linked function owns both the work and join.
            __syncwarp();
        }

        /**
         * @brief Borrow the original runtime's joined local-only top-k ID plane.
         * @param routes The immutable admission of the live decode route program.
         * @return Existing slot IDs, with a negative sentinel for every nonlocal owner.
         */
        __device__ const int *residentDecodeLocalSlotIds(const ResidentDecodeRoutes &routes);

        /**
         * @brief Form a mask of actual local routes in original slot order.
         * @param routes The already joined route plan.
         * @return Mask of local slots in the exact top-k extent.
         * @pre Call with an active whole warp after the resident plan join.
         */
        __device__ __forceinline__ unsigned residentDecodeLocalSlots(const ResidentDecodeRoutes &routes)
        {
            const auto *ids = residentDecodeLocalSlotIds(routes);
            const auto lane = static_cast<int>(threadIdx.x & 31u);
            // The parent owns reconvergence at the warp ballot. The linked
            // helper only resolves the original runtime plane.
            return __ballot_sync(0xffffffffu, lane < routes.topK && ids[lane] >= 0);
        }

        /** @brief Existing ordered expert projection coordinate; no mutable table is copied. */
        enum class ResidentDecodeProjection : std::uint8_t { Gate, Up, Down };

        /**
         * @brief Borrow an exact native projection descriptor from the acquired bank.
         * @param routes The same original runtime and phase authority.
         * @param slot Original top-k slot already proven live and locally owned.
         * @param projection Original prepared descriptor role, not a physical replica.
         * @return Stable native device pointer valid through this parent's epoch retirement.
         */
        __device__ const DeviceNativeQuantisedMatrixDesc *residentDecodeLocalProjection(
            const ResidentDecodeRoutes &routes, int slot, ResidentDecodeProjection projection);

        /**
         * @brief Borrow an original floating projection; do not materialize a second live descriptor table.
         * @param routes Original whole-expert runtime and its sealed floating format.
         * @param slot Live local original router coordinate, after route publication.
         * @param projection Gate, Up or Down view in the acquired placement generation.
         * @return Stable typed floating descriptor, valid until the parent retires the epoch.
         */
        __device__ const DeviceMoEFloatingMatrixDesc *residentDecodeLocalFloatingProjection(
            const ResidentDecodeRoutes &routes, int slot, ResidentDecodeProjection projection);
    }
}

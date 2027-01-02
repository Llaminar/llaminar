/**
 * @file CUDAMoEOverlayActivationPacketKernels.h
 * @brief Explicit-stream CUDA bridge for node-local ExpertOverlay packets.
 */

#pragma once

#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"
#include "transfer/TransferEngine.h"

#include <span>

namespace llaminar2::cuda_moe_packet
{
    /** @brief Original one-row packet with its registered, conditionally copied payload. */
    struct ResidentMappedDispatch
    {
        MoEOverlayActivationSingleRowDispatchPackLaunch launch;
        DeviceToMappedHostCopy copy;
    };

    /**
     * @brief Admit the original lane's native metadata warp before capture.
     * @param device_ordinal Exact prepared CUDA device.
     * @return Whether the exact device admits the compiled warp launch.
     */
    bool prepareResidentDispatchPacket(int device_ordinal);

    /**
     * @brief Record independent packet lanes on the current retained frontier.
     * @param lanes Prevalidated topology-ordered native packet bindings.
     * @param device_ordinal Exact CUDA device admitted for the program.
     * @param stream Original non-default stream recording the complete parent.
     * @return Whether every lease is recorded and the current frontier joins them.
     */
    bool recordResidentDispatchPackets(std::span<const ResidentMappedDispatch> lanes,
        int device_ordinal, void* stream);

}

namespace llaminar2 { struct MoEOverlayHostedDispatchPackLaunch; }

extern "C"
{
    /**
     * @brief Record exactly the original hosted ticket's live outbound work.
     * @param launch Capture-bound ticket, placement and bounded scratch.
     * @param device_ordinal Exact GPU owning the prepared epochs and stream.
     * @param stream Explicit original publisher's native stream.
     * @return False for an invalid binding or rejected native submission. A bulk caller
     *         publishes the original timeline after the entire ordered range.
     */
    bool cudaMoEOverlayPackHostedDispatchTicket(
        const llaminar2::MoEOverlayHostedDispatchPackLaunch *launch,
        int device_ordinal, void *stream);

    /** @brief Enqueue deterministic continuation dispatch compaction. */
    bool cudaMoEOverlayActivationPackDispatch(
        const llaminar2::MoEOverlayActivationDispatchPackLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue follower descriptor validation and CSR expansion. */
    bool cudaMoEOverlayActivationConsumeDispatch(
        const llaminar2::MoEOverlayActivationDispatchConsumeLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue follower compact return publication. */
    bool cudaMoEOverlayActivationPackReturn(
        const llaminar2::MoEOverlayActivationReturnPackLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue continuation validation and ordered FP32 accumulation. */
    bool cudaMoEOverlayActivationConsumeReturn(
        const llaminar2::MoEOverlayActivationReturnConsumeLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Acquire and materialize one colocated CPU canonical ticket. */
    bool cudaMoEOverlayConsumeCanonicalRouteTicket(
        const llaminar2::MoEOverlayCanonicalRouteTicketConsumeLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue one fused one-row dispatch and system publication. */
    bool cudaMoEOverlayActivationPackSingleRowDispatch(
        const llaminar2::MoEOverlayActivationSingleRowDispatchPackLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue one fused one-row dispatch acquire and materialization. */
    bool cudaMoEOverlayActivationConsumeSingleRowDispatch(
        const llaminar2::MoEOverlayActivationSingleRowDispatchConsumeLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue one fused one-row return and system publication. */
    bool cudaMoEOverlayActivationPackSingleRowReturn(
        const llaminar2::MoEOverlayActivationSingleRowReturnPackLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue one fused one-row return acquire and ordered fold. */
    bool cudaMoEOverlayActivationConsumeSingleRowReturn(
        const llaminar2::MoEOverlayActivationSingleRowReturnConsumeLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue one block per topology-declared one-row dispatch lane. */
    bool cudaMoEOverlayActivationPackSingleRowDispatchBatch(
        const llaminar2::MoEOverlayActivationSingleRowDispatchBatchLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue parallel return acquisition and canonical ordered fold. */
    bool cudaMoEOverlayActivationConsumeSingleRowReturnBatch(
        const llaminar2::MoEOverlayActivationSingleRowReturnBatchLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue topology-parallel multi-row validation and one ordered fold. */
    bool cudaMoEOverlayActivationConsumeMultiRowReturnBatch(
        const llaminar2::MoEOverlayActivationMultiRowReturnBatchLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Publish only runtime-assigned canonical routes to one mapped peer lane.
     * A device-counted launch records two kernels and needs an active CUDAGraphCapture: a control that
     * awaits the prior epoch and sizes the grid, and a cooperative payload that releases the new epoch. */
    bool cudaMoEOverlayPublishNodeLocalCanonicalRoutes(
        const llaminar2::MoENodeLocalRoutePublishLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Wait for every peer publication before root-side payload DMA. */
    bool cudaMoEOverlayAcquireNodeLocalCanonicalRoutes(
        const llaminar2::MoENodeLocalRouteConsumeLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Pull only peer-owned mapped rows into stable root-device scratch. */
    bool cudaMoEOverlayStageNodeLocalCanonicalRoutes(
        const llaminar2::MoENodeLocalRouteConsumeLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Validate staged peer rows, fold in route order, and acknowledge. */
    bool cudaMoEOverlayFoldNodeLocalCanonicalRoutes(
        const llaminar2::MoENodeLocalRouteConsumeLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Single-row fused acquire, validate, direct-mapped fold, and acknowledge. */
    bool cudaMoEOverlayConsumeSingleRowNodeLocalCanonicalRoutes(
        const llaminar2::MoENodeLocalRouteConsumeLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Wait until every peer has released the prior dense payload bank. */
    bool cudaMoEOverlayBeginNodeLocalDensePublication(
        const llaminar2::MoENodeLocalDensePublicationLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Publish the D2H-complete dense payload epoch from the root. */
    bool cudaMoEOverlayFinishNodeLocalDensePublication(
        const llaminar2::MoENodeLocalDensePublicationLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Acquire the next dense payload epoch on one peer stream. */
    bool cudaMoEOverlayBeginNodeLocalDensePublicationConsume(
        const llaminar2::MoENodeLocalDensePublicationLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Acknowledge completion of one peer's dense H2D import. */
    bool cudaMoEOverlayFinishNodeLocalDensePublicationConsume(
        const llaminar2::MoENodeLocalDensePublicationLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue exact original-slot begin on its original stream. */
    bool cudaMoEOverlayOriginalNativeBegin(
        const llaminar2::MoEOverlayOriginalNativeBeginLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue exact original-slot retire on its original stream. */
    bool cudaMoEOverlayOriginalNativeRetire(
        const llaminar2::MoEOverlayOriginalNativeRetireLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue exact original-slot retiresinglerowbatch on its original stream. */
    bool cudaMoEOverlayOriginalNativeRetireSingleRowBatch(
        const llaminar2::MoEOverlayActivationSingleRowReturnBatchLaunch *launch,
        int device_ordinal,
        void *stream);

    /** @brief Enqueue exact original-slot retiremultirowbatch on its original stream. */
    bool cudaMoEOverlayOriginalNativeRetireMultiRowBatch(
        const llaminar2::MoEOverlayActivationMultiRowReturnBatchLaunch *launch,
        int device_ordinal,
        void *stream);

}

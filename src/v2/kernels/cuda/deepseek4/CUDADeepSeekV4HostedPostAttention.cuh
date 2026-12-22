/**
 * @file CUDADeepSeekV4HostedPostAttention.cuh
 * @brief Colocated CPU-ticket release, receipt and retirement inside a resident CUDA layer.
 *
 * These are transport roles, not FFN arithmetic. A parent must put the original
 * CPU participant service on a HostSubmissionOrder edge: CPU progress cannot
 * depend on another launch or on completion of the resident GPU kernel. No
 * pointer, compact route, or result becomes a second placement authority.
 */
#pragma once

#include "kernels/cuda/moe/CUDAHostedDispatchTicket.cuh"
#include "kernels/common/MoEOverlayActivationPacketDevice.inl"
#include <cooperative_groups.h>

namespace llaminar2::deepseek4::cuda::post_attention
{
    namespace hosted = ::llaminar2::moe_hosted_dispatch_cuda;
    namespace packet = ::llaminar2::moe_activation_packet_device;

    /** @brief The immutable endpoints of one original hosted transaction. */
    struct HostedTicketEndpoints
    {
        MoEOverlayHostedDispatchPackLaunch outbound;
        MoEOverlayCanonicalRouteTicketConsumeLaunch inbound;
    };

    /** @brief Keep the one-row adapter and bulk directory's scratch mutually exclusive. */
    template<unsigned Threads> union HostedTicketScratch
    {
        hosted::HostedDispatchSingleRowScratch single;
        hosted::HostedDispatchSelectionScratch<Threads> directory;
        packet::CanonicalTicketMaterializationScratch materialize;
    };

    /**
     * @brief Publish the original mapped ticket as soon as the router's rows are complete.
     * @param launch Original dispatch row authority and CPU aliases; no host workspace belongs here.
     * @param scratch CTA-exclusive scratch through metadata and demanded row publication.
     * @param grid Enclosing resident computation's cooperative execution group.
     */
    template<unsigned Threads>
    __device__ __forceinline__ void publishHostedTicket(const MoEOverlayHostedDispatchPackLaunch &launch,
        HostedTicketScratch<Threads> &scratch, cooperative_groups::grid_group grid)
    {
        // A live capacity-one prefill and ordinary decode have the same
        // transport ABI; only their typed compute admission is different.
        if (launch.hidden.capacity == 1)
        {
            if (blockIdx.x == 0u)
                hosted::publishSingleHostedDispatchRow(launch, scratch.single);
            grid.sync();
            return;
        }
        if (blockIdx.x == 0u)
        {
            hosted::buildHostedDispatchDirectory(launch, scratch.directory);
            // Every lane that wrote CPU metadata orders its own stores before
            // joining. A system fence in only the release lane is insufficient.
            __threadfence_system();
        }
        grid.sync();
        const auto count = launch.hidden.selected[0];
        for (auto work = blockIdx.x; work < static_cast<unsigned>(count); work += gridDim.x)
        {
            const auto row = launch.hidden.rowForCTA(work, static_cast<unsigned>(count));
            if (row < 0) __trap();
            hosted::copyHostedHiddenRow(launch.hidden, row);
        }
        if (blockIdx.x < static_cast<unsigned>(count)) __threadfence_system();
        grid.sync();
        if (blockIdx.x == 0u && threadIdx.x == 0u)
            packet::storeSystemRelease64(launch.publication);
        grid.sync();
    }

    /**
     * @brief Progress a captured empty prefix from the bounded selector CTA alone.
     * @param endpoints Same admitted service as a nonempty replay, not an optional CPU substitute.
     * @details No projection, route array copy, or return-payload CTA is issued.
     * The selector must use a block of at least one full warp for the original
     * peer snapshot used by acknowledgement, and must not have a GPU-only
     * dependency in the service path. Authentic aborts still drain the ticket.
     */
    __device__ __forceinline__ void progressEmptyHostedTicket(const HostedTicketEndpoints &endpoints)
    {
        if (threadIdx.x == 0u)
        {
            const auto preparation = hosted::prepareHostedDispatch(endpoints.outbound);
            *endpoints.outbound.published_live_rows = preparation.rows == 0 ? 0 : -1;
            *endpoints.outbound.published_epoch = preparation.rows == 0 ? preparation.epoch : 0u;
            packet::storeSystemRelease64(endpoints.outbound.publication);
            packet::awaitCanonicalRouteTicket(endpoints.inbound.control);
        }
        __syncthreads();
        packet::acknowledgeCanonicalRouteTicket(endpoints.inbound);
    }

    /**
     * @brief Join the original CPU return only after independent local work is complete.
     * @param launch Original CPU ticket and continuation-owned canonical route slots.
     * @param scratch CTA-exclusive scratch. No host state is mirrored.
     * @param grid Owner of the whole layer. The only pending producer is the earlier CPU service.
     * @details Metadata-only tickets still acquire and must be acknowledged.
     * An authenticated CPU abort has no payload body; the host transaction
     * remains responsible for the original fatal terminal disposition.
     */
    template<unsigned Threads>
    __device__ __forceinline__ void materializeHostedTicket(const MoEOverlayCanonicalRouteTicketConsumeLaunch &launch,
        HostedTicketScratch<Threads> &scratch, cooperative_groups::grid_group grid)
    {
        if (blockIdx.x == 0u && threadIdx.x == 0u)
            packet::awaitCanonicalRouteTicket(launch.control);
        grid.sync();
        if (!launch.metadataOnly())
            packet::materializeCanonicalRouteTicketRows<false>(launch, scratch.materialize);
        grid.sync();
    }

    /**
     * @brief Retire the borrowed CPU bank after all canonical contribution readers finish.
     * @param launch Same immutable return acquired by materializeHostedTicket.
     * @param grid Parent grid whose completed readers are the last borrowers.
     */
    __device__ __forceinline__ void retireHostedTicket(const MoEOverlayCanonicalRouteTicketConsumeLaunch &launch,
        cooperative_groups::grid_group grid)
    {
        grid.sync();
        if (blockIdx.x == 0u)
            packet::acknowledgeCanonicalRouteTicket(launch);
        grid.sync();
    }
} // namespace llaminar2::deepseek4::cuda::post_attention

/**
 * @file CUDAMoEOverlayActivationPacketKernels.cu
 * @brief CUDA launches for device-owned sparse ExpertOverlay activation epochs.
 *
 * Every function enqueues only on the caller's exact non-default stream.
 * Metadata and compact payload kernels access one setup-owned mapped channel.
 * The adjacent mapped 64-bit timeline is the exact producer/consumer edge for
 * every byte; no host wait, default stream, or fixed-capacity DMA is involved.
 * Sparse return payload grids are bounded independently of their capacity:
 * grid-stride kernels cover every live element without scheduling an idle
 * full-capacity grid for each participant lane.
 */

#include "CUDAMoEOverlayActivationPacketKernels.h"
#include "CUDAPrefillCpuHandover.h"
#include "CUDAHostedDispatchTicketLaunch.inc"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include "../../common/MoEOverlayActivationPacketDevice.inl"
#include "../../common/MoEOverlayNativeInvocationDevice.inl"
#include "../../common/MoEOverlayNodeLocalRouteExchangeDevice.inl"
#include "backends/cuda/CUDAGraphCapture.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace
{
    constexpr unsigned int kThreads = 256u;
    /**
     * One-row packets carry a full hidden-width payload through mapped system
     * memory.  Extra warps expose enough independent PCIe reads/writes to hide
     * system-memory latency; ordinary device-resident packet kernels retain the
     * smaller block because they scale through their grid instead.
     */
    constexpr unsigned int kSingleRowThreads = 512u;
    /**
     * @brief Threads for one single-row dispatch kernel on the current device.
     * @param kernel The exact dispatch kernel about to be launched.
     * @return The 512-thread schedule capped by that kernel's compiled bound,
     *         or 0 when CUDA cannot report the bound.
     *
     * The shared device bound (kSingleRowDispatchThreads) is 256 in sm_120+
     * code and 512 elsewhere. The cubin or JIT image the driver selects for
     * this device owns the real limit, so ask the kernel itself rather than
     * inferring the image from the device's compute capability. The kernel
     * bodies stride by blockDim.x, so either width covers every element.
     * The query enqueues nothing and is legal during stream capture.
     */
    template <typename Kernel>
    unsigned int singleRowDispatchThreads(Kernel kernel) noexcept
    {
        cudaFuncAttributes attributes{};
        if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess ||
            attributes.maxThreadsPerBlock <= 0)
            return 0u;
        return std::min(kSingleRowThreads,
                        static_cast<unsigned int>(attributes.maxThreadsPerBlock));
    }
    /** Bounded route-slot blocks; each block walks additional slots grid-stride. */
    constexpr unsigned int kSparseRoutePayloadBlocks = 256u;

#if CUDART_VERSION >= 13000
    /**
     * @brief Acquire the lane, then bound the sparse publisher by actual GPU-owned slots.
     * @param node Cooperative payload node, which also releases the epoch behind its last block.
     * @param launch Immutable lane, source bank and ownership ledger.
     * @param resident Largest payload grid that can be resident at once, at most kSparseRoutePayloadBlocks.
     *
     * The wait ends when the root consumes the previous layer's epoch. It depends on no work behind
     * this node. A fully CPU-routed or empty chunk still owes the root one epoch, because the root waits
     * for it in every layer: this block releases it and submits no payload. An aborted lane releases
     * nothing, since both ends already carry the abort epoch.
     */
    __global__ void selectCohortPayload(cudaGraphDeviceNode_t node, llaminar2::MoENodeLocalRoutePublishLaunch launch,
        unsigned resident)
    {
        using namespace llaminar2::moe_node_local_route_device;
        if (!__syncthreads_or(acquireRoutePublication(launch)))
        {
            if (!threadIdx.x && cudaGraphKernelNodeSetEnabled(node, false) != cudaSuccess) __trap();
            return;
        }
        const int rows = *launch.counted_rows;
        if (rows < 0 || static_cast<unsigned>(rows) > launch.live_route_slots / launch.counted_top_k) __trap();
        const auto slots = static_cast<unsigned>(rows) * launch.counted_top_k;
        unsigned blocks = 0;
        for (std::size_t base = 0; base < slots && blocks < resident; base += blockDim.x)
        {
            const auto slot = base + threadIdx.x;
            blocks += __syncthreads_count(slot < slots && launch.domain_assignment.participant_ids[slot] >= 0);
        }
        if (!blocks) releaseRoutePublication(launch);
        if (!threadIdx.x)
        {
            if (blocks && cudaGraphKernelNodeSetGridDim(node, dim3(min(blocks, resident))) != cudaSuccess)
                __trap();
            if (cudaGraphKernelNodeSetEnabled(node, blocks != 0u) != cudaSuccess) __trap();
        }
    }

    /** @brief Assign CTAs by ordinal among GPU-owned slots, not by original
     * index modulo grid width. A skewed ledger cannot leave a submitted CTA
     * empty. Warp zero streams the ledger once per CTA, retaining its cursor
     * between payloads. Each ballot has at most gridDim.x winners: the grid
     * is either the complete count or the resident cap, which is never below
     * one ballot. Thus a CTA takes at most one winner per ballot without a
     * separate compacted index buffer.
     *
     * The grid barrier joins every payload row and slot tag before block zero's
     * system fence and release. One fence therefore orders the whole epoch, as
     * it did when a separate kernel released it behind this grid. */
    __global__ void publishCountedCohortPayload(llaminar2::MoENodeLocalRoutePublishLaunch launch)
    {
        __shared__ unsigned selected;
        const unsigned slots = static_cast<unsigned>(*launch.counted_rows) * launch.counted_top_k;
        std::size_t base = 0;
        unsigned ordinal = blockIdx.x;
        llaminar2::moe_node_local_route_device::publishSparseRoutePayload(launch, [&]() {
            __syncthreads(); // All readers have retired the previous index.
            if (threadIdx.x < 32u)
            {
                unsigned result = launch.live_route_slots;
                while (base < slots)
                {
                    const auto i = base + threadIdx.x;
                    const unsigned mask = __ballot_sync(0xffffffffu,
                        i < slots && launch.domain_assignment.participant_ids[i] >= 0);
                    const unsigned count = __popc(mask);
                    const bool take = ordinal < count;
                    if (take)
                    {
                        result = static_cast<unsigned>(base) + __fns(mask, 0, ordinal + 1);
                        ordinal += gridDim.x;
                    }
                    ordinal -= count;
                    base += 32;
                    if (take) break;
                }
                if (!threadIdx.x) selected = result;
            }
            __syncthreads();
            return selected;
        });
        cooperative_groups::this_grid().sync();
        if (!blockIdx.x)
            llaminar2::moe_node_local_route_device::releaseRoutePublication(launch);
    }

    /**
     * @brief Bound the counted payload grid by what one cooperative launch can keep resident.
     * @param device_ordinal Selected CUDA device.
     * @return At most kSparseRoutePayloadBlocks, or zero when the device cannot hold one ballot.
     *
     * Two processors stay free for controller and collective streams, as for every other
     * persistent cooperative kernel. The occupancy query submits nothing and is legal during capture.
     */
    unsigned residentCohortPayloadBlocks(int device_ordinal)
    {
        const int processors = llaminar2::cudaHardwareMetadata().at(device_ordinal).sm_count;
        int per_processor = 0;
        if (processors <= 0 || cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_processor,
                publishCountedCohortPayload, static_cast<int>(kThreads), 0u) != cudaSuccess || per_processor <= 0)
            return 0u;
        const auto resident = static_cast<unsigned>(processors > 4 ? processors - 2 : processors) *
            static_cast<unsigned>(per_processor);
        constexpr unsigned ballot = 32u;
        return resident < ballot ? 0u : std::min(resident, kSparseRoutePayloadBlocks);
    }

    /**
     * @brief Acquire the original CPU release and select its exact compact work.
     * @param node Final owner-local payload node, which stays disabled for empty and abort.
     * @param launch Immutable original CPU ticket and destination binding.
     */
    __global__ void acquireAndSelectCanonicalRouteTicketWork(cudaGraphDeviceNode_t node,
        llaminar2::MoEOverlayCanonicalRouteTicketConsumeLaunch launch)
    {
        using namespace llaminar2;
        using namespace moe_activation_packet_device;
        awaitCanonicalRouteTicket(launch.control);
        const auto control = snapshotPeerPublished(launch.control);
        const auto status = static_cast<MoEOverlayCanonicalRouteTicketStatus>(control.publication_status);
        const bool returned = moeOverlayCanonicalRouteTicketStatusSucceeded(status) && control.residency_epoch != 0u;
        const bool aborted = status == MoEOverlayCanonicalRouteTicketStatus::Aborted &&
            !control.residency_epoch && !control.live_entry_count;
        if (!control.valid() || !control.publicationPending() || !(returned || aborted) ||
            control.d_model != launch.d_model || static_cast<std::size_t>(control.route_capacity) != launch.route_capacity ||
            control.live_entry_count > launch.route_capacity)
            __trap();
        const auto blocks = min(static_cast<unsigned>(control.live_entry_count), kCUDACanonicalTicketPayloadTileLimit);
        if (blocks && cudaGraphKernelNodeSetGridDim(node, dim3(blocks)) != cudaSuccess)
            __trap();
        if (cudaGraphKernelNodeSetEnabled(node, blocks != 0u) != cudaSuccess)
            __trap();
    }

    /**
     * @brief Record one immutable acquire/extent control and one owner-local mutable payload handle.
     * @param stream Explicit original capture stream.
     * @param args Original mapped source and participant-local destination; copied at recording.
     * @return CUDA graph declaration status. The caller follows it with the original acknowledgement.
     */
    cudaError_t recordCanonicalRouteTicketLiveWork(cudaStream_t stream,
        llaminar2::MoEOverlayCanonicalRouteTicketConsumeLaunch args)
    {
        cudaGraphDeviceNode_t handle{};
        void *control_args[]{&handle, &args};
        void *work_args[]{&args};
        cudaKernelNodeParams control{}, work{};
        control.func = reinterpret_cast<void *>(acquireAndSelectCanonicalRouteTicketWork);
        control.gridDim = control.blockDim = dim3(1u);
        control.kernelParams = control_args;
        work.func = reinterpret_cast<void *>(llaminar2::moe_activation_packet_device::materializeCanonicalRouteTicketKernel);
        work.gridDim = dim3(1u); // Definition only; this node cannot submit unrevised.
        work.blockDim = dim3(kThreads);
        work.kernelParams = work_args;
        return llaminar2::appendCUDADeferredKernelLaunch(stream, control, 2u, work);
    }
#endif

    /**
     * @brief Expose more PCIe reads once the row-owned grid reaches its bound.
     * @param routes Captured route capacity, independent of current live routing.
     * @return Threads per mapped return-copy block.
     *
     * Small verifier packets retain the lower-latency 256-thread block. Bulk
     * packets cannot add blocks beyond the bounded row grid, so doubling its
     * warps hides dependent mapped-read latency without changing storage.
     */
    constexpr unsigned int returnPayloadThreads(std::size_t routes) noexcept
    {
        return routes >= kSparseRoutePayloadBlocks ? kSingleRowThreads : kThreads;
    }

    /** @return Number of blocks needed for one positive element count. */
    unsigned int blocksFor(std::size_t elements) noexcept
    {
        return static_cast<unsigned int>(
            (elements + kThreads - 1u) / kThreads);
    }

    /** @return Whether the exact CUDA device and non-default stream are usable. */
    bool selectLaunchContext(int device_ordinal, void *stream) noexcept
    {
        return device_ordinal >= 0 && stream != nullptr &&
               cudaSetDevice(device_ordinal) == cudaSuccess;
    }

    /** @return Whether every launch submitted so far is accepted by CUDA. */
    bool launchAccepted() noexcept
    {
        return cudaGetLastError() == cudaSuccess;
    }
} // namespace

namespace llaminar2::cuda_moe_packet
{
    namespace
    {
    using namespace moe_activation_packet_device;
    constexpr unsigned kDispatchMetadataThreads = 32;
    /**
     * @brief Authenticate the original lane and publish its exact active payload predicate.
     * @param launch Original grant, placement and packet operands.
     * @param handle Native condition for the exact live mapped row transfer.
     */
    __global__ __launch_bounds__(32) void prepareResidentDmaMetadata(
        const __grid_constant__ MoEOverlayActivationDispatchPackLaunch launch,
        cudaGraphConditionalHandle handle)
    {
        // Lane zero authenticates the acquired grant and placement. The warp
        // then compacts one original router slot per lane in canonical order.
        constexpr unsigned warp = 0xffffffffu;
        const unsigned slot = threadIdx.x;
        DispatchMetadataPreparation preparation{};
        if (slot == 0)
            preparation = prepareDispatchMetadata(launch);
        const auto placement_ptr = __shfl_sync(warp,
            reinterpret_cast<unsigned long long>(preparation.route_participants), 0);
        const auto* placement = reinterpret_cast<const int*>(placement_ptr);
        const auto rows = __shfl_sync(warp, preparation.active_rows, 0);
        if (!placement)
        {
            if (slot == 0)
                cudaGraphSetConditional(handle, 0);
            return;
        }

        int expert = -1;
        int participant = -1;
        float weight = 0.f;
        const bool real = rows == 1 && slot < static_cast<unsigned>(launch.packet.top_k);
        const bool valid = !real || decodeDispatchRoute(launch, placement, slot, &expert, &weight, &participant);
        if (__ballot_sync(warp, !valid))
        {
            if (slot == 0)
            {
                publishFailure(launch.control, launch.grant,
                    MoEOverlayActivationEndpoint::Continuation, MoEOverlayActivationOperation::PublishDispatch,
                    MoEOverlayActivationStatusCode::PayloadMismatch, launch.stage_ordinal, launch.model_layer_index, 0);
                cudaGraphSetConditional(handle, 0);
            }
            return;
        }

        const bool selected = real && participant == launch.target_participant_id;
        const auto mask = __ballot_sync(warp, selected);
        const unsigned entries = __popc(mask);
        if (entries > launch.packet.entry_capacity)
        {
            if (slot == 0)
            {
                publishFailure(launch.control, launch.grant,
                    MoEOverlayActivationEndpoint::Continuation, MoEOverlayActivationOperation::PublishDispatch,
                    MoEOverlayActivationStatusCode::PayloadMismatch, launch.stage_ordinal, launch.model_layer_index, 0);
                cudaGraphSetConditional(handle, 0);
            }
            return;
        }

        if (selected)
        {
            const auto index = __popc(mask & ((1u << slot) - 1u));
            launch.packet.expert_ids[index] = expert;
            launch.packet.route_weights[index] = weight;
            launch.packet.original_route_slots[index] = static_cast<int>(slot);
            launch.packet.compact_route_slots[index] = static_cast<int>(index);
        }
        __syncwarp(warp);
        if (slot == 0)
        {
            launch.packet.entry_offsets[0] = 0;
            if (entries)
            {
                launch.packet.entry_offsets[1] = static_cast<int>(entries);
                launch.packet.row_ids[0] = 0;
            }
            finishDispatchMetadata(launch, entries != 0, entries, entries != 0 ? 0 : -1);
            const auto& grant = *launch.grant;
            cudaGraphSetConditional(handle, grant.code == raw(MoEOverlayActivationStatusCode::Success) && entries != 0);
        }
    }

    /** @brief Publish the original lease once the validated exact transfer has retired. */
    __global__ void publishResidentDmaPacket(MoEOverlayActivationTimelinePublishDeviceBinding publication)
    {
        storeSystemRelease64(publication);
    }

    /**
     * @brief Record one lane's metadata, live DMA, and ordered lease release.
     * @param lane Original lane and TransferEngine-bound storage.
     * @param stream Exact captured stream with the early router dependency.
     * @return Whether CUDA accepted the complete publication.
     */
    bool recordResidentDispatchLane(const ResidentMappedDispatch& lane, cudaStream_t stream)
    {
        const auto& launch = lane.launch;
        CUDAActiveCaptureConditional branch(stream, CUDAActiveCaptureConditionalKind::IfOnly);
        if (!branch.publishPredicate([&](cudaGraphConditionalHandle condition) {
                prepareResidentDmaMetadata<<<1, kDispatchMetadataThreads, 0, stream>>>(
                    launch.packet, condition);
                return launchAccepted();
            }) || !branch.beginBranches() ||
            !branch.appendMappedHostCopy(CUDAActiveCaptureConditionalBranch::IfNonZero, lane.copy) ||
            !branch.commit())
            throw std::runtime_error(branch.error());

        // Empty packets still publish their authenticated timeline so the CPU
        // endpoint can retire the lease without waiting for an absent copy.
        publishResidentDmaPacket<<<1, 1, 0, stream>>>(launch.publication);
        return launchAccepted();
    }
    } // namespace

    /** @copydoc prepareResidentDispatchPacket */
    bool prepareResidentDispatchPacket(int device_ordinal)
    {
        const auto& hardware = cudaHardwareMetadata().at(device_ordinal);
        int current = -1;
        if (hardware.sm_major != 8 || hardware.sm_minor != 6 ||
            cudaGetDevice(&current) != cudaSuccess || current != device_ordinal)
            return false;

        cudaFuncAttributes attributes{};
        return cudaFuncGetAttributes(&attributes, prepareResidentDmaMetadata) == cudaSuccess &&
            attributes.maxThreadsPerBlock >= int(kDispatchMetadataThreads);
    }

    /** @copydoc recordResidentDispatchPackets */
    bool recordResidentDispatchPackets(std::span<const ResidentMappedDispatch> lanes,
        int device_ordinal, void* stream)
    {
        if (lanes.empty() || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
            !selectLaunchContext(device_ordinal, stream))
            return false;
        for (const auto& lane : lanes)
        {
            const auto& launch = lane.launch;
            if (!launch.valid() || launch.packet.packet.top_k > int(kDispatchMetadataThreads) ||
                launch.packet.hidden_payload_layout != MoEOverlayActivationHiddenPayloadLayout::CompactRows ||
                lane.copy.device() != DeviceId::cuda(device_ordinal) ||
                lane.copy.source() != launch.packet.hidden_rows_fp32 ||
                lane.copy.mappedAlias() != launch.packet.packet.hidden_rows_fp32 ||
                lane.copy.bytes() != std::size_t(launch.packet.packet.d_model) * sizeof(float))
                return false;
        }

        const auto native = static_cast<cudaStream_t>(stream);
        if (lanes.size() == 1)
            return recordResidentDispatchLane(lanes.front(), native);

        // All admitted lanes borrow the same router frontier. Preserve each
        // native edge and join their individual releases without serializing
        // the independent host packets behind one another.
        cudaStreamCaptureStatus state{};
        unsigned long long capture_id = 0;
        cudaGraph_t graph = nullptr;
        const cudaGraphNode_t* incoming = nullptr;
        const cudaGraphEdgeData* incoming_edges = nullptr;
        std::size_t count = 0;
        if (cudaStreamGetCaptureInfo(native, &state, &capture_id, &graph,
                &incoming, &incoming_edges, &count) != cudaSuccess ||
            state != cudaStreamCaptureStatusActive || !capture_id || !graph ||
            count == 0 || !incoming || !incoming_edges)
            return false;
        std::vector<cudaGraphNode_t> fork(incoming, incoming + count);
        const std::vector<cudaGraphEdgeData> edges(incoming_edges, incoming_edges + count);
        std::vector<cudaGraphNode_t> completions;
        completions.reserve(lanes.size());
        for (const auto& lane : lanes)
        {
            if (cudaStreamUpdateCaptureDependencies(native, fork.data(), edges.data(), fork.size(),
                    cudaStreamSetCaptureDependencies) != cudaSuccess ||
                !recordResidentDispatchLane(lane, native))
                return false;

            cudaGraph_t current_graph = nullptr;
            unsigned long long current_capture = 0;
            const cudaGraphNode_t* tail = nullptr;
            std::size_t tail_size = 0;
            if (cudaStreamGetCaptureInfo(native, &state, &current_capture, &current_graph,
                    &tail, nullptr, &tail_size) != cudaSuccess || state != cudaStreamCaptureStatusActive ||
                current_capture != capture_id || current_graph != graph || tail_size != 1 || !tail)
                return false;
            completions.push_back(*tail);
        }
        return cudaStreamUpdateCaptureDependencies(native, completions.data(), nullptr, completions.size(),
            cudaStreamSetCaptureDependencies) == cudaSuccess;
    }

    namespace
    {
        /** @brief Copy one FP32 row into mapped memory without changing a bit; all block threads take part. */
        __device__ __forceinline__ void copyRowToMapped(const float *__restrict__ source,
            float *__restrict__ destination, std::size_t width)
        {
            std::size_t copied = 0;
            if (((reinterpret_cast<std::uintptr_t>(source) | reinterpret_cast<std::uintptr_t>(destination)) &
                 (sizeof(float4) - 1u)) == 0u)
            {
                const std::size_t vectors = width / 4u;
                for (std::size_t v = threadIdx.x; v < vectors; v += blockDim.x)
                    reinterpret_cast<float4 *>(destination)[v] = reinterpret_cast<const float4 *>(source)[v];
                copied = vectors * 4u;
            }
            for (std::size_t c = copied + threadIdx.x; c < width; c += blockDim.x) destination[c] = source[c];
        }

        /**
         * @brief Publish the remote packets and the colocated ticket of one layer.
         *
         * The colocated ticket goes first and is released on its own, so its CPU already computes while the
         * remote rows are written. Then the lanes write their metadata. The grid barrier behind it makes each
         * lane's validated grant visible, which decides whether the lane may send rows. Finally the live rows are
         * striped: lanes that share one activation matrix have one writer for it, and a one-row bucket gives every
         * lane its own compact row. Every thread fences its mapped writes before the barrier in front of a
         * release, so each release covers its whole payload for its CPU, whichever block wrote it.
         *
         * The colocated CPU gets only rows with a CPU route. It reads the ticket's hidden plane in two places,
         * MoESparseDispatchStage::execute() and MoERankBatchDispatchStage::packParticipant(). Both copy exactly
         * the rows that own at least one entry of their CPU tier, and MoEExpertDispatchStage builds those entries
         * from the placement snapshot of the epoch in this ticket. The participant ledger comes from the same
         * request-pinned epoch and is negative for precisely the experts outside the GPU cohort. Routes are sent
         * for every live row, because the CPU derives the entries from them.
         *
         * A lane whose metadata is refused sends no rows, but all consumers are released in every case: the
         * remote CPU reads the failure from its lane status, and the next layer must not wait forever.
         */
        __global__ __launch_bounds__(kDispatchMetadataBlockThreads) void publishPrefillCpuHandover(
            const __grid_constant__ PrefillCpuHandoverArguments a)
        {
            union Scratch
            {
                DispatchMetadataBlockShared metadata;
                SharedDispatchRowShared row;
                CompactDispatchRowShared compact;
            };
            __shared__ Scratch scratch;
            const auto grid = cooperative_groups::this_grid();
            const int published = a.liveRows ? *a.liveRows : a.capacity;
            if (published < 0 || published > a.capacity ||
                gridDim.x != prefillCpuHandoverBlocks(static_cast<unsigned>(published), a.resident))
                __trap();
            const auto rows = static_cast<unsigned>(published);

            // End one payload: behind the grid barrier, all its mapped writes are visible to every CPU.
            const auto completePayload = [&]
            {
                __threadfence_system();
                grid.sync();
            };

            if (!blockIdx.x && !threadIdx.x)
            {
                *a.ticket.liveRows = published;
                *a.ticket.placementEpoch = *a.ticket.requestEpoch;
            }
            const std::size_t routes = static_cast<std::size_t>(rows) * a.topK;
            const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
            for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < routes; i += stride)
            {
                a.ticket.experts[i] = a.experts[i];
                a.ticket.weights[i] = a.weights[i];
            }
#pragma unroll 1
            for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
            {
                const std::size_t slot = static_cast<std::size_t>(row) * a.topK + threadIdx.x;
                if (!__syncthreads_or(threadIdx.x < static_cast<unsigned>(a.topK) && a.participants[slot] < 0)) continue;
                const std::size_t base = static_cast<std::size_t>(row) * a.width;
                copyRowToMapped(a.hidden + base, a.ticket.hidden + base, static_cast<std::size_t>(a.width));
            }
            completePayload();
            if (!blockIdx.x && !threadIdx.x) storeSystemRelease64(a.ticket.publication);

#pragma unroll 1
            for (unsigned lane = blockIdx.x; lane < a.laneCount; lane += gridDim.x)
            {
                packDispatchMetadataBlock(a.lanes[lane].pack, scratch.metadata);
                __syncthreads();
            }
            grid.sync();

#pragma unroll 1
            for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
            {
#pragma unroll 1
                for (unsigned lane = 0; lane < a.laneCount; ++lane)
                {
                    const auto &pack = a.lanes[lane].pack;
                    if (pack.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows)
                        packCompactDispatchRow(pack, row, scratch.compact);
                    else if (pack.shared_row_writer)
                        packSharedDispatchRow(pack, static_cast<std::int32_t>(row), scratch.row);
                    else continue;
                    __syncthreads();
                }
            }
            completePayload();

            if (blockIdx.x) return;
            for (unsigned i = threadIdx.x; i < a.laneCount; i += blockDim.x)
                storeSystemRelease64(a.lanes[i].publication);
        }
    }

    /** @copydoc preparePrefillCpuHandover */
    PrefillCpuHandoverProgram preparePrefillCpuHandover(int device_ordinal,
        PrefillCpuHandoverArguments arguments, std::span<const PrefillCpuHandoverLane> lanes)
    {
        const auto &a = arguments;
        const auto &t = a.ticket;
        if (!a.lanes || !a.laneCount || a.laneCount != lanes.size() || a.resident || !a.hidden || !a.experts ||
            !a.weights || !a.participants || a.capacity <= 0 || a.width <= 0 || a.topK <= 0 ||
            static_cast<unsigned>(a.topK) > kDispatchMetadataBlockThreads || !t.liveRows || !t.placementEpoch ||
            !t.requestEpoch || !t.experts || !t.weights || !t.hidden || !t.publication.valid())
            throw std::invalid_argument("Prefill CPU hand-over requires a complete ticket and its device sources");
        for (const auto &lane : lanes)
        {
            const auto &p = lane.pack;
            if (!p.valid() || !lane.publication.valid() || p.physical_rows != a.capacity ||
                p.active_row_count_device != a.liveRows || p.packet.top_k != a.topK || p.packet.d_model != a.width ||
                p.hidden_rows_fp32 != a.hidden || p.route_expert_ids_fp32 != a.experts || p.route_weights != a.weights ||
                p.hidden_payload_layout != MoEOverlayActivationPayloadSelection::forPhysicalRows(a.capacity).layout ||
                // These policies let several one-row lanes read one shared row, which compact lanes never write.
                (a.capacity == 1 && a.laneCount > 1 && moeOverlayWirePolicyUsesSharedSingleRowHidden(p.prefill_wire_policy)))
                throw std::invalid_argument("Prefill CPU hand-over lane disagrees with the layer's rows, routes or hidden bank");
        }
        int per_processor = 0;
        const int processors = cudaHardwareMetadata().at(device_ordinal).sm_count;
        if (processors <= 0 || cudaSetDevice(device_ordinal) != cudaSuccess ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_processor, publishPrefillCpuHandover,
                static_cast<int>(kDispatchMetadataBlockThreads), 0u) != cudaSuccess || per_processor <= 0)
            throw std::invalid_argument("Prefill CPU hand-over has no resident cooperative grid on this device");
        // Two processors stay free for controller and collective streams, as for every persistent cooperative kernel.
        arguments.resident = static_cast<unsigned>(processors > 4 ? processors - 2 : processors) *
            static_cast<unsigned>(per_processor);
        return {arguments, reinterpret_cast<const void *>(publishPrefillCpuHandover), kDispatchMetadataBlockThreads};
    }

    /** @copydoc recordPrefillCpuHandover */
    void recordPrefillCpuHandover(const PrefillCpuHandoverProgram &program, void *stream)
    {
        auto arguments = program.arguments;
        if (!program.function || arguments.liveRows || !arguments.resident || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
            throw std::invalid_argument("A fixed CPU hand-over needs its admitted program without a row count and an explicit stream");
        void *parameters[]{&arguments};
        const auto blocks = prefillCpuHandoverBlocks(static_cast<unsigned>(arguments.capacity), arguments.resident);
        const auto status = cudaLaunchCooperativeKernel(program.function, dim3(blocks), dim3(program.threads), parameters, 0u, static_cast<cudaStream_t>(stream));
        if (status != cudaSuccess) throw std::runtime_error(std::string("CPU hand-over launch: ") + cudaGetErrorString(status));
    }
}

extern "C" bool cudaMoEOverlayActivationPackDispatch(
    const llaminar2::MoEOverlayActivationDispatchPackLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_activation_packet_device::packDispatchMetadataKernel
        <<<1u,
           llaminar2::moe_activation_packet_device::
               kDispatchMetadataBlockThreads,
           0u,
           cuda_stream>>>(*launch);
    if (launch->hidden_payload_layout ==
        llaminar2::MoEOverlayActivationHiddenPayloadLayout::CompactRows)
    {
        llaminar2::moe_activation_packet_device::packDispatchHiddenKernel
            <<<static_cast<unsigned int>(launch->physical_rows), kThreads, 0u, cuda_stream>>>(*launch);
    }
    if (launch->shared_row_writer)
        llaminar2::moe_activation_packet_device::packSharedDispatchUnionKernel
            <<<launch->physical_rows,kThreads,0u,cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationConsumeDispatch(
    const llaminar2::MoEOverlayActivationDispatchConsumeLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_activation_packet_device::validateDispatchKernel
        <<<1u, kThreads, 0u, cuda_stream>>>(*launch);
    const std::size_t route_elements =
        static_cast<std::size_t>(launch->physical_rows) *
        static_cast<std::size_t>(launch->packet.top_k);
    const unsigned int dispatch_blocks = std::max(
        static_cast<unsigned int>(launch->physical_rows),
        blocksFor(route_elements));
    llaminar2::moe_activation_packet_device::materializeMappedDispatchKernel
        <<<dispatch_blocks, kThreads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationPackReturn(
    const llaminar2::MoEOverlayActivationReturnPackLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_activation_packet_device::packReturnMetadataKernel
        <<<1u, kThreads, 0u, cuda_stream>>>(*launch);
    // Each block owns a route, amortizing mapped metadata across its width.
    const auto payload_blocks = static_cast<unsigned int>(std::min<std::size_t>(
        kSparseRoutePayloadBlocks, launch->returned.route_slot_capacity));
    llaminar2::moe_activation_packet_device::packMappedReturnPayloadKernel
        <<<payload_blocks, kThreads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationConsumeReturn(
    const llaminar2::MoEOverlayActivationReturnConsumeLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_activation_packet_device::validateReturnKernel
        <<<1u, kThreads, 0u, cuda_stream>>>(*launch);
    // One block owns a row; payload width no longer multiplies the grid.
    const unsigned int payload_blocks = static_cast<unsigned int>(std::min<std::size_t>(
        kSparseRoutePayloadBlocks, launch->returned.route_slot_capacity));
    llaminar2::moe_activation_packet_device::materializeMappedCanonicalReturnKernel
        <<<payload_blocks, returnPayloadThreads(launch->returned.route_slot_capacity), 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayPackHostedDispatchTicket(
    const llaminar2::MoEOverlayHostedDispatchPackLaunch *launch,
    int device_ordinal, void *stream)
{
    if (!launch || !launch->valid() || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
        !selectLaunchContext(device_ordinal, stream)) return false;
    const auto exact = reinterpret_cast<cudaStream_t>(stream);
    using namespace llaminar2::moe_hosted_dispatch_cuda;
    if (launch->hidden.capacity == 1)
    {
        publishSingleHostedDispatchTicket<<<1u, kHostedDispatchThreads, 0u, exact>>>(*launch);
        return launchAccepted();
    }
#if CUDART_VERSION >= 13000
    return recordHostedDispatchTicketRows(exact, *launch) == cudaSuccess;
#else
    return false;
#endif
}

extern "C" bool cudaMoEOverlayConsumeCanonicalRouteTicket(
    const llaminar2::MoEOverlayCanonicalRouteTicketConsumeLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
        !selectLaunchContext(device_ordinal, stream))
        return false;
    using namespace llaminar2;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (!launch->metadataOnly() && launch->route_capacity <= kCUDACanonicalTicketBoundedSlots)
    {
        moe_activation_packet_device::materializeAndAcknowledgeSingleRowCanonicalRouteTicketKernel
            <<<1u, 1024u, 0u, cuda_stream>>>(*launch);
        return launchAccepted();
    }
    if (launch->work == MoEOverlayCanonicalRouteTicketWork::SessionDecodeRows)
    {
        moe_activation_packet_device::materializeAndAcknowledgeSessionCanonicalRouteTicketKernel
            <<<1u, 1024u, 0u, cuda_stream>>>(*launch);
        return launchAccepted();
    }
    if (launch->work == MoEOverlayCanonicalRouteTicketWork::RetainedLiveCanonicalRows)
    {
#if CUDART_VERSION >= 13000
        if (recordCanonicalRouteTicketLiveWork(cuda_stream, *launch) != cudaSuccess) return false;
#else
        return false;
#endif
    }
    else
    {
        moe_activation_packet_device::awaitCanonicalRouteTicketKernel<<<1u, 1u, 0u, cuda_stream>>>(*launch);
        if (!launch->metadataOnly())
        {
            // Other declared transport modes retain their own production geometry.
            const auto blocks = static_cast<unsigned>(std::min<std::size_t>(
                kCUDACanonicalTicketPayloadTileLimit, launch->route_capacity));
            moe_activation_packet_device::materializeCanonicalRouteTicketKernel
                <<<blocks, kThreads, 0u, cuda_stream>>>(*launch);
        }
    }
    /* A separate warp-coalesced node cannot race multi-row materialization blocks.
     * Its exact-stream release is the sole authority permitting host payload reuse. */
    llaminar2::moe_activation_packet_device::
        acknowledgeCanonicalRouteTicketKernel
        <<<1u, 32u, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationPackSingleRowDispatch(
    const llaminar2::MoEOverlayActivationSingleRowDispatchPackLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const unsigned int threads = singleRowDispatchThreads(
        llaminar2::moe_activation_packet_device::packSingleRowDispatchKernel);
    if (threads == 0u)
        return false;
    llaminar2::moe_activation_packet_device::packSingleRowDispatchKernel
        <<<1u, threads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationConsumeSingleRowDispatch(
    const llaminar2::MoEOverlayActivationSingleRowDispatchConsumeLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const unsigned int threads = singleRowDispatchThreads(
        llaminar2::moe_activation_packet_device::consumeSingleRowDispatchKernel);
    if (threads == 0u)
        return false;
    llaminar2::moe_activation_packet_device::consumeSingleRowDispatchKernel
        <<<1u, threads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationPackSingleRowReturn(
    const llaminar2::MoEOverlayActivationSingleRowReturnPackLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_activation_packet_device::packSingleRowReturnKernel
        <<<1u, kSingleRowThreads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationConsumeSingleRowReturn(
    const llaminar2::MoEOverlayActivationSingleRowReturnConsumeLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_activation_packet_device::consumeSingleRowReturnKernel
        <<<1u, kSingleRowThreads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationPackSingleRowDispatchBatch(
    const llaminar2::MoEOverlayActivationSingleRowDispatchBatchLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const unsigned int threads = singleRowDispatchThreads(
        llaminar2::moe_activation_packet_device::packSingleRowDispatchBatchKernel);
    if (threads == 0u)
        return false;
    const unsigned int blocks =
        (launch->shared_hidden_rows_fp32 != nullptr &&
         launch->lane_count > 1u && launch->lane_count <= 32u)
            ? 1u
            : launch->lane_count;
    llaminar2::moe_activation_packet_device::packSingleRowDispatchBatchKernel
        <<<blocks, threads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationConsumeSingleRowReturnBatch(
    const llaminar2::MoEOverlayActivationSingleRowReturnBatchLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    // Single-row canonical materialization is fused into each lane's wait/validate
    // block so fast followers copy over PCIe while slower followers still run.
    llaminar2::moe_activation_packet_device::validateSingleRowReturnBatchKernel
        <<<launch->lane_count, kSingleRowThreads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayActivationConsumeMultiRowReturnBatch(
    const llaminar2::MoEOverlayActivationMultiRowReturnBatchLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_activation_packet_device::
        validateMultiRowReturnBatchKernel
        <<<launch->lane_count, kThreads, 0u, cuda_stream>>>(*launch);
    const std::size_t route_capacity =
        static_cast<std::size_t>(launch->physical_rows) *
        static_cast<std::size_t>(launch->top_k);
    // A lane owns only its compact live entries, not every possible route.
    // Launching a capacity-sized grid per lane multiplies idle blocks and
    // system-memory latency. The existing grid-stride loop retains unique
    // writers and full coverage while reusing the bounded payload geometry.
    const unsigned int payload_blocks = static_cast<unsigned int>(std::min<std::size_t>(
        kSparseRoutePayloadBlocks, route_capacity));
    llaminar2::moe_activation_packet_device::materializeMultiRowCanonicalReturnBatchKernel
        <<<dim3(payload_blocks, launch->lane_count, 1u),
           returnPayloadThreads(route_capacity), 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayPublishNodeLocalCanonicalRoutes(
    const llaminar2::MoENodeLocalRoutePublishLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (launch->counted_rows)
    {
#if CUDART_VERSION >= 13000
        auto resident = residentCohortPayloadBlocks(device_ordinal);
        if (!resident) return false;
        auto args = *launch;
        cudaGraphDeviceNode_t handle{};
        void *select_args[]{&handle, &args, &resident};
        void *payload_args[]{&args};
        cudaKernelNodeParams control{}, payload{};
        control.func = reinterpret_cast<void *>(selectCohortPayload);
        control.gridDim = dim3(1);
        control.blockDim = dim3(kThreads);
        control.kernelParams = select_args;
        payload.func = reinterpret_cast<void *>(publishCountedCohortPayload);
        payload.gridDim = dim3(1);
        payload.blockDim = dim3(kThreads);
        payload.kernelParams = payload_args;
        return llaminar2::appendCUDADeferredKernelLaunch(cuda_stream, control, std::size(select_args), payload,
            llaminar2::CUDACapturedKernelGrid::Cooperative) == cudaSuccess;
#else
        return false;
#endif
    }
    if (launch->live_route_slots <= 32u)
    {
        llaminar2::moe_node_local_route_device::publishSingleRowSparseRouteKernel
            <<<1u, 512u, 0u, cuda_stream>>>(*launch);
        return launchAccepted();
    }
    if (launch->session_decode)
    {
        llaminar2::moe_node_local_route_device::publishSessionSparseRoutesKernel
            <<<1u, 512u, 0u, cuda_stream>>>(*launch);
        return launchAccepted();
    }
    llaminar2::moe_node_local_route_device::beginRoutePublishKernel
        <<<1u, 32u, 0u, cuda_stream>>>(*launch);
    const unsigned int payload_blocks = std::min(
        kSparseRoutePayloadBlocks,
        static_cast<unsigned int>(launch->live_route_slots));
    llaminar2::moe_node_local_route_device::publishSparseRoutePayloadKernel
        <<<payload_blocks, kThreads, 0u, cuda_stream>>>(*launch);
    llaminar2::moe_node_local_route_device::finishRoutePublishKernel
        <<<1u, 32u, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayAcquireNodeLocalCanonicalRoutes(
    const llaminar2::MoENodeLocalRouteConsumeLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_node_local_route_device::beginRouteConsumeKernel
        <<<1u, 32u, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayStageNodeLocalCanonicalRoutes(
    const llaminar2::MoENodeLocalRouteConsumeLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const std::size_t route_slots =
        static_cast<std::size_t>(launch->physical_rows) * launch->top_k;
    const unsigned int payload_blocks = std::min(
        kSparseRoutePayloadBlocks,
        static_cast<unsigned int>(route_slots));
    const dim3 stage_grid(payload_blocks, launch->peer_count);
    llaminar2::moe_node_local_route_device::stageSparseRoutePayloadKernel
        <<<stage_grid, kThreads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayFoldNodeLocalCanonicalRoutes(
    const llaminar2::MoENodeLocalRouteConsumeLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const std::size_t route_slots =
        static_cast<std::size_t>(launch->physical_rows) * launch->top_k;
    llaminar2::moe_node_local_route_device::validateSparseRouteSlotsKernel
        <<<blocksFor(route_slots), kThreads, 0u, cuda_stream>>>(*launch);
    const bool use_vec4_fixed =
        launch->payload_precision ==
            llaminar2::MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16 &&
        launch->ownership != llaminar2::MoENodeLocalRouteOwnership::ContinuationCohort &&
        launch->top_k <= 32u && ((launch->d_model & 3u) == 0u);
    const dim3 fold_grid(
        blocksFor(static_cast<std::size_t>(use_vec4_fixed ? (launch->d_model >> 2u) : launch->d_model)),
        launch->physical_rows);
    llaminar2::moe_node_local_route_device::foldSparseCanonicalRoutesKernel
        <<<fold_grid, kThreads, 0u, cuda_stream>>>(*launch);
    llaminar2::moe_node_local_route_device::finishRouteConsumeKernel
        <<<launch->peer_count, 1u, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayConsumeSingleRowNodeLocalCanonicalRoutes(
    const llaminar2::MoENodeLocalRouteConsumeLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() || launch->physical_rows != 1u ||
        launch->top_k > 32u || launch->peer_count > 8u ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const unsigned vecs = (launch->d_model + 3u) / 4u;
    const unsigned rounded = ((vecs + 63u) / 64u) * 64u;
    const unsigned threads = rounded < 256u ? 256u : (rounded > 1024u ? 1024u : rounded);
    llaminar2::moe_node_local_route_device::consumeSingleRowSparseRoutesKernel
        <<<1u, threads, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayBeginNodeLocalDensePublication(
    const llaminar2::MoENodeLocalDensePublicationLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() || !launch->binding.isRoot() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_node_local_route_device::beginDensePublicationKernel
        <<<1u, 1u, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayFinishNodeLocalDensePublication(
    const llaminar2::MoENodeLocalDensePublicationLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() || !launch->binding.isRoot() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_node_local_route_device::finishDensePublicationKernel
        <<<1u, 1u, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayBeginNodeLocalDensePublicationConsume(
    const llaminar2::MoENodeLocalDensePublicationLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() || launch->binding.isRoot() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_node_local_route_device::beginDensePublicationConsumeKernel
        <<<1u, 1u, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}

extern "C" bool cudaMoEOverlayFinishNodeLocalDensePublicationConsume(
    const llaminar2::MoENodeLocalDensePublicationLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() || launch->binding.isRoot() ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    llaminar2::moe_node_local_route_device::finishDensePublicationConsumeKernel
        <<<1u, 1u, 0u, cuda_stream>>>(*launch);
    return launchAccepted();
}


/** @brief Submit the original-slot begin without a host state observation. */
extern "C" bool cudaMoEOverlayOriginalNativeBegin(
    const llaminar2::MoEOverlayOriginalNativeBeginLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    llaminar2::moe_activation_packet_device::beginOriginalNativeInvocationKernel
        <<<1u, 64u, 0u, reinterpret_cast<cudaStream_t>(stream)>>>(*launch);
    return launchAccepted();
}

/** @brief Submit the original-slot retire without a host state observation. */
extern "C" bool cudaMoEOverlayOriginalNativeRetire(
    const llaminar2::MoEOverlayOriginalNativeRetireLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    llaminar2::moe_activation_packet_device::retireOriginalNativeInvocationKernel
        <<<1u, 1u, 0u, reinterpret_cast<cudaStream_t>(stream)>>>(*launch);
    return launchAccepted();
}

/** @brief Submit the original-slot retiresinglerowbatch without a host state observation. */
extern "C" bool cudaMoEOverlayOriginalNativeRetireSingleRowBatch(
    const llaminar2::MoEOverlayActivationSingleRowReturnBatchLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    llaminar2::moe_activation_packet_device::retireOriginalNativeInvocationBatchKernel<llaminar2::MoEOverlayActivationSingleRowReturnBatchLaunch>
        <<<launch->lane_count, 1u, 0u, reinterpret_cast<cudaStream_t>(stream)>>>(*launch);
    return launchAccepted();
}

/** @brief Submit the original-slot retiremultirowbatch without a host state observation. */
extern "C" bool cudaMoEOverlayOriginalNativeRetireMultiRowBatch(
    const llaminar2::MoEOverlayActivationMultiRowReturnBatchLaunch *launch,
    int device_ordinal,
    void *stream)
{
    if (!launch || !launch->valid() ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u ||
        !selectLaunchContext(device_ordinal, stream))
    {
        return false;
    }
    llaminar2::moe_activation_packet_device::retireOriginalNativeInvocationBatchKernel<llaminar2::MoEOverlayActivationMultiRowReturnBatchLaunch>
        <<<launch->lane_count, 1u, 0u, reinterpret_cast<cudaStream_t>(stream)>>>(*launch);
    return launchAccepted();
}

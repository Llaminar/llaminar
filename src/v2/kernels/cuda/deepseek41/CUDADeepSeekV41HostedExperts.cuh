/**
 * @file CUDADeepSeekV41HostedExperts.cuh
 * @brief Routed experts on CPUs: send their rows from the post grid, and receive their outputs in the same grid.
 *
 * The CPU of this rank gets an ExpertOverlay ticket, the CPU of another rank of the host a stage of its activation lane. Both protocols
 * are the shared ones; only the copies are made here. A CPU serves its packet while the grid computes its own experts, so nothing may wait
 * for the end of the grid. Packets count rows from the first one that the layer computes: rows in front of it do not exist for a CPU.
 */
#pragma once

#include "CUDADeepSeekV41Common.cuh"
#include "CUDADeepSeekV41PeerSum.cuh"
#include "CUDADeepSeekV41Tiles.cuh"
#include "kernels/common/MoEOverlayActivationPacketDevice.inl"
#include "kernels/cuda/ops/CUDAPeerPushBulk.cuh"

namespace llaminar2::deepseek41::cuda_grid
{

/** @brief Participants of every expert in the placement bank that the request holds. */
__device__ __forceinline__ const std::int32_t *heldPlacement(const MoEOverlayRoutePlacementDeviceBinding &placement, std::uint64_t *epoch = nullptr)
{
    const auto ticket = *placement.ticket;
    const auto &bank = placement.banks[ticket.selector & 1u];
    if (ticket.epoch == 0 || *bank.epoch != ticket.epoch) __trap();
    if (epoch) *epoch = ticket.epoch;
    return bank.route_participants;
}

/** @return Whether the CPU of this rank computes the experts of @p participant. */
__device__ __forceinline__ bool isHosted(const PostGridArguments &a, int participant)
{
    bool found = false;
#pragma unroll 1
    for (unsigned i = 0; i < a.hosted.dispatch.consumer_count; ++i) found |= a.hosted.dispatch.consumers[i].participant == participant;
    return found;
}
/** @return Whether a CPU that gets its rows from this card computes @p expert. */
__device__ __forceinline__ bool computedByCPU(const PostGridArguments &a, int expert)
{
    bool found = a.hosted && isHosted(a, heldPlacement(a.hosted.dispatch.placement)[expert]);
#pragma unroll 1
    for (int l = 0; l < a.laneCount; ++l) found |= heldPlacement(a.lanes[l].dispatch.placement)[expert] == a.lanes[l].dispatch.target_participant_id;
    return found;
}

/** @brief Copy the router records of every live row and the FFN input of the rows that a CPU expert takes; the whole grid takes part, then it must join. */
template <class G, bool Chunk> __device__ __forceinline__ void packHostedRowsWave(const PostGridArguments &a, const RowRange &rows)
{
    const auto &d = a.hosted.dispatch;
    forRowWarps(rows, kCopyPieces<G::hidden, Chunk>, [&](int row, int piece) {
        const int lane = static_cast<int>(threadIdx.x & 31u), at = row - rows.first;
        const float *const ids = atRow(a.routeIds, row, G::routes);
        if (piece == 0 && lane < G::routes)
        {
            d.published_experts[at * G::routes + lane] = ids[lane];
            d.published_weights[at * G::routes + lane] = atRow(a.routeWeights, row, G::routes)[lane];
        }
        if (!__any_sync(kFullWarp, lane < G::routes && isHosted(a, heldPlacement(d.placement)[static_cast<int>(ids[min(lane, G::routes - 1)])]))) return;
        const auto *const from = reinterpret_cast<const float4 *>(atRow(a.normalized, row, G::hidden));
        auto *const to = reinterpret_cast<float4 *>(atRow(d.hidden.destination, at, G::hidden));
#pragma unroll 1
        for (int i = piece * (kCopyColumns<Chunk> / 4) + lane; i < min((piece + 1) * (kCopyColumns<Chunk> / 4), G::hidden / 4); i += 32) to[i] = from[i];
    });
    __threadfence_system();
}
/** @brief Release the packet whose rows the grid has written; one thread of the grid. */
__device__ __forceinline__ void releaseHostedRows(const PostGridArguments &a, int rows)
{
    const auto &d = a.hosted.dispatch;
    std::uint64_t epoch = 0;
    (void)heldPlacement(d.placement, &epoch);
    *d.published_live_rows = rows;
    *d.published_epoch = epoch;
    llaminar2::cuda::peer_push_row_sharded::storeReleaseSysU64(d.publication.signal, d.publication.value);
}
/** @return Routes of the live rows that the CPU computes; one warp. */
template <class G> __device__ __forceinline__ int countHostedRoutesWarp(const PostGridArguments &a, const RowRange &rows)
{
    const std::int32_t *const placement = heldPlacement(a.hosted.dispatch.placement);
    int count = 0;
#pragma unroll 1
    for (int at = static_cast<int>(threadIdx.x & 31u); at < rows.count; at += 32)
#pragma unroll 1
        for (int r = 0; r < G::routes; ++r) count += isHosted(a, placement[static_cast<int>(atRow(a.routeIds, rows.first + at, G::routes)[r])]);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) count += __shfl_xor_sync(kFullWarp, count, mask);
    return count;
}
/** @brief Wait for the outputs of the CPU, one for each of the @p sent routes, and note how many there are; one thread of the grid. */
__device__ __forceinline__ void awaitHostedOutputs(const PostGridArguments &a, int sent)
{
    namespace wire = llaminar2::cuda::peer_push_row_sharded;
    const auto &r = a.hosted.returned;
    const auto *const control = r.control;
    while (wire::loadAcquireSysU64(&control->published_sequence) != __ldcv(&control->consumed_sequence) + 1) __nanosleep(64);
    const auto status = static_cast<MoEOverlayCanonicalRouteTicketStatus>(__ldcv(&control->publication_status));
    const auto entries = __ldcv(&control->live_entry_count);
    // An aborted request publishes no output. Its grid still ends, and the host reports the failure.
    if (status != MoEOverlayCanonicalRouteTicketStatus::Aborted &&
        (status != MoEOverlayCanonicalRouteTicketStatus::Success || entries != static_cast<std::uint64_t>(sent) || __ldcv(&control->d_model) != r.d_model))
        __trap();
    *a.hostedEntries = status == MoEOverlayCanonicalRouteTicketStatus::Success ? static_cast<std::int32_t>(entries) : 0;
}
/** @brief Put every output of the CPU, weighted there, into the slot of its route; the whole grid takes part. More warps with fewer reads of host memory each are slower. */
template <class G> __device__ __forceinline__ void collectHostedOutputsWave(const PostGridArguments &a, const RowRange &rows)
{
    const auto &r = a.hosted.returned;
    const int items = *a.hostedEntries * kCopyPieces<G::hidden, true>, lane = static_cast<int>(threadIdx.x & 31u);
#pragma unroll 1
    for (int item = static_cast<int>(blockIdx.x * kWarps + (threadIdx.x >> 5)); item < items; item += static_cast<int>(gridDim.x * kWarps))
    {
        const int entry = item / kCopyPieces<G::hidden, true>, piece = item % kCopyPieces<G::hidden, true>;
        const int slot = __ldcv(r.original_route_slots + entry), source = __ldcv(r.compact_route_slots + entry);
        if (slot < 0 || slot >= rows.count * G::routes || source < 0 || static_cast<std::size_t>(source) >= r.route_capacity) __trap();
        const auto *const from = reinterpret_cast<const float4 *>(atRow(r.compact_preweighted_contributions_fp32, source, G::hidden));
        auto *const to = reinterpret_cast<float4 *>(atRow(a.slots, rows.first * G::routes + slot, G::hidden));
#pragma unroll 1
        for (int i = piece * (kCopyColumns<true> / 4) + lane; i < min((piece + 1) * (kCopyColumns<true> / 4), G::hidden / 4); i += 32) to[i] = __ldcv(from + i);
    }
}
/** @brief Give the buffer back to the CPU after every read; one thread of the grid. */
__device__ __forceinline__ void acknowledgeHostedOutputs(const PostGridArguments &a)
{
    auto *const control = a.hosted.returned.control;
    llaminar2::cuda::peer_push_row_sharded::storeReleaseSysU64(&control->consumed_sequence, __ldcv(&control->published_sequence));
}

/** @name Lanes to the CPUs of other ranks
 * @{ */
/** @brief Places of the rows and entries of lane @p l in its packet: an exclusive prefix over the live rows; one warp. */
template <class G> __device__ __forceinline__ void countLaneRowsWarp(const PostGridArguments &a, const RowRange &rows, int l)
{
    const int lane = static_cast<int>(threadIdx.x & 31u), target = a.lanes[l].dispatch.target_participant_id;
    const std::int32_t *const placement = heldPlacement(a.lanes[l].dispatch.placement);
    std::int32_t *const rowsAt = a.laneOffsets + 2 * l * (a.extents.capacity + 1), *const entriesAt = rowsAt + a.extents.capacity + 1;
    int rowBase = 0, entryBase = 0;
#pragma unroll 1
    for (int first = 0; first <= rows.count; first += 32)
    {
        const int at = first + lane;
        int entries = 0;
        if (at < rows.count)
        {
            const float *const ids = atRow(a.routeIds, rows.first + at, G::routes);
            int experts[G::routes];
#pragma unroll
            for (int r = 0; r < G::routes; ++r) experts[r] = static_cast<int>(ids[r]);
#pragma unroll
            for (int r = 0; r < G::routes; ++r) entries += placement[experts[r]] == target;
        }
        int before = entries, rowsBefore = entries != 0;
#pragma unroll
        for (int stride = 1; stride < 32; stride <<= 1)
        {
            const int more = __shfl_up_sync(kFullWarp, before, stride), moreRows = __shfl_up_sync(kFullWarp, rowsBefore, stride);
            if (lane >= stride)
            {
                before += more;
                rowsBefore += moreRows;
            }
        }
        if (at <= rows.count)
        {
            rowsAt[at] = rowBase + rowsBefore - (entries != 0);
            entriesAt[at] = entryBase + before - entries;
        }
        rowBase += __shfl_sync(kFullWarp, rowsBefore, 31);
        entryBase += __shfl_sync(kFullWarp, before, 31);
    }
}
/** @return Whether the FFN input travels as the codes and scales of the expert contract instead of FP32. */
__device__ __forceinline__ bool laneTakesCodes(const MoEOverlayActivationDispatchPackLaunch &d)
{
    return moeOverlayUsesExactQ8DispatchWire(d.prefill_wire_policy, d.grant->graph_role, d.physical_rows);
}
/** @brief Write the records and the FFN input of the rows of every lane into its packet; the whole grid takes part, then it must join. */
template <class G, bool Chunk> __device__ __forceinline__ void packLaneRowsWave(const PostGridArguments &a, const RowRange &rows)
{
    forRowWarps(rows, a.laneCount * kCopyPieces<G::hidden, Chunk>, [&](int row, int item) {
        const int lane = static_cast<int>(threadIdx.x & 31u), at = row - rows.first, l = item / kCopyPieces<G::hidden, Chunk>, piece = item % kCopyPieces<G::hidden, Chunk>;
        const auto &d = a.lanes[l].dispatch;
        const float *const ids = atRow(a.routeIds, row, G::routes);
        const unsigned mine = __ballot_sync(kFullWarp, lane < G::routes && heldPlacement(d.placement)[static_cast<int>(ids[min(lane, G::routes - 1)])] == d.target_participant_id);
        if (!mine) return;
        const std::int32_t *const rowsAt = a.laneOffsets + 2 * l * (a.extents.capacity + 1);
        const int packetRow = rowsAt[at];
        if (piece == 0)
        {
            const int entry = rowsAt[a.extents.capacity + 1 + at];
            if (lane == 0)
            {
                d.packet.row_ids[packetRow] = at;
                d.packet.entry_offsets[packetRow] = entry;
            }
            if (mine >> lane & 1u)
            {
                const int place = __popc(mine & ((1u << lane) - 1u));
                d.packet.expert_ids[entry + place] = static_cast<std::int32_t>(ids[lane]);
                d.packet.route_weights[entry + place] = atRow(a.routeWeights, row, G::routes)[lane];
                d.packet.original_route_slots[entry + place] = at * G::routes + lane;
                d.packet.compact_route_slots[entry + place] = packetRow * G::routes + place;
            }
        }
        float *const wire = atRow(d.packet.hidden_rows_fp32, d.hidden_payload_layout == MoEOverlayActivationHiddenPayloadLayout::CompactRows ? packetRow : at, G::hidden);
        if (laneTakesCodes(d))
        {
            // The experts of every participant read the same rounded input, which the grid has already made for its own.
            const auto *const codes = reinterpret_cast<const uint4 *>(atRow(a.inputCodes, row, G::hidden));
            auto *const wireCodes = reinterpret_cast<uint4 *>(wire);
#pragma unroll 1
            for (int i = piece * (kCopyColumns<Chunk> / 16) + lane; i < min((piece + 1) * (kCopyColumns<Chunk> / 16), G::hidden / 16); i += 32) wireCodes[i] = codes[i];
            const int block = piece * (kCopyColumns<Chunk> / 32) + lane;
            if (block < G::hidden / 32) wire[G::hidden / 4 + block] = atRow(a.inputScales, row, G::hidden / 32)[block];
            return;
        }
        const auto *const from = reinterpret_cast<const float4 *>(atRow(a.normalized, row, G::hidden));
        auto *const to = reinterpret_cast<float4 *>(wire);
#pragma unroll 1
        for (int i = piece * (kCopyColumns<Chunk> / 4) + lane; i < min((piece + 1) * (kCopyColumns<Chunk> / 4), G::hidden / 4); i += 32) to[i] = from[i];
    });
    __threadfence_system();
}
/** @brief Close and release the packet of lane @p l, whose rows the grid has written; one thread of the grid. */
template <class G> __device__ __forceinline__ void releaseLaneRows(const PostGridArguments &a, int rows, int l)
{
    namespace packet = ::llaminar2::moe_activation_packet_device;
    const auto &d = a.lanes[l].dispatch;
    const std::int32_t *const rowsAt = a.laneOffsets + 2 * l * (a.extents.capacity + 1);
    const int used = rowsAt[rows], entries = rowsAt[a.extents.capacity + 1 + rows];
    std::uint64_t epoch = 0;
    (void)heldPlacement(d.placement, &epoch);
    auto &grant = *d.grant;
    if (grant.state == packet::raw(MoEOverlayActivationEndpointState::Aborted))
    {
        // The epoch has failed and its first cause is published. The other rank still gets its edge, so its graph ends too.
        llaminar2::cuda::peer_push_row_sharded::storeReleaseSysU64(a.lanes[l].release.signal, a.lanes[l].release.value);
        return;
    }
    if (grant.state != packet::raw(MoEOverlayActivationEndpointState::Active) || grant.code != packet::raw(MoEOverlayActivationStatusCode::Success) || grant.placement_epoch != epoch ||
        grant.physical_rows != d.physical_rows || grant.last_published_stage != static_cast<std::int32_t>(d.stage_ordinal) - 1 ||
        static_cast<std::size_t>(used) > d.packet.row_capacity || static_cast<std::size_t>(entries) > d.packet.entry_capacity)
        __trap();
    d.packet.entry_offsets[used] = entries;
    if (d.shared_row_writer) grant.published_shared_hidden_bytes += static_cast<std::uint64_t>(used) * (laneTakesCodes(d) ? G::hidden + G::hidden / 32 * sizeof(float) : G::hidden * sizeof(float));
    packet::finishDispatchMetadata(d, static_cast<std::uint64_t>(used), static_cast<std::uint64_t>(entries), used == 1 ? __ldcv(d.packet.row_ids) : -1);
    llaminar2::cuda::peer_push_row_sharded::storeReleaseSysU64(a.lanes[l].release.signal, a.lanes[l].release.value);
}
/** @brief Wait for the outputs of lane @p l and check that they answer its packet, or note that the other rank has given up; one thread of the grid. */
__device__ __forceinline__ void awaitLaneOutputs(const PostGridArguments &a, int l)
{
    namespace packet = ::llaminar2::moe_activation_packet_device;
    const auto &lane = a.lanes[l];
    const auto &r = lane.returned;
    std::uint64_t seen;
    while ((seen = llaminar2::cuda::peer_push_row_sharded::loadAcquireSysU64(lane.arrival.signal)) < lane.arrival.value) __nanosleep(64);
    auto *const control = const_cast<MoEOverlayActivationEpochControl *>(r.control);
    if (seen == kMoEOverlayActivationAbortTimeline || r.grant->state == packet::raw(MoEOverlayActivationEndpointState::Aborted))
    {
        // The graph must end, so that the host can report the cause. An earlier failure of this epoch keeps its own.
        packet::publishFailure(control, r.grant, MoEOverlayActivationEndpoint::Continuation, MoEOverlayActivationOperation::ConsumeReturn,
                               MoEOverlayActivationStatusCode::PeerAborted, r.stage_ordinal, r.model_layer_index, seen);
        return;
    }
    const auto &answer = control->buffers[moeOverlayActivationBufferIndex(r.stage_ordinal)].return_descriptor;
    if (__ldcv(&answer.timeline) != lane.arrival.value || __ldcv(&answer.stage_ordinal) != r.stage_ordinal || __ldcv(&answer.model_layer_index) != r.model_layer_index ||
        __ldcv(&answer.placement_epoch) != r.grant->placement_epoch || __ldcv(&answer.live_rows) != r.grant->live_rows || __ldcv(&answer.live_entries) != r.grant->live_entries)
        __trap();
    packet::publishSuccess(control, r.grant, MoEOverlayActivationEndpoint::Continuation, MoEOverlayActivationOperation::ConsumeReturn, r.stage_ordinal, r.model_layer_index,
                           lane.arrival.value, /*consumed=*/true, /*published=*/true);
}
/** @brief Put every output of every lane, weighted there, into the slot of its route; the whole grid takes part. */
template <class G> __device__ __forceinline__ void collectLaneOutputsWave(const PostGridArguments &a, const RowRange &rows)
{
    forRowWarps(rows, G::routes * kCopyPieces<G::hidden, true>, [&](int row, int item) {
        const int lane = static_cast<int>(threadIdx.x & 31u), route = item / kCopyPieces<G::hidden, true>, piece = item % kCopyPieces<G::hidden, true>, slot = (row - rows.first) * G::routes + route;
        const int expert = static_cast<int>(atRow(a.routeIds, row, G::routes)[route]);
#pragma unroll 1
        for (int l = 0; l < a.laneCount; ++l)
        {
            if (heldPlacement(a.lanes[l].dispatch.placement)[expert] != a.lanes[l].dispatch.target_participant_id ||
                a.lanes[l].returned.grant->state == ::llaminar2::moe_activation_packet_device::raw(MoEOverlayActivationEndpointState::Aborted))
                continue;
            const auto *const from = reinterpret_cast<const float4 *>(atRow(a.lanes[l].returned.returned.canonical_route_contributions_fp32, slot, G::hidden));
            auto *const to = reinterpret_cast<float4 *>(atRow(a.slots, row * G::routes + route, G::hidden));
#pragma unroll 1
            for (int i = piece * (kCopyColumns<true> / 4) + lane; i < min((piece + 1) * (kCopyColumns<true> / 4), G::hidden / 4); i += 32) to[i] = __ldcv(from + i);
            break;
        }
    });
}
/** @} */
} // namespace llaminar2::deepseek41::cuda_grid

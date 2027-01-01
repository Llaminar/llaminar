/**
 * @file CUDADeepSeekV41HostedExperts.cuh
 * @brief Routed experts on the CPU of this rank: send their rows from the post grid, and receive their outputs in the same grid.
 *
 * The packets, their release and their acknowledgement belong to the ExpertOverlay tickets. The CPU serves a ticket while the grid
 * computes its own experts, so nothing here may wait for the end of the grid. Packets count rows from the first one that the layer
 * computes: rows in front of it do not exist for the CPU.
 */
#pragma once

#include "CUDADeepSeekV41Common.cuh"
#include "CUDADeepSeekV41Tiles.cuh"
#include "kernels/cuda/ops/CUDAPeerPushBulk.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
/** @brief Columns that one warp copies. */
inline constexpr int kCopyColumns = 1024;
template <class G> inline constexpr int kCopyPieces = (G::hidden + kCopyColumns - 1) / kCopyColumns;

/** @brief Participants of every expert in the placement bank that the request holds. */
__device__ __forceinline__ const std::int32_t *heldPlacement(const MoEOverlayRoutePlacementDeviceBinding &placement, std::uint64_t *epoch = nullptr)
{
    const auto ticket = *placement.ticket;
    const auto &bank = placement.banks[ticket.selector & 1u];
    if (ticket.epoch == 0 || *bank.epoch != ticket.epoch) __trap();
    if (epoch) *epoch = ticket.epoch;
    return bank.route_participants;
}

/** @brief Copy the router records of every live row and the FFN input of the rows that a CPU expert takes; the whole grid takes part, then it must join. */
template <class G> __device__ __forceinline__ void packHostedRowsWave(const PostGridArguments &a, const RowRange &rows)
{
    const auto &d = a.hosted.dispatch;
    forRowWarps(rows, kCopyPieces<G>, [&](int row, int piece) {
        const int lane = static_cast<int>(threadIdx.x & 31u), at = row - rows.first;
        const float *const ids = atRow(a.routeIds, row, G::routes);
        if (piece == 0 && lane < G::routes)
        {
            d.published_experts[at * G::routes + lane] = ids[lane];
            d.published_weights[at * G::routes + lane] = atRow(a.routeWeights, row, G::routes)[lane];
        }
        bool wanted = false;
        if (lane < G::routes)
        {
            const int participant = heldPlacement(d.placement)[static_cast<int>(ids[lane])];
#pragma unroll 1
            for (unsigned i = 0; i < d.consumer_count; ++i) wanted |= d.consumers[i].participant == participant;
        }
        if (!__any_sync(kFullWarp, wanted)) return;
        const auto *const from = reinterpret_cast<const float4 *>(atRow(a.normalized, row, G::hidden));
        auto *const to = reinterpret_cast<float4 *>(atRow(d.hidden.destination, at, G::hidden));
#pragma unroll 1
        for (int i = piece * (kCopyColumns / 4) + lane; i < min((piece + 1) * (kCopyColumns / 4), G::hidden / 4); i += 32) to[i] = from[i];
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
/** @brief Wait for the outputs of the CPU and note how many there are; one thread of the grid. */
__device__ __forceinline__ void awaitHostedOutputs(const PostGridArguments &a)
{
    namespace wire = llaminar2::cuda::peer_push_row_sharded;
    const auto &r = a.hosted.returned;
    const auto *const control = r.control;
    while (wire::loadAcquireSysU64(&control->published_sequence) != __ldcv(&control->consumed_sequence) + 1) __nanosleep(64);
    const auto status = static_cast<MoEOverlayCanonicalRouteTicketStatus>(__ldcv(&control->publication_status));
    const auto entries = __ldcv(&control->live_entry_count);
    // An aborted request publishes no output. Its grid still ends, and the host reports the failure.
    if (status != MoEOverlayCanonicalRouteTicketStatus::Aborted &&
        (status != MoEOverlayCanonicalRouteTicketStatus::Success || entries > r.route_capacity || __ldcv(&control->d_model) != r.d_model))
        __trap();
    *a.hostedEntries = status == MoEOverlayCanonicalRouteTicketStatus::Success ? static_cast<std::int32_t>(entries) : 0;
}
/** @brief Put every output of the CPU, weighted there, into the slot of its route; the whole grid takes part. */
template <class G> __device__ __forceinline__ void collectHostedOutputsWave(const PostGridArguments &a, const RowRange &rows)
{
    const auto &r = a.hosted.returned;
    const int items = *a.hostedEntries * kCopyPieces<G>, lane = static_cast<int>(threadIdx.x & 31u);
#pragma unroll 1
    for (int item = static_cast<int>(blockIdx.x * kWarps + (threadIdx.x >> 5)); item < items; item += static_cast<int>(gridDim.x * kWarps))
    {
        const int entry = item / kCopyPieces<G>, piece = item % kCopyPieces<G>;
        const int slot = __ldcv(r.original_route_slots + entry), source = __ldcv(r.compact_route_slots + entry);
        if (slot < 0 || slot >= rows.count * G::routes || source < 0 || static_cast<std::size_t>(source) >= r.route_capacity) __trap();
        const auto *const from = reinterpret_cast<const float4 *>(atRow(r.compact_preweighted_contributions_fp32, source, G::hidden));
        auto *const to = reinterpret_cast<float4 *>(atRow(a.slots, rows.first * G::routes + slot, G::hidden));
#pragma unroll 1
        for (int i = piece * (kCopyColumns / 4) + lane; i < min((piece + 1) * (kCopyColumns / 4), G::hidden / 4); i += 32) to[i] = __ldcv(from + i);
    }
}
/** @brief Give the buffer back to the CPU after every read; one thread of the grid. */
__device__ __forceinline__ void acknowledgeHostedOutputs(const PostGridArguments &a)
{
    auto *const control = a.hosted.returned.control;
    llaminar2::cuda::peer_push_row_sharded::storeReleaseSysU64(&control->consumed_sequence, __ldcv(&control->published_sequence));
}
} // namespace llaminar2::deepseek41::cuda_grid

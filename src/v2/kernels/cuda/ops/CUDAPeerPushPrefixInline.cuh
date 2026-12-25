/** @file CUDAPeerPushPrefixInline.cuh
 * @brief Stream an exact live prefix of each rank into fixed-stride output banks.
 */
#pragma once
#include "CUDAPeerPushBulk.cuh"
#include "collective/PeerPushPrefix.h"

namespace llaminar2::cuda::peer_push_row_sharded
{
    /** @brief Collective phase for an admitted, cooperative grid of 256-thread CTAs.
     * @pre Every participant supplies the same even live row count and original
     * communicator. Rank-major banks and the send prefix are uint4-aligned.
     * @return True on communicator abort. Never consume a partial publication.
     *
     * Each CTA takes progress lanes in increasing order and finishes a lane before
     * acquiring another. Even if local grid widths differ, the lowest unfinished
     * lane can make progress on every participant. The next release acknowledges
     * retirement of the previous slot. Clear consumed inboxes before reuse by
     * in-band collectives, which also share this epoch namespace.
     */
    __device__ __forceinline__ bool gatherPrefix(const PeerPushPrefixBinding &exchange,
        const std::int32_t *send, unsigned rows, unsigned pitch)
    {
        if (!rows) return false;
        static_assert(PeerPushLayout::threads == 256);
        const auto &binding = exchange.binding;
        const auto &layout = binding.layout;
        const auto own = binding.endpoints[binding.rank];
        const PeerPushPrefix work{rows / 2u, pitch, unsigned(layout.blocks)};
        const auto tx = threadIdx.x;
        for (unsigned lane = blockIdx.x; lane < work.usedLanes(); lane += gridDim.x)
        {
            const auto idx = work.flag(binding.rank, lane);
            auto epoch = __ldcv(own.flags + idx);
            for (unsigned chunk = lane; chunk < work.chunks; chunk += work.lanes)
            {
                epoch = nextEpoch(epoch);
                const auto base = work.destination(0, chunk, tx);
                const auto word = reinterpret_cast<const uint4 *>(send)[base];
                for (int j = 0; j < layout.participants; ++j)
                    if (j != binding.rank)
                        storeRelaxedSysU128(reinterpret_cast<uint4 *>(binding.endpoints[j].inbox) +
                            work.packet(epoch, layout.participants, binding.rank, lane, tx), word);
                if (cudaExchangeChunkFlags(binding, idx, epoch, lane)) return true;
                for (int j = 0; j < layout.participants; ++j)
                {
                    auto value = word;
                    if (j != binding.rank) {
                        auto *src = reinterpret_cast<uint4 *>(own.inbox) +
                            work.packet(epoch, layout.participants, j, lane, tx);
                        value = loadRelaxedSysU128(src);
                        storeRelaxedGpuU128(src, make_uint4(0,0,0,0));
                    }
                    reinterpret_cast<uint4 *>(exchange.rankMajor)[work.destination(j, chunk, tx)] = value;
                }
                __syncthreads();
                // Count completed packets, not the predicted extent. These optional
                // replay counters exclude local copies and acquisition polling.
                if (!tx)
                {
                    constexpr PeerPushPrefix packet{1u, 0u, 1u};
                    if (exchange.payload) atomicAdd(exchange.payload, static_cast<unsigned long long>(packet.payload(layout.participants)));
                    if (exchange.metadata) atomicAdd(exchange.metadata, static_cast<unsigned long long>(packet.metadata(layout.participants)));
                }
            }
            if (!tx) __stwt(own.flags + idx, epoch);
            __syncthreads();
        }
        return false;
    }
}

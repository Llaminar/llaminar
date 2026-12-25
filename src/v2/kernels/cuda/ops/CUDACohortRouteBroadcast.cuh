/** @file CUDACohortRouteBroadcast.cuh
 * @brief Rooted FP32 collective phase of an already resident cooperative grid.
 *
 * The root consumes the communication result exactly once, in slot order.
 * Each destination consumes the same word directly in its local epilogue.
 * The caller orders this collective after the peer reduction and the shared
 * SUM and before the next use of either communicator or the route ledger.
 */
#pragma once

#include "CUDAPeerPushBulk.cuh"
#include "collective/CohortRouteBroadcast.h"
#include "kernels/common/DeviceCohortRouteFold.h"
#include <cooperative_groups.h>

namespace llaminar2::cuda::cohort_route
{
    namespace wire = peer_push_row_sharded;

    /** @brief External slots already contain weighted CPU outputs; never apply their factor again. */
    __device__ __forceinline__ float fold(const CohortRouteBroadcast &b, unsigned i, unsigned width)
    {
        const unsigned row = i / width, col = i % width;
        return device_cohort_route_fold::fold(row * b.topK, b.topK, b.owners.participant_ids, b.weights,
            [&](unsigned slot, bool) { return b.slots[std::size_t(slot) * width + col]; });
    }

    /** @brief One progress lane per 256 consecutive live FP32 columns. The lane
     * stride is common even for unequal resident grids. Each next release
     * acknowledges consumption of the previous inbox in the two-slot ring. */
    template<class Consume>
    __device__ __forceinline__ void push(const CohortRouteBroadcast &b, unsigned elements,
        unsigned width, Consume consume)
    {
        const auto &p = b.direct;
        const auto &layout = p.layout;
        const auto own = p.endpoints[p.rank];
        constexpr unsigned threads = PeerPushLayout::threads;
        const auto chunks = 1u + (elements - 1u) / threads;
        for (unsigned lane = blockIdx.x; lane < chunks && lane < layout.blocks; lane += gridDim.x)
        {
            const auto idx = (std::size_t(p.rank) * layout.blocks + lane) * PeerPushLayout::flag_stride;
            auto epoch = __ldcv(own.flags + idx);
            for (std::size_t chunk = lane; chunk < chunks; chunk += layout.blocks)
            {
                epoch = wire::nextEpoch(epoch);
                const unsigned i = chunk * threads + threadIdx.x;
                const auto offset = ((epoch & 1u) * layout.participants + b.root) * layout.bank_elements +
                    std::size_t(lane) * PeerPushLayout::elements_per_block + threadIdx.x;
                float result = 0.0f;
                if (i < elements && p.rank == b.root)
                {
                    result = fold(b, i, width);
                    for (int j = 0; j < layout.participants; ++j)
                        if (j != b.root) __stwt(p.endpoints[j].inbox + offset, result);
                }
                if (wire::cudaExchangeChunkFlags(p, idx, epoch, lane)) __trap();
                if (i < elements)
                {
                    if (p.rank != b.root)
                    {
                        result = __ldcv(own.inbox + offset);
                        // Subsequent in-band collectives share these inbox words.
                        __stwt(own.inbox + offset, 0.0f);
                    }
                    consume(i, result);
                }
                __syncthreads();
                // Count completed payloads only; integer statistics never
                // participate in the numerical fold or the progress protocol.
                if (!threadIdx.x && b.traffic)
                {
                    const auto bytes = static_cast<unsigned long long>(min(threads, elements - i)) * sizeof(float);
                    if (p.rank == b.root) atomicAdd(b.traffic, bytes * (layout.participants - 1));
                    else atomicAdd(b.traffic + 1, bytes);
                }
            }
            if (!threadIdx.x) __stwt(own.flags + idx, epoch);
            __syncthreads();
        }
    }

    /** @brief Use the same single-bank epoch protocol on mapped-only topologies.
     * Only the leader polls. The whole cooperative grid joins both the acquire
     * and release; a peer cannot acknowledge data another CTA is still reading. */
    template<class Consume>
    __device__ __forceinline__ void mapped(const CohortRouteBroadcast &b, unsigned elements,
        unsigned width, Consume consume)
    {
        const auto &m = b.mapped;
        const auto grid = cooperative_groups::this_grid();
        const bool leader = !blockIdx.x && !threadIdx.x;
        const bool root = m.isRoot();
        constexpr auto ready = static_cast<unsigned>(MoENodeLocalDensePublicationState::Ready);
        constexpr auto abort = kMoENodeLocalRouteExchangeAbortEpoch;
        if (leader)
        {
            const auto *c = m.control;
            const auto fail = [&]() {
                wire::storeReleaseSysU64(&m.control->produced_epoch, abort);
                __trap();
            };
            if (__ldcv(&c->magic) != kMoENodeLocalDensePublicationMagic ||
                __ldcv(&c->version) != kMoENodeLocalDensePublicationVersion ||
                __ldcv(&c->peer_count) != m.peer_count || __ldcv(&c->element_capacity) != m.element_capacity ||
                __ldcv(&c->d_model) != width) fail();
            for (unsigned j = 0; j < (root ? m.peer_count : 1u); ++j)
            {
                const auto *peer = root ? m.peers + j : m.local_peer;
                if (__ldcv(&peer->participant_id) < 0 || (!root && __ldcv(&peer->participant_id) != m.participant_id)) fail();
                for (;;)
                {
                    const auto produced = wire::loadAcquireSysU64(&c->produced_epoch);
                    const auto consumed = wire::loadAcquireSysU64(&peer->consumed_epoch);
                    if (produced == abort || consumed == abort || produced < consumed || produced - consumed > 1 ||
                        __ldcv(&c->state) != ready || __ldcv(&peer->state) != ready ||
                        __ldcv(&c->code) != static_cast<unsigned>(MoENodeLocalDensePublicationCode::Success) ||
                        (root && produced + 1 == abort)) fail();
                    if (produced - consumed == (root ? 0u : 1u)) break;
                    __nanosleep(64u);
                }
            }
        }
        grid.sync();
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements; i += gridDim.x * blockDim.x)
        {
            const float result = root ? fold(b, i, width) : __ldcv(m.payload + i);
            if (root) __stwt(m.payload + i, result);
            consume(static_cast<unsigned>(i), result);
            if (!threadIdx.x && b.traffic)
                atomicAdd(b.traffic + !root, static_cast<unsigned long long>(min(blockDim.x,
                    elements - static_cast<unsigned>(i))) * sizeof(float));
        }
        __threadfence_system();
        grid.sync();
        if (leader)
        {
            const auto epoch = wire::loadAcquireSysU64(&m.control->produced_epoch);
            if (epoch == abort) __trap();
            if (root) wire::storeReleaseSysU64(&m.control->produced_epoch, epoch + 1);
            else wire::storeReleaseSysU64(&m.local_peer->consumed_epoch, epoch);
        }
    }

    /** @brief Consume exactly one live routed word per hidden column before any HC read. */
    template<class Consume>
    __device__ __forceinline__ void publish(const CohortRouteBroadcast &b, unsigned rows,
        unsigned width, Consume consume)
    {
        if (!rows) return;
        if (blockDim.x != PeerPushLayout::threads) __trap();
        if (b.direct.endpoints) push(b, rows * width, width, consume);
        else mapped(b, rows * width, width, consume);
    }
}

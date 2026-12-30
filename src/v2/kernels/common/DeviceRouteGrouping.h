/**
 * @file DeviceRouteGrouping.h
 * @brief Group routed experts in one kernel: counts, offsets, active experts and stable scatter.
 *
 * One block reads the routes in slot order, in chunks of its own width. Within a
 * chunk a lane counts the earlier lanes with the same expert; between chunks a
 * cursor per expert carries the position on. The result is therefore the one
 * of a serial pass over the slots. All arithmetic is on integers, and weights are
 * copied, so the grid and the vendor cannot change a byte.
 */
#pragma once

#include "kernels/common/MoEGroupedDirectory.h"

#include <cstdint>
#if defined(__CUDACC__) || defined(__HIPCC__)
#include "kernels/common/DeviceIntegerBlockScan.h"
#endif

namespace llaminar2::device_route_grouping
{
    /**
     * @brief Inputs and outputs of one grouping. A slot is one of the top-k routes of one token.
     * @tparam Index Type in which the router stores expert ids; ids are exact in either.
     */
    template <class Index>
    struct Binding
    {
        const Index *expert_of_slot;       ///< Negative for a slot without a route.
        const float *weight_of_slot;
        const std::uint8_t *expert_mask;   ///< Experts of this participant; null for all.
        int *expert_counts, *expert_offsets;
        int *active_experts;               ///< Ascending; the rest of its min(slots, experts) entries is -1.
        int *grouped_tokens;               ///< Token of each route, by expert; zero after the last route.
        float *grouped_weights;            ///< Weight of each route, by expert; zero after the last route.
        int *grouped_of_slot;              ///< Where a slot went, or -1.
        int *valid_expert_of_slot;         ///< The expert of a slot after range and mask, or -1.
        int slots, experts, top_k;
        std::uint32_t *tiles = nullptr;    ///< Optional dense tile directory of the same routes.
        int tile_capacity = 0;             ///< Entries of @c tiles; the ones without work are marked unused.

#if defined(__CUDACC__) || defined(__HIPCC__)
        /** @return The expert that takes this slot, or -1. */
        __device__ __forceinline__ int expert(int slot) const
        {
            const int id = static_cast<int>(expert_of_slot[slot]);
            if (id < 0 || id >= experts || (expert_mask && !expert_mask[id])) return -1;
            return id;
        }
#endif
    };

#if defined(__CUDACC__) || defined(__HIPCC__)
    /** @brief Shared memory of the one block. */
    template <int Threads, int MaxExperts>
    struct Scratch
    {
        int counts[MaxExperts];
        int cursors[MaxExperts]; ///< Next free position of each expert.
        int chunk[Threads];
        device_integer_scan::Scratch<Threads> scan;
    };

    /** @brief Publish the whole grouping. Every lane of the only block calls this. */
    template <int Threads, int MaxExperts, class Index>
    __device__ __forceinline__ void group(const Binding<Index> &b, Scratch<Threads, MaxExperts> &s)
    {
        const int lane = static_cast<int>(threadIdx.x);
        for (int e = lane; e < b.experts; e += Threads) s.counts[e] = 0;
        __syncthreads();
        for (int slot = lane; slot < b.slots; slot += Threads)
        {
            const int expert = b.expert(slot);
            b.grouped_of_slot[slot] = -1;
            b.valid_expert_of_slot[slot] = expert;
            if (expert >= 0) atomicAdd(&s.counts[expert], 1);
        }
        __syncthreads();

        namespace directory = moe_grouped_directory;
        int routes = 0, active = 0, tiles = 0;
        for (int first = 0; first < b.experts; first += Threads)
        {
            const int e = first + lane;
            const int count = e < b.experts ? s.counts[e] : 0;
            const auto before = device_integer_scan::exclusive(count, s.scan);
            const auto rank = device_integer_scan::exclusive(count > 0 ? 1 : 0, s.scan);
            const int own_tiles = b.tiles ? (count + directory::kDenseTileRows - 1) / directory::kDenseTileRows : 0;
            const auto tile = device_integer_scan::exclusive(own_tiles, s.scan);
            if (e < b.experts)
            {
                b.expert_counts[e] = count;
                b.expert_offsets[e] = s.cursors[e] = routes + before.exclusive;
                if (count > 0) b.active_experts[active + rank.exclusive] = e;
            }
            routes += before.total;
            active += rank.total;
            for (int i = 0; i < own_tiles; ++i)
                if (tiles + tile.exclusive + i < b.tile_capacity)
                    b.tiles[tiles + tile.exclusive + i] =
                        (static_cast<std::uint32_t>(i * directory::kDenseTileRows) << directory::kExpertBits) | static_cast<std::uint32_t>(e);
            tiles += tile.total;
        }
        __syncthreads();

        const int listed = b.slots < b.experts ? b.slots : b.experts;
        for (int i = lane; i < listed; i += Threads)
            if (i >= active) b.active_experts[i] = -1;
        if (b.tiles)
            for (int i = lane; i < b.tile_capacity; i += Threads)
                if (i >= tiles) b.tiles[i] = directory::kUnusedEntry;
        for (int slot = lane; slot < b.slots; slot += Threads)
            if (slot >= routes)
            {
                b.grouped_tokens[slot] = 0;
                b.grouped_weights[slot] = 0.0f;
            }

        for (int first = 0; first < b.slots; first += Threads)
        {
            const int slot = first + lane;
            const int expert = slot < b.slots ? b.expert(slot) : -1;
            s.chunk[lane] = expert;
            __syncthreads();
            if (expert >= 0)
            {
                int to = s.cursors[expert];
                for (int earlier = 0; earlier < lane; ++earlier) to += s.chunk[earlier] == expert ? 1 : 0;
                b.grouped_tokens[to] = slot / b.top_k;
                b.grouped_weights[to] = b.weight_of_slot[slot];
                b.grouped_of_slot[slot] = to;
            }
            __syncthreads(); // The cursors move only after every lane has read them.
            if (expert >= 0) atomicAdd(&s.cursors[expert], 1);
            __syncthreads();
        }
    }
#endif
} // namespace llaminar2::device_route_grouping

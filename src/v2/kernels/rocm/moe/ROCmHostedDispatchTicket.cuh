/**
 * @file ROCmHostedDispatchTicket.cuh
 * @brief HIP lowering of the original hosted dispatch ticket with exact outbound row work.
 *
 * Small tickets publish from the sole metadata/payload CTA. Larger tickets
 * use one bounded metadata CTA to authenticate the captured epoch, copy the
 * original live route metadata, and select the native hidden-copy node's
 * geometry. The original timeline edge follows whole-grid completion.
 */
#pragma once

#include "execution/moe/MoEOverlayHostedDispatchRows.h"

#include <hip/hip_runtime.h>

namespace llaminar2::moe_hosted_dispatch_rocm
{
    inline constexpr unsigned int kHostedDispatchThreads = 128u;
    inline constexpr std::uint64_t kHostedDispatchWarpMask = 0xffffffffffffffffull;

    /** @brief Pin the bank and row count already published by the transaction's original producers. */
    struct HostedDispatchPreparation
    {
        const std::int32_t *owners = nullptr; ///< Original request-acquired bank.
        std::uint64_t epoch = 0u;             ///< Exact immutable request epoch.
        std::int32_t rows = -1;               ///< Negative signals invalid input; zero is legitimate empty work.
    };

    /**
     * @brief Select the exact acquired placement, never the active (possibly newer) bank.
     * @param launch Immutable original packet producer binding.
     * @return Invalid preparation if the bank or live row count fails validation.
     */
    __device__ __forceinline__ HostedDispatchPreparation prepareHostedDispatch(
        const MoEOverlayHostedDispatchPackLaunch &launch) noexcept
    {
        const auto ticket = *launch.placement.ticket;
        const auto &bank = launch.placement.banks[ticket.selector & 1u];
        const auto rows = launch.routes.live_rows ? *launch.routes.live_rows : launch.routes.capacity;
        if (!ticket.epoch || !(ticket.selector >> 1u) || *bank.epoch != ticket.epoch ||
            rows < 0 || rows > launch.routes.capacity)
            return {};
        return {bank.route_participants, ticket.epoch, rows};
    }

    /**
     * @brief Publish the exact live prefix of the router planes, preserving every FP32 bit.
     * @param launch Original producer and mapped host views.
     * @param live_rows Checked number of original routed tokens.
     */
    __device__ __forceinline__ void copyHostedRouterMetadata(
        const MoEOverlayHostedDispatchPackLaunch &launch, std::int32_t live_rows) noexcept
    {
        const auto elements = static_cast<std::size_t>(live_rows) * launch.routes.top_k;
        for (auto i = static_cast<std::size_t>(threadIdx.x); i < elements; i += blockDim.x)
        {
            launch.published_experts[i] = launch.routes.experts[i];
            launch.published_weights[i] = launch.routes.weights[i];
        }
    }

    /**
     * @brief Copy only one selected row, vectorizing only an exact aligned FP32 prefix.
     * @param hidden Bound device source and original mapped destination.
     * @param row Original token coordinate selected by the acquired bank.
     */
    __device__ __forceinline__ void copyHostedHiddenRow(
        const MoEOverlayHostedDispatchRows &hidden, std::int32_t row) noexcept
    {
        const auto offset = static_cast<std::size_t>(row) * hidden.width;
        const auto *const source = hidden.source + offset;
        auto *const destination = hidden.destination + offset;
        const bool aligned = ((reinterpret_cast<std::uintptr_t>(source) |
                               reinterpret_cast<std::uintptr_t>(destination)) & (alignof(uint4) - 1u)) == 0u;
        const auto vectors = aligned ? static_cast<std::uint32_t>(hidden.width) / 4u : 0u;
        for (auto i = threadIdx.x; i < vectors; i += blockDim.x)
            reinterpret_cast<uint4 *>(destination)[i] = reinterpret_cast<const uint4 *>(source)[i];
        for (auto column = static_cast<std::uint32_t>(4u * vectors) + threadIdx.x;
             column < static_cast<std::uint32_t>(hidden.width); column += blockDim.x)
            hidden.copyWord(row, column);
    }

    /** @brief Serial one-row CTA's exact live-metadata and CPU-consumption decision. */
    struct HostedDispatchSingleRowScratch
    {
        int live;
        bool needed;
    };

    /** @brief One CTA-joined system release of the authenticated publication word. */
    __device__ __forceinline__ void storeHostedDispatchSignal(uint64_t *signal, uint64_t value) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> reference(*signal);
        reference.store(value, ::cuda::memory_order_release);
#elif defined(__HIP_DEVICE_COMPILE__)
        __hip_atomic_store(signal, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
        *signal = value;
#endif
    }

    /**
     * @brief Publish an exact-width one-row packet from one original transaction CTA.
     * @param launch Complete original single-row binding validated by the caller.
     * @param scratch This CTA's exclusive publication scratch.
     */
    __device__ __forceinline__ void publishSingleHostedDispatchRow(
        const MoEOverlayHostedDispatchPackLaunch &launch, HostedDispatchSingleRowScratch &scratch)
    {
        auto &live = scratch.live;
        auto &needed = scratch.needed;
        if (threadIdx.x == 0u)
        {
            const auto preparation = prepareHostedDispatch(launch);
            auto decision = MoEOverlaySharedRowDecision::Invalid;
            if (preparation.rows >= 0)
                decision = selectMoEOverlayHostedDispatchRow(launch.routes, preparation.owners,
                    preparation.epoch, 0, launch.consumers, launch.consumer_count);
            live = decision == MoEOverlaySharedRowDecision::Invalid ? -1 : preparation.rows;
            needed = decision == MoEOverlaySharedRowDecision::Needed;
            *launch.published_live_rows = live; // Invalid ticket is fatal at the original CPU acquire.
            *launch.published_epoch = live < 0 ? 0u : preparation.epoch;
        }
        __syncthreads();
        if (live > 0) copyHostedRouterMetadata(launch, live);
        if (needed) copyHostedHiddenRow(launch.hidden, 0);
        __syncthreads();
        if (threadIdx.x == 0u)
            storeHostedDispatchSignal(launch.publication.signal, launch.publication.value);
    }

    /** @brief One CTA owns selection until its complete order and CPU metadata have been written. */
    template<unsigned Threads> struct HostedDispatchSelectionScratch
    {
        static_assert(Threads > 0u && Threads % 32u == 0u);
        const std::int32_t *owners;
        std::uint64_t epoch;
        std::int32_t live;
        unsigned warpCounts[Threads / 32u];
        unsigned base;
    };

    /**
     * @brief Build the original stable CPU-demanded directory without scheduling or publishing the payload.
     * @param launch Original CAP/epoch/live-row binding and CPU-owned ticket aliases.
     * @param scratch Exclusive CTA control backing. The original owner joins before reusing it.
     */
    template<unsigned Threads>
    __device__ __forceinline__ void buildHostedDispatchDirectory(const MoEOverlayHostedDispatchPackLaunch &launch,
        HostedDispatchSelectionScratch<Threads> &scratch)
    {
        auto &owners = scratch.owners;
        auto &epoch = scratch.epoch;
        auto &live = scratch.live;
        auto &warp_counts = scratch.warpCounts;
        auto &base = scratch.base;
        if (threadIdx.x == 0u)
        {
            const auto preparation = prepareHostedDispatch(launch);
            owners = preparation.owners;
            epoch = preparation.epoch;
            live = preparation.rows;
            base = 0u;
        }
        __syncthreads();
        bool invalid = live < 0;
        const auto lane = threadIdx.x & 31u;
        const auto warp = threadIdx.x >> 5u;
        for (std::size_t first = 0; !invalid && first < static_cast<std::size_t>(live);
             first += Threads)
        {
            const auto coordinate = first + threadIdx.x;
            const auto decision = coordinate < static_cast<std::size_t>(live)
                ? selectMoEOverlayHostedDispatchRow(launch.routes, owners, epoch,
                    static_cast<std::int32_t>(coordinate), launch.consumers, launch.consumer_count)
                : MoEOverlaySharedRowDecision::Unneeded;
            invalid = __syncthreads_or(decision == MoEOverlaySharedRowDecision::Invalid);
            if (invalid) break;
            const auto lanes = __ballot_sync(kHostedDispatchWarpMask, decision == MoEOverlaySharedRowDecision::Needed);
            if (lane == 0u) warp_counts[warp] = __popc(lanes);
            __syncthreads();
            if (decision == MoEOverlaySharedRowDecision::Needed)
            {
                auto count_before = base + __popc(lanes & ((1u << lane) - 1u));
                for (auto w = 0u; w < warp; ++w) count_before += warp_counts[w];
                launch.hidden.selected[count_before + 1u] = static_cast<std::int32_t>(coordinate);
            }
            __syncthreads(); // All warps consume the old base before the next tile.
            if (threadIdx.x == 0u)
                for (auto count : warp_counts) base += count;
            __syncthreads();
        }
        if (!invalid) copyHostedRouterMetadata(launch, live);
        if (threadIdx.x == 0u)
        {
            const auto blocks = invalid ? 0u : base;
            launch.hidden.selected[0] = static_cast<std::int32_t>(blocks);
            *launch.published_live_rows = invalid ? -1 : live;
            *launch.published_epoch = invalid ? 0u : epoch;
        }
    }
} // namespace llaminar2::moe_hosted_dispatch_rocm

/**
 * @file ROCmDeepSeekV4PackedDecodeExperts.cuh
 * @brief Participant-local native M1 expert work for DeepSeek-V4 post-attention (HIP).
 *
 * The original runtime bank remains the placement authority. Each local tile
 * consumes one selected source triple and writes the original FP32 router
 * slot. A shared expert is an independent unweighted output, not a synthetic
 * extra router entry. A hosted nonlocal slot is filled separately by the
 * original CPU return; the local expert phase never touches its bytes.
 * The HIP twin also carries the sparse IQ tables that decode the K32
 * activation tiles (CUDA grids own those tables implicitly).
 */
#pragma once

#include "kernels/rocm/moe/ROCmResidentDecodeRoutes.cuh"
#include "kernels/rocm/moe/ROCmOriginalFloatingExpertDot.cuh"
#include "kernels/rocm/moe/ROCmResidentPackedExpertDecode.cuh"
#include "kernels/rocm/gemm/ROCmResidentGroupedExpertTiles.cuh"
#include "ROCmDeepSeekV4PostAttentionCommit.cuh"
#include <hip/hip_cooperative_groups.h>

namespace llaminar2::deepseek4::rocm::post_attention
{
    namespace expert = ::llaminar2::rocm::moe;

    /** @brief Stable per-slot activation scratch from the original decode workspace. */
    struct PackedDecodeExpertRows
    {
        std::int8_t *codes;
        float *scales;
        int intermediate;
        float operandLimit;
    };

    /** @brief Original unweighted shared projection, or no shared branch when its output is null. */
    struct PackedDecodeSharedExpert
    {
        DeviceNativeQuantisedMatrixDesc gate, up, down;
        PackedDecodeExpertRows rows;
        float *output;
    };

    /** @brief One floating shared expert, without routing or a second descriptor owner. */
    struct FloatingDecodeSharedExpert
    {
        DeviceMoEFloatingMatrixDesc gate, up, down;
        DeviceMoEWeightFormat format;
        float operandLimit;
        float *gateScratch, *upScratch, *output;
    };

    /** @brief Original floating shared decode Gate/Up and Down inside the retained whole-layer grid. */
    __device__ __forceinline__ void publishFloatingDecodeShared(const FloatingDecodeSharedExpert &a,
        const float *hidden, cooperative_groups::grid_group grid)
    {
        namespace warp = device_moe_floating_warp;
        using expert::original_floating::projectWarp;
        static_assert(static_cast<unsigned>(warp::threads) == expert::kResidentExpertDecodeThreads);
        // Every subgroup owns a complete original column tree. Unused tail
        // columns need neither scratch nor block-wide rendezvous.
        const auto start = blockIdx.x * warp::columns_per_block + threadIdx.x / warp::width;
        const auto stride = gridDim.x * warp::columns_per_block;
        const bool owner = threadIdx.x % warp::width == 0u;
        for (auto col = start; col < static_cast<unsigned>(a.gate.n); col += stride)
        {
            const auto v = projectWarp<true>(a.gate, a.up, static_cast<int>(col), a.format,
                [&](int k) { return hidden[k]; });
            if (owner)
            {
                a.gateScratch[col] = v.first;
                a.upScratch[col] = v.second;
            }
        }
        grid.sync();
        for (auto col = start; col < static_cast<unsigned>(a.down.n); col += stride)
        {
            const auto v = projectWarp<false>(a.down, {}, static_cast<int>(col), a.format, [&](int k) {
                return device_swiglu_contract::swigluValue(a.gateScratch[k], a.upScratch[k], a.operandLimit);
            });
            if (owner)
                // The original floating grouped call has one weight of 1.
                a.output[col] = device_fp32_contract::add(0.0f, device_fp32_contract::multiply(1.0f, v.first));
        }
        grid.sync();
    }

    /** @brief Original per-slot floating Gate/Up rows, dead after the original ordered Down fold. */
    struct FloatingDecodeRoutedRows
    {
        float *gate, *up;
        int intermediate;
        float operandLimit;
    };

    /** @brief HIP-owned exact row and distinct original local/shared FP32 destinations. */
    struct PackedDecodeExperts
    {
        expert::ResidentDecodeRoutes routes;
        const float *hidden;
        int width;
        std::int8_t *hiddenCodes;
        float *hiddenScales;
        PackedDecodeExpertRows routed;
        float *canonical;
        PackedDecodeSharedExpert shared;
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @return Original router slot of this compact local-work ordinal. */
    __device__ __forceinline__ int localDecodeSlot(unsigned mask, unsigned ordinal)
    {
        for (auto i = 0u; i < ordinal; ++i) mask &= mask - 1u;
        if (!mask) __builtin_trap();
        return __ffs(static_cast<int>(mask)) - 1;
    }

    /** @brief Publish the sole original Q8 hidden row only if an actual native expert consumes it. */
    __device__ __forceinline__ void packDecodeExpertHidden(const PackedDecodeExperts &a)
    {
        const auto lane = threadIdx.x & 31u;
        const auto first = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
        const auto stride = (gridDim.x * blockDim.x) >> 5u;
        for (auto p = first; p < static_cast<unsigned>(a.width / 32); p += stride)
            expert::publishResidentExpertK32(a.hidden[p * 32u + lane], a.hiddenCodes + p * 32u, a.hiddenScales + p, lane);
    }

    /**
     * @brief Execute just the actual decode GPU experts in the resident post-attention grid.
     * @param a Original acquired routing ledger, scratch, input and destinations.
     * @param scratch CTA-exclusive ordered partials; reused only after all previous readers join.
     * @param grid Caller already joined the original local-only decode route plan.
     * @details Outbound dispatch is allowed to be in-flight. The local program
     * has no CPU completion dependency until the separate return/fold phase.
     */
    template<bool Hosted, bool PackedRoutes = true>
    __device__ __forceinline__ void publishPackedDecodeExperts(const PackedDecodeExperts &a,
        const PreweightedFFNCommit &commit, expert::ResidentExpertDecodeScratch &scratch,
        cooperative_groups::grid_group grid)
    {
        scratch.iq3s = a.tables.iq3s;
        scratch.iq3xxs = a.tables.iq3xxs;
        scratch.iq2s = a.tables.iq2s;
        scratch.iq2xs = a.tables.iq2xs;
        scratch.iq2xxs = a.tables.iq2xxs;
        scratch.iq1s = a.tables.iq1s;
        const auto mask = PackedRoutes ? expert::residentDecodeLocalSlots(a.routes) : 0u;
        const auto locals = static_cast<unsigned>(__popc(mask));
        const bool shared = a.shared.output != nullptr;
        if constexpr (!Hosted && PackedRoutes)
            if (locals != static_cast<unsigned>(a.routes.topK)) __builtin_trap();
        if (!locals && !shared) return;
        packDecodeExpertHidden(a);
        grid.sync();
        const auto routedTiles = static_cast<unsigned>(a.routed.intermediate / 32);
        const auto sharedTiles = shared ? static_cast<unsigned>(a.shared.rows.intermediate / 32) : 0u;
        const auto gateLocalWork = locals * routedTiles;
        for (auto tile = blockIdx.x; tile < gateLocalWork + sharedTiles; tile += gridDim.x)
        {
            if (tile < gateLocalWork)
            {
                const auto slot = localDecodeSlot(mask, tile / routedTiles);
                const auto offset = static_cast<std::size_t>(slot) * a.routed.intermediate;
                const auto *const gate = expert::residentDecodeLocalProjection(a.routes, slot, expert::ResidentDecodeProjection::Gate);
                const auto *const up = expert::residentDecodeLocalProjection(a.routes, slot, expert::ResidentDecodeProjection::Up);
                if (gate->n != a.routed.intermediate || gate->k != a.width) __builtin_trap();
                expert::publishResidentPackedExpertDecodeGateUpTile(*gate, *up, a.hiddenCodes, a.hiddenScales,
                    static_cast<int>(tile % routedTiles * 32u), a.routed.operandLimit,
                    a.routed.codes + offset, a.routed.scales + offset / 32u, scratch);
            }
            else
            {
                if (a.shared.gate.n != a.shared.rows.intermediate || a.shared.gate.k != a.width) __builtin_trap();
                expert::publishResidentPackedExpertDecodeGateUpTile(a.shared.gate, a.shared.up,
                    a.hiddenCodes, a.hiddenScales, static_cast<int>((tile - gateLocalWork) * 32u),
                    a.shared.rows.operandLimit, a.shared.rows.codes, a.shared.rows.scales, scratch);
            }
        }
        grid.sync();
        const auto downTiles = static_cast<unsigned>(a.width / 32), localDownWork = locals * downTiles;
        // A hosted continuation must expose full canonical slot products to
        // the CPU return join. A device-only layer instead owns all products
        // for its column stripe and folds them before a route can leave CTA.
        const auto sharedStart = Hosted ? localDownWork : 0u;
        const auto allDownWork = sharedStart + (shared ? downTiles : 0u);
        for (auto tile = blockIdx.x; tile < allDownWork; tile += gridDim.x)
        {
            const int column = static_cast<int>(tile % downTiles * 32u);
            if (Hosted && tile < localDownWork)
            {
                const auto slot = localDecodeSlot(mask, tile / downTiles);
                const auto offset = static_cast<std::size_t>(slot) * a.routed.intermediate;
                const auto *const down = expert::residentDecodeLocalProjection(a.routes, slot, expert::ResidentDecodeProjection::Down);
                if (down->n != a.width || down->k != a.routed.intermediate) __builtin_trap();
                expert::publishResidentPackedExpertDecodeDownTile(*down, a.routed.codes + offset, a.routed.scales + offset / 32u,
                    column, expert::ResidentExpertDecodeDownPublication::PreweightedRoute, a.routes.weights[slot],
                    a.canonical + static_cast<std::size_t>(slot) * a.width, scratch);
            }
            else
            {
                if (a.shared.down.n != a.width || a.shared.down.k != a.shared.rows.intermediate) __builtin_trap();
                expert::publishResidentPackedExpertDecodeDownTile(a.shared.down, a.shared.rows.codes, a.shared.rows.scales,
                    column, expert::ResidentExpertDecodeDownPublication::UnweightedShared, 0.f, a.shared.output, scratch);
            }
        }
        grid.sync();
        if constexpr (!Hosted && PackedRoutes)
        {
            for (auto tile = blockIdx.x; tile < downTiles; tile += gridDim.x)
            {
                const int column = static_cast<int>(tile * 32u);
                float sum = 0.0f;
                for (int slot = 0; slot < a.routes.topK; ++slot)
                {
                    const bool local = (mask & (1u << slot)) != 0u;
                    if (local)
                    {
                        const auto offset = static_cast<std::size_t>(slot) * a.routed.intermediate;
                        const auto *const down = expert::residentDecodeLocalProjection(a.routes, slot, expert::ResidentDecodeProjection::Down);
                        if (down->n != a.width || down->k != a.routed.intermediate) __builtin_trap();
                        // The Down leaf's partition input is dead by its
                        // final joined store. Its second plane owns this tile.
                        expert::publishResidentPackedExpertDecodeDownTile(*down, a.routed.codes + offset,
                            a.routed.scales + offset / 32u, column, expert::ResidentExpertDecodeDownPublication::PreweightedTile,
                            a.routes.weights[slot], scratch.second[0], scratch);
                    }
                    if (threadIdx.x < 32u)
                        sum = device_fp32_contract::add(sum, local ? scratch.second[0][threadIdx.x] : 0.0f);
                    __syncthreads();
                }
                if (threadIdx.x < 32u)
                {
                    const auto col = static_cast<std::size_t>(column) + threadIdx.x;
                    commitFoldedFFNColumn(commit, 0u, col, col, sum);
                }
            }
            grid.sync();
        }
    }

    /**
     * @brief Execute the original floating M1 route arithmetic inside the one resident post grid.
     * Each warp owns the original reduction tree of one column. The route
     * bank is published before this work and remains unchanged until the
     * completion boundary; the only mutable scratch is the original Gate/Up
     * row per live slot. Hosted returns consume exact weighted canonical
     * coordinates. Device-only Down folds in router order without a mirror.
     * @param a Original acquired route plan and immutable hidden row.
     * @param rows The admitted FP32 scratch geometry and original clamp.
     * @param commit Original routed/combined and HC column destinations.
     * @param grid Caller-owned cooperative group.
     */
    template<bool Hosted>
    __device__ __forceinline__ void publishFloatingDecodeRouted(const PackedDecodeExperts &a,
        const FloatingDecodeRoutedRows &rows, const PreweightedFFNCommit &commit, cooperative_groups::grid_group grid)
    {
        namespace warp = device_moe_floating_warp;
        using expert::original_floating::projectWarp;
        using Projection = expert::ResidentDecodeProjection;
        using expert::residentDecodeLocalFloatingProjection;
        const auto mask = expert::residentDecodeLocalSlots(a.routes);
        const auto locals = static_cast<unsigned>(__popc(mask));
        if constexpr (!Hosted)
            if (locals != static_cast<unsigned>(a.routes.topK)) __builtin_trap();
        if (!locals) return;
        const auto format = a.routes.expectedFormat;
        const auto lane = threadIdx.x % warp::width;
        const bool owner = lane == 0u;
        const auto worker = blockIdx.x * warp::columns_per_block + threadIdx.x / warp::width;
        const auto stride = gridDim.x * warp::columns_per_block;
        const auto intermediate = static_cast<unsigned>(rows.intermediate);
        const auto width = static_cast<unsigned>(a.width);
        for (auto item = worker; item < locals * intermediate; item += stride)
        {
            const auto slot = localDecodeSlot(mask, item / intermediate);
            const auto column = item % intermediate;
            const auto offset = static_cast<std::size_t>(slot) * intermediate;
            const auto &gate = *residentDecodeLocalFloatingProjection(a.routes, slot, Projection::Gate);
            const auto &up = *residentDecodeLocalFloatingProjection(a.routes, slot, Projection::Up);
            if (gate.n != rows.intermediate || up.n != rows.intermediate ||
                gate.k != a.width || up.k != a.width) __builtin_trap();
            const auto v = projectWarp<true>(gate, up, static_cast<int>(column), format, [&](int k) { return a.hidden[k]; });
            if (owner)
            {
                rows.gate[offset + column] = v.first;
                rows.up[offset + column] = v.second;
            }
        }
        grid.sync();
        const auto project = [&](int slot, unsigned column)
        {
            const auto &down = *residentDecodeLocalFloatingProjection(a.routes, slot, Projection::Down);
            if (down.n != a.width || down.k != rows.intermediate) __builtin_trap();
            const auto offset = static_cast<std::size_t>(slot) * intermediate;
            const auto dot = projectWarp<false>(down, {}, static_cast<int>(column), format, [&](int k) {
                return device_swiglu_contract::swigluValue(rows.gate[offset + k], rows.up[offset + k], rows.operandLimit);
            }).first;
            return device_fp32_contract::multiply(a.routes.weights[slot], dot);
        };
        if constexpr (Hosted)
        {
            for (auto item = worker; item < locals * width; item += stride)
            {
                const auto slot = localDecodeSlot(mask, item / width);
                const auto column = item % width;
                const auto term = project(slot, column);
                if (owner)
                    a.canonical[static_cast<std::size_t>(slot) * width + column] = device_fp32_contract::add(0.0f, term);
            }
        }
        else
        {
            for (auto column = worker; column < width; column += stride)
            {
                float sum = 0.0f;
                for (int slot = 0; slot < a.routes.topK; ++slot)
                {
                    const auto term = project(slot, column);
                    if (owner) sum = device_fp32_contract::add(sum, term);
                }
                if (owner) commitFoldedFFNColumn(commit, 0u, column, column, sum);
            }
        }
        grid.sync();
    }
}

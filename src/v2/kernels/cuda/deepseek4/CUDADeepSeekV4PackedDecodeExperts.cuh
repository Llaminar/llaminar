/**
 * @file CUDADeepSeekV4PackedDecodeExperts.cuh
 * @brief Participant-local native M1 expert work for DeepSeek-V4 post-attention.
 *
 * The original runtime bank remains the placement authority. Each local tile
 * consumes one selected source triple and writes the original FP32 router
 * slot. A shared expert is an independent unweighted output, not a synthetic
 * extra router entry. A hosted nonlocal slot is filled separately by the
 * original CPU return; the local expert phase never touches its bytes.
 */
#pragma once

#include "kernels/cuda/moe/CUDAResidentDecodeRoutes.cuh"
#include "kernels/cuda/moe/CUDAOriginalFloatingExpertDot.cuh"
#include "kernels/cuda/moe/CUDAResidentPackedExpertDecode.cuh"
#include "kernels/cuda/moe/CUDAMoENativeQuantisedDecodeHelpers.cuh"
#include "kernels/cuda/moe/CUDAExpertQ8Activation.cuh"
#include "CUDADeepSeekV4PostAttentionCommit.cuh"
#include <cooperative_groups.h>

namespace llaminar2::deepseek4::cuda::post_attention
{
    namespace expert = ::llaminar2::cuda::moe;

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

    struct FloatingSharedGateScratch
    {
        float gate[expert::original_floating::kThreads], up[expert::original_floating::kThreads];
    };

    /** @brief Original floating shared decode Gate/Up and Down inside the retained whole-layer grid. */
    __device__ __forceinline__ void publishFloatingDecodeShared(const FloatingDecodeSharedExpert &a,
        const float *hidden, FloatingSharedGateScratch &scratch, cooperative_groups::grid_group grid)
    {
        namespace warp = device_moe_floating_warp;
        using expert::original_floating::projectWarp;
        static_assert(static_cast<unsigned>(warp::threads) == expert::kResidentExpertDecodeThreads);
        // Every subgroup owns a complete original column tree. Unused tail
        // columns need neither scratch nor block-wide rendezvous.
        const auto start = blockIdx.x * warp::columns_per_block + threadIdx.x / warp::width;
        const auto stride = gridDim.x * warp::columns_per_block;
        const bool owner = threadIdx.x % warp::width == 0u;
        // Spread the narrow Gate/Up wave over the resident grid while keeping
        // the original 256-partition tree and each partition's K order.
        for (auto col = blockIdx.x; col < static_cast<unsigned>(a.gate.n); col += gridDim.x)
        {
            if (a.format == DeviceMoEWeightFormat::BF16 && a.gate.k == 4096)
            {
                // Stage the next BF16 weights in registers while the current
                // terms retire in the original per-lane FP32 FMA order.
                const unsigned t = threadIdx.x;
                const auto base = static_cast<std::size_t>(col) * a.gate.k;
                float g = 0.f, u = 0.f;
                const auto *gg = static_cast<const uint16_t *>(a.gate.data) + base;
                const auto *uu = static_cast<const uint16_t *>(a.up.data) + base;
                const auto load = [](const uint16_t *p) {
                    uint16_t w;
                    asm volatile("ld.global.u16 %0, [%1];" : "=h"(w) : "l"(p));
                    return w;
                };
                const auto expand = [](uint16_t w) { return __uint_as_float(unsigned(w) << 16); };
                auto gw = load(gg + t), uw = load(uu + t);
#pragma unroll 1
                for (unsigned k = t; k < t + 15u * 256u; k += 256u) {
                    auto gn = load(gg + k + 256u), un = load(uu + k + 256u);
                    const float x = hidden[k];
                    g = fmaf(x, expand(gw), g);
                    u = fmaf(x, expand(uw), u);
                    gw = gn; uw = un;
                }
                const float tail = hidden[t + 15u * 256u];
                g = fmaf(tail, expand(gw), g);
                u = fmaf(tail, expand(uw), u);
                scratch.gate[t] = g;
                scratch.up[t] = u;
                __syncthreads();
                // Warp zero performs precisely the original 128, 64, 32 tree
                // for its lane, then descends the original 16..1 tree by shuffle.
                if (t < 32u) {
                    const auto fold = [t](const float *x) {
                        const auto add = [](float left, float right) { return device_fp32_contract::add(left, right); };
                        const float a0 = add(add(x[t], x[t+128]), add(x[t+64], x[t+192]));
                        const float a1 = add(add(x[t+32], x[t+160]), add(x[t+96], x[t+224]));
                        float v = add(a0, a1);
#pragma unroll
                        for (int offset = 16; offset > 0; offset /= 2)
                            v = add(v, __shfl_down_sync(0xffffffffu, v, offset));
                        return v;
                    };
                    const float gv = fold(scratch.gate), uv = fold(scratch.up);
                    if (t == 0) a.gateScratch[col] = device_swiglu_contract::swigluValue(gv, uv, a.operandLimit);
                }
            }
            else
            {
                expert::original_floating::gateUp(hidden, a.gate, a.up, static_cast<int>(col),
                    a.format, scratch.gate, scratch.up, true);
                if (threadIdx.x == 0)
                    a.gateScratch[col] = device_swiglu_contract::swigluValue(
                        scratch.gate[0], scratch.up[0], a.operandLimit);
            }
            // No next column may overwrite the ordered tree before publication.
            __syncthreads();
        }
        grid.sync();
        for (auto col = start; col < static_cast<unsigned>(a.down.n); col += stride)
        {
            if (a.format == DeviceMoEWeightFormat::BF16 && a.down.k == 1024)
            {
                const int lane = threadIdx.x % 32u;
                const auto *weights = static_cast<const uint16_t *>(a.down.data) + col * 1024u + lane;
                const auto load = [](const uint16_t *p) {
                    uint16_t w;
                    asm volatile("ld.global.u16 %0, [%1];" : "=h"(w) : "l"(p));
                    return w;
                };
                float sums[8]{};
                uint16_t words[8];
#pragma unroll
                for (int p = 0; p < 8; ++p) words[p] = load(weights + 32 * p);
#pragma unroll 1
                for (int base = 0; base < 768; base += 256) {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const auto next = load(weights + base + 256 + 32 * p);
                        sums[p] = fmaf(a.gateScratch[base + lane + 32 * p], __uint_as_float(unsigned(words[p]) << 16), sums[p]);
                        words[p] = next;
                    }
                }
#pragma unroll
                for (int p = 0; p < 8; ++p)
                    sums[p] = fmaf(a.gateScratch[768 + lane + 32 * p], __uint_as_float(unsigned(words[p]) << 16), sums[p]);
                const auto reduced = warp::reduce(sums);
                if (owner)
                    // The original floating grouped call has one weight of 1.
                    a.output[col] = device_fp32_contract::add(0.0f, device_fp32_contract::multiply(1.0f, reduced));
            }
            else
            {
                const auto v = projectWarp<false>(a.down, {}, static_cast<int>(col), a.format,
                    [&](int k) { return a.gateScratch[k]; });
                if (owner)
                    // The original floating grouped call has one weight of 1.
                    a.output[col] = device_fp32_contract::add(0.0f, device_fp32_contract::multiply(1.0f, v.first));
            }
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

    /** @brief CUDA-owned exact row and distinct original local/shared FP32 destinations. */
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
        PeerPushBinding ffnSum; ///< Declared inline sum of the committed FFN partial; the next ingress receives it.
    };

    /** @return Original router slot of this compact local-work ordinal. */
    __device__ __forceinline__ int localDecodeSlot(unsigned mask, unsigned ordinal)
    {
        for (auto i = 0u; i < ordinal; ++i) mask &= mask - 1u;
        if (!mask) __trap();
        return __ffs(static_cast<int>(mask)) - 1;
    }

    /** @brief Publish the sole original Q8 hidden row only if an actual native expert consumes it. */
    __device__ __forceinline__ void packDecodeExpertHidden(const PackedDecodeExperts &a)
    {
        const auto lane = threadIdx.x & 31u;
        const auto first = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
        const auto stride = (gridDim.x * blockDim.x) >> 5u;
        for (auto p = first; p < static_cast<unsigned>(a.width / 32); p += stride)
            expert::publishExpertK32(a.hidden[p * 32u + lane], a.hiddenCodes + p * 32u, a.hiddenScales + p, lane);
    }

    /**
     * @brief CTA-exclusive expert scratch of the resident M1 post-attention grid.
     *
     * `tile` is the ordinary resident Gate/Up and Down tile scratch. `partitions`
     * is the K1024 Down panel: one bank per original router slot of a panel,
     * each holding the sixteen ordered two-packet partition partials of the
     * CTA's sixteen adjacent output columns. Staging a whole panel lets every
     * half-warp produce its partition for all panel routes before one CTA
     * join, instead of two joins per route. The owning union already reserves
     * a larger routing scratch, so the panel does not grow the kernel's static
     * shared memory.
     */
    struct PackedDecodeScratch
    {
        /** @brief Router slots staged per CTA join; DeepSeek-V4's whole top-k in one panel. */
        static constexpr unsigned kPanelRoutes = 6;
        static constexpr unsigned kPartitions = 16, kColumns = 16;
        expert::ResidentExpertDecodeScratch tile;
        float partitions[kPanelRoutes][kPartitions][kColumns];
    };

    /**
     * @brief Execute just the actual decode GPU experts in the resident post-attention grid.
     * @param a Original acquired routing ledger, scratch, input and destinations.
     * @param bank CTA-exclusive ordered partials; reused only after all previous readers join.
     * @param grid Caller already joined the original local-only decode route plan.
     * @details Outbound dispatch is allowed to be in-flight. The local program
     * has no CPU completion dependency until the separate return/fold phase.
     */
    enum class DecodeHiddenPublication { PackAndJoin, SharedGateFrontier };

    template<bool Hosted, bool PackedRoutes = true,
        DecodeHiddenPublication Hidden = DecodeHiddenPublication::PackAndJoin>
    __device__ __forceinline__ void publishPackedDecodeExperts(const PackedDecodeExperts &a,
        const PreweightedFFNCommit &commit, PackedDecodeScratch &bank,
        cooperative_groups::grid_group grid)
    {
        auto &scratch = bank.tile;
        const auto mask = PackedRoutes ? expert::residentDecodeLocalSlots(a.routes) : 0u;
        const auto locals = static_cast<unsigned>(__popc(mask));
        const bool shared = a.shared.output != nullptr;
        if constexpr (!Hosted && PackedRoutes)
            if (locals != static_cast<unsigned>(a.routes.topK)) __trap();
        if (!locals && !shared) return;
        if constexpr (Hidden == DecodeHiddenPublication::PackAndJoin)
        {
            packDecodeExpertHidden(a);
            grid.sync();
        }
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
                if (gate->n != a.routed.intermediate || gate->k != a.width) __trap();
                constexpr auto mx = kNativeQuantisedMXFP4Codebook;
                if (gate->codebook_id == mx && up->codebook_id == mx && a.width == 4096)
                {
                    if (!native_quantised_pair_shape_ok<mx>(*gate, *up, gate->n, gate->k)) __trap();
                    const unsigned lane = threadIdx.x % 32u, warp = threadIdx.x / 32u;
                    const unsigned start = (tile % routedTiles) * 32u;
                    float g = 0.f, u = 0.f;
#pragma unroll 1
                    for (unsigned base = 0; base < 16; base += 8) {
                        const unsigned k = (warp + base) * 8u;
                        float pg = 0.f, pu = 0.f;
                        const unsigned col = start + lane;
                        const auto gm = native_quantised_scale::metadataPlanes(*gate);
                        const auto um = native_quantised_scale::metadataPlanes(*up);
                        const auto load = [](const int4 *p) {
                            int4 v;
                            asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
                            return v;
                        };
                        auto gp = reinterpret_cast<const int4 *>(gate->payload) + k * gate->n + col;
                        auto uptr = reinterpret_cast<const int4 *>(up->payload) + k * up->n + col;
                        int4 gw = load(gp), uw = load(uptr);
                        const auto consume = [&](unsigned packet, int4 gword, int4 uword) {
                            const auto *codes = reinterpret_cast<const int *>(a.hiddenCodes + packet * 32u);
                            const float scale = a.hiddenScales[packet];
                            int groups[8];
                            decode_moe_native_quantised_packet<mx, NativeMoEDotOrder::PartitionPartial>(reinterpret_cast<const uint8_t *>(&gword), groups);
                            pg = __fadd_rn(pg, moe_native_quantised_block_contribution_rn<mx>(codes, groups, nullptr,
                                gm, native_quantised_scale::blockMajorAddress(gm, packet, col, gate->n), scale));
                            decode_moe_native_quantised_packet<mx, NativeMoEDotOrder::PartitionPartial>(reinterpret_cast<const uint8_t *>(&uword), groups);
                            pu = __fadd_rn(pu, moe_native_quantised_block_contribution_rn<mx>(codes, groups, nullptr,
                                um, native_quantised_scale::blockMajorAddress(um, packet, col, up->n), scale));
                        };
#pragma unroll 1
                        for (unsigned packet = k; packet < k + 7u; ++packet) {
                            gp += gate->n;
                            uptr += up->n;
                            int4 gn = load(gp), un = load(uptr);
                            consume(packet, gw, uw);
                            gw = gn;
                            uw = un;
                        }
                        consume(k + 7u, gw, uw);
                        scratch.first[warp][lane] = pg;
                        scratch.second[warp][lane] = pu;
                        __syncthreads();
                        if (!warp) {
#pragma unroll
                            for (unsigned part = 0; part < 8; ++part) {
                                g = moe_accumulate_rn(g, scratch.first[part][lane]);
                                u = moe_accumulate_rn(u, scratch.second[part][lane]);
                            }
                        }
                        __syncthreads();
                    }
                    if (!warp) expert::publishExpertDecodeSwiGLUK32(g, u,
                        a.routed.codes + offset + start, a.routed.scales + (offset + start) / 32u,
                        lane, a.routed.operandLimit);
                    __syncthreads();
                }
                else
                {
                    expert::publishResidentPackedExpertDecodeGateUpTile(*gate, *up, a.hiddenCodes, a.hiddenScales,
                        static_cast<int>(tile % routedTiles * 32u), a.routed.operandLimit,
                        a.routed.codes + offset, a.routed.scales + offset / 32u, scratch);
                }
            }
            else
            {
                if (a.shared.gate.n != a.shared.rows.intermediate || a.shared.gate.k != a.width) __trap();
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
                if (down->n != a.width || down->k != a.routed.intermediate) __trap();
                expert::publishResidentPackedExpertDecodeDownTile(*down, a.routed.codes + offset, a.routed.scales + offset / 32u,
                    column, a.routes.peer == expert::ResidentDecodePeer::MappedShard
                        ? expert::ResidentExpertDecodeDownPublication::UnweightedPartial
                        : expert::ResidentExpertDecodeDownPublication::PreweightedRoute, a.routes.weights[slot],
                    a.canonical + static_cast<std::size_t>(slot) * a.width, scratch);
            }
            else
            {
                if (a.shared.down.n != a.width || a.shared.down.k != a.shared.rows.intermediate) __trap();
                expert::publishResidentPackedExpertDecodeDownTile(a.shared.down, a.shared.rows.codes, a.shared.rows.scales,
                    column, expert::ResidentExpertDecodeDownPublication::UnweightedPartial, 0.f, a.shared.output, scratch);
            }
        }
        // Only Down tiles published above have cross-CTA readers. A layer
        // whose shared expert is produced elsewhere and whose routes fold
        // CTA-locally has nothing to rendezvous on here: its Gate/Up codes
        // were already joined by the grid barrier preceding the Down phase.
        if (allDownWork) grid.sync();
        if constexpr (!Hosted && PackedRoutes)
        {
            if (a.routed.intermediate == 1024)
            {
                // Arithmetic is unchanged: per route and column, sixteen
                // increasing two-packet partials are accumulated in partition
                // order, weighted exactly once, and the weighted routes are
                // added in original router-slot order. Only the CTA join
                // cadence differs: one panel of routes shares two joins.
                constexpr unsigned kPanel = PackedDecodeScratch::kPanelRoutes;
                static_assert(PackedDecodeScratch::kPartitions * PackedDecodeScratch::kColumns == expert::kResidentExpertDecodeThreads);
                static_assert(kPanel <= PackedDecodeScratch::kPartitions &&
                    kPanel * PackedDecodeScratch::kColumns <= sizeof(scratch.first) / sizeof(float));
                for (auto stripe = blockIdx.x; stripe < static_cast<unsigned>(a.width / 16); stripe += gridDim.x)
                {
                    const unsigned tid = threadIdx.x;
                    const unsigned part = tid / 16u, lane = tid % 16u;
                    const unsigned col = stripe * 16u + lane;
                    float total = 0.f;
                    for (int base = 0; base < a.routes.topK; base += static_cast<int>(kPanel))
                    {
                        const unsigned live = min(kPanel, static_cast<unsigned>(a.routes.topK - base));
#pragma unroll 1
                        for (unsigned local = 0; local < live; ++local)
                        {
                            const int slot = base + static_cast<int>(local);
                            const auto offset = static_cast<std::size_t>(slot) * a.routed.intermediate;
                            const auto *down = expert::residentDecodeLocalProjection(a.routes, slot, expert::ResidentDecodeProjection::Down);
                            if (down->n != a.width || down->k != a.routed.intermediate) __trap();
                            // K1024 retains sixteen ordered two-packet partials. Each half-warp
                            // owns one partition across 16 adjacent columns; reuse the native plane.
                            // Its partial stays in this route's bank until the panel join.
                            if (!native_quantised_desc_shape_ok_dynamic(*down, down->n, down->k)) __trap();
                            if (down->codebook_id == kNativeQuantisedMXFP4Codebook) {
                                constexpr auto mx = kNativeQuantisedMXFP4Codebook;
                                const unsigned k0 = 2u * part;
                                const auto *payload = reinterpret_cast<const int4 *>(down->payload) + k0 * down->n + col;
                                const auto load = [](const int4 *p) {
                                    int4 v;
                                    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
                                    return v;
                                };
                                const int4 first = load(payload), second = load(payload + down->n);
                                const auto metadata = native_quantised_scale::metadataPlanes(*down);
                                const auto contribution = [&](const int4 &v, unsigned k) {
                                    int groups[8];
                                    decode_moe_native_quantised_packet<mx, NativeMoEDotOrder::PartitionPartial>(
                                        reinterpret_cast<const uint8_t *>(&v), groups);
                                    return moe_native_quantised_block_contribution_rn<mx>(
                                        reinterpret_cast<const int *>(a.routed.codes + offset + k * 32u), groups,
                                        nullptr, metadata, native_quantised_scale::blockMajorAddress(metadata, k, col, down->n),
                                        a.routed.scales[offset / 32u + k]);
                                };
                                const float f = __fadd_rn(0.f, contribution(first, k0));
                                bank.partitions[local][part][lane] = __fadd_rn(f, contribution(second, k0 + 1u));
                            } else {
                                bank.partitions[local][part][lane] =
                                    native_quantised_dot_desc_range_dynamic<NativeMoEDotOrder::PartitionPartial>(
                                        *down, col, a.routed.codes + offset, a.routed.scales + offset / 32u,
                                        down->n, down->k, 2u * part, 2u * part + 2u);
                            }
                        }
                        __syncthreads();
                        // Half-warp `r` folds panel route `r`: the original
                        // partition order, then the single route weight.
                        if (part < live)
                        {
                            float row = 0.f;
#pragma unroll
                            for (unsigned k = 0; k < PackedDecodeScratch::kPartitions; ++k)
                                row = moe_accumulate_rn(row, bank.partitions[part][k][lane]);
                            scratch.first[part / 2u][(part % 2u) * 16u + lane] =
                                moe_weight_route_rn(a.routes.weights[base + static_cast<int>(part)], row);
                        }
                        // Retires every partition reader before a following
                        // panel may overwrite the banks, and publishes the
                        // weighted routes to the column owner.
                        __syncthreads();
                        if (!part)
                            for (unsigned r = 0; r < live; ++r)
                                total = device_fp32_contract::add(total, scratch.first[r / 2u][(r % 2u) * 16u + lane]);
                    }
                    if (!part) commitDecodeFFNColumn(commit, a.ffnSum, col, total, openDecodeFFNSum(a.ffnSum, col));
                }
                grid.sync();
                return;
            }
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
                        if (down->n != a.width || down->k != a.routed.intermediate) __trap();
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
                    commitDecodeFFNColumn(commit, a.ffnSum, col, sum, openDecodeFFNSum(a.ffnSum, col));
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
            if (locals != static_cast<unsigned>(a.routes.topK)) __trap();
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
                gate.k != a.width || up.k != a.width) __trap();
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
            if (down.n != a.width || down.k != rows.intermediate) __trap();
            const auto offset = static_cast<std::size_t>(slot) * intermediate;
            const auto dot = projectWarp<false>(down, {}, static_cast<int>(column), format, [&](int k) {
                return device_swiglu_contract::swigluValue(rows.gate[offset + k], rows.up[offset + k], rows.operandLimit);
            }).first;
            if constexpr (Hosted)
                if (a.routes.peer == expert::ResidentDecodePeer::MappedShard) return dot;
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
                if (owner) commitDecodeFFNColumn(commit, a.ffnSum, column, sum, openDecodeFFNSum(a.ffnSum, column));
            }
        }
        grid.sync();
    }
}

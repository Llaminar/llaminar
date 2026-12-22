/** @file CUDADeepSeekV4HopperDecodeExperts.cuh
 * @brief Device-local routed expert panels sharing the cooperative Hopper FFN grid.
 *
 * The route table is immutable from its publication through the fold. Each CTA
 * binds slot descriptors once and owns its partials across all six-slot panels.
 * Hosted and mapped experts have different ticket and publication boundaries.
 */
#pragma once
#include "CUDADeepSeekV4PackedDecodeExperts.cuh"

namespace llaminar2::deepseek4::cuda::post_attention
{
    // Native MXFP4 keeps paired high/low nibbles 16 channels apart. Reorder the
    // activation instead, so one signed byte permute can discard all opposite signs.
    // Neither integer magnitude subtotal can exceed 32 * 128 * 12.
    struct SignedPacketInput
    {
        unsigned reordered[8];
        __device__ __forceinline__ explicit SignedPacketInput(const int *x)
        {
            // Both Q8 banks are admitted at 16-byte alignment. Every
            // packet offset and every slot stride is a multiple of 32.
            const int4 a = reinterpret_cast<const int4 *>(x)[0];
            const int4 b = reinterpret_cast<const int4 *>(x)[1];
            const int first[4] = {a.x, a.y, a.z, a.w}, second[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                reordered[2 * j] = __byte_perm(first[j], second[j], 0x5140);
                reordered[2 * j + 1] = __byte_perm(first[j], second[j], 0x7362);
            }
        }
        __device__ __forceinline__ float apply(int4 packed, float scale, unsigned short primary) const
        {
            constexpr unsigned lo = 0x03020100u, hi = 0x0c080604u;
            const unsigned data[4] = {unsigned(packed.x), unsigned(packed.y), unsigned(packed.z), unsigned(packed.w)};
            int positive = 0, negative = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const unsigned idx = data[j / 2] >> ((j & 1) * 16);
                unsigned pos, neg;
                asm("prmt.b32 %0,%1,%2,%3;" : "=r"(pos) : "r"(lo), "r"(hi), "r"(idx));
                asm("prmt.b32 %0,%1,%2,%3;" : "=r"(neg) : "r"(lo), "r"(hi), "r"(idx ^ 0x8888u));
                positive = __dp4a(int(reordered[j]), int(pos), positive);
                negative = __dp4a(int(reordered[j]), int(neg), negative);
            }
            return ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<
                kNativeQuantisedMXFP4Codebook>(positive - negative, 0, scale, primary, 0, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
        }
    };

    /**
     * @brief CTA-exclusive expert scratch of the resident M1 post-attention grid.
     *
     * `tile` holds the general Gate/Up tile and the ordered weighted results.
     * `partitions` takes over the fast Gate/Up bank after the grid join:
     * one bank per live router slot holding sixteen K partitions across the
     * CTA's sixteen adjacent output columns. Staging a whole panel lets every
     * half-warp produce its partition for all panel routes before one CTA
     * join, instead of two joins per route. The owning union already reserves
     * a larger routing scratch, so the panel does not grow the kernel's static
     * shared memory.
     */
    struct HopperDecodeScratch
    {
        /** @brief Router slots staged per CTA join; DeepSeek-V4's whole top-k in one panel. */
        static constexpr unsigned kPanelRoutes = 6;
        static constexpr unsigned kPartitions = 16, kColumns = 16;
        expert::ResidentExpertDecodeScratch tile;
        union {
            float partitions[kPanelRoutes][kPartitions][kColumns];
            float gates[2][16][32];
        };
    };

    // A view, not a second placement table. Only the six-route, K1024,
    // all-MX panel uses these borrowed addresses, and only in this CTA.
    struct RelayDown
    {
        const int4 *payload;
        const std::uint16_t *primary;
    };
    struct BoundSlots
    {
        const DeviceNativeQuantisedMatrixDesc *desc[16][3];
        RelayDown down[6];
        unsigned mask, ready;
    };
    static_assert(sizeof(BoundSlots) <= 32 * 3 * sizeof(void *) + 8);

    /** @brief Publish the placement address and the checked Down operands once per slot.
     * The original plan join releases these cells to warp zero of every CTA.
     * The routed Gate/Up join retires them before shared Down takes the output.
     * Its FP32 base need not be pointer aligned; copy representations, not floats.
     */
    struct LocalRouteWave
    {
        using Row = const DeviceMoEExpertDescriptorView *;
        float *output;
        static constexpr int lanes = 16;
        static_assert(sizeof(Row) == 2 * sizeof(float) && sizeof(RelayDown) == 4 * sizeof(float));
        static_assert(lanes * 2 + 6 * 4 <= 4096);

        __device__ __forceinline__ void emit(const PackedDecodeExperts &a, int slot, Row row,
                                             const DeviceNativeQuantisedMatrixDesc &d) const
        {
            if (slot >= lanes) __trap();
            __builtin_memcpy(output + 2 * slot, &row, sizeof(row));
            if (a.routes.topK != 6 || a.routed.intermediate != 1024 || a.width != 4096) return;
            RelayDown relay{};
            if (d.codebook_id == kNativeQuantisedMXFP4Codebook)
            {
                if (!native_quantised_desc_shape_ok_dynamic(d, 4096, 1024) ||
                    (reinterpret_cast<std::uintptr_t>(d.payload) & 15u)) __trap();
                const auto planes = native_quantised_scale::metadataPlanes(d);
                if (planes.coded()) __trap();
                relay = {reinterpret_cast<const int4 *>(d.payload), planes.primary};
            }
            __builtin_memcpy(output + 2 * lanes + 4 * slot, &relay, sizeof(relay));
        }

        /** @brief Consume only live slots. An all-MX panel uses the checked operands;
         * any other codebook mix retains the complete per-slot arithmetic program. */
        __device__ __forceinline__ void bind(const PackedDecodeExperts &a, BoundSlots &bound) const
        {
            const int t = threadIdx.x;
            const bool live = t < a.routes.topK;
            bool used = false;
            if (live)
            {
                Row row;
                __builtin_memcpy(&row, output + 2 * t, sizeof(row));
                if (!row) __trap();
                bound.desc[t][0] = &row->gate;
                bound.desc[t][1] = &row->up;
                bound.desc[t][2] = &row->down;
                if (a.routes.topK == 6 && a.routed.intermediate == 1024 && a.width == 4096)
                {
                    RelayDown relay;
                    __builtin_memcpy(&relay, output + 2 * lanes + 4 * t, sizeof(relay));
                    bound.down[t] = relay;
                    used = relay.payload != nullptr;
                }
            }
            const auto mask = __ballot_sync(0xffffffffu, live);
            const auto mx = __ballot_sync(0xffffffffu, used);
            if (!t)
            {
                bound.mask = mask;
                bound.ready = mx == 63u;
            }
        }
    };

    // Four disjoint 16-byte transactions per K32 contribution pair: two
    // activation halves per packet. The original FP32 scales stay scalar.
    struct RelayPair
    {
        int4 w0, w1;
        std::uint16_t s0, s1;
        __device__ __forceinline__ void fetch(const RelayDown &plane, unsigned col, unsigned k)
        {
            constexpr auto mx = kNativeQuantisedMXFP4Codebook;
            const unsigned at = k * 4096u + col;
            w0 = plane.payload[at];
            w1 = plane.payload[at + 4096u];
            s0 = native_quantised_scale::loadStagedPrimary<mx>(plane.primary, at);
            s1 = native_quantised_scale::loadStagedPrimary<mx>(plane.primary, at + 4096u);
        }
        __device__ __forceinline__ float reduce(const PackedDecodeExpertRows &row, unsigned slot, unsigned k) const
        {
            const auto index = slot * 32u + k;
            const auto *codes = reinterpret_cast<const int *>(row.codes + index * 32u);
            const SignedPacketInput first(codes), second(codes + 8);
            const float f = __fadd_rn(0.f, first.apply(w0, row.scales[index], s0));
            return __fadd_rn(f, second.apply(w1, row.scales[index + 1], s1));
        }
    };
    /** @brief Issue three independent weight streams at a time; each lane still reduces two K32 packets. */
    __device__ __forceinline__ void relayPanel(const PackedDecodeExpertRows &row, const BoundSlots &bound,
                                               HopperDecodeScratch &bank, unsigned part, unsigned lane, unsigned col)
    {
        // Stage three unrelated routes together. No stripe walks a global
        // descriptor chain; the exact 16-way partials stay in router order.
        const unsigned k = part * 2u;
#pragma unroll 1
        for (unsigned base = 0; base < 6u; base += 3u)
        {
            RelayPair panel[3];
#pragma unroll
            for (unsigned r = 0; r < 3; ++r)
                panel[r].fetch(bound.down[base + r], col, k);
#pragma unroll
            for (unsigned r = 0; r < 3; ++r)
                bank.partitions[base + r][part][lane] = panel[r].reduce(row, base + r, k);
        }
    }

    /** @brief Compute local expert rows, release shared Down, and commit in original slot order.
     *
     * The grid join makes the completed SwiGLU rows visible to all stripes. The
     * callback uses the same CTA-to-column mapping as the final commit, so its
     * writes require a CTA release but no additional inter-CTA join.
     */
    template <class Joined>
    __device__ __forceinline__ void publishHopperDecodeExperts(const PackedDecodeExperts &a,
                                                               const PreweightedFFNCommit &commit,
                                                               HopperDecodeScratch &bank,
                                                               cooperative_groups::grid_group grid,
                                                               const BoundSlots &bound, Joined joined)
    {
        auto &scratch = bank.tile;
        const auto mask = bound.mask;
        const auto locals = static_cast<unsigned>(__popc(mask));
        // This entry has one prepared shared FP8 owner, never a second
        // packed shared expert. Its device-only route plan owns every slot.
        if (a.shared.output || locals != static_cast<unsigned>(a.routes.topK) || !locals ||
            a.routed.intermediate <= 0 || a.routed.intermediate % 32 || a.width != 4096)
            __trap();
        const auto routedTiles = static_cast<unsigned>(a.routed.intermediate / 32);
        const auto gateLocalWork = locals * routedTiles;
        for (auto tile = blockIdx.x; tile < gateLocalWork; tile += gridDim.x)
        {
            {
                const auto slot = localDecodeSlot(mask, tile / routedTiles);
                const auto offset = static_cast<std::size_t>(slot) * a.routed.intermediate;
                const auto *const gate = bound.desc[slot][0];
                const auto *const up = bound.desc[slot][1];
                if (gate->n != a.routed.intermediate || gate->k != a.width) __trap();
                constexpr auto mx = kNativeQuantisedMXFP4Codebook;
                if (gate->codebook_id == mx && up->codebook_id == mx && a.width == 4096)
                {
                    if (!native_quantised_pair_shape_ok<mx>(*gate, *up, gate->n, gate->k)) __trap();
                    const unsigned lane = threadIdx.x % 32u, warp = threadIdx.x / 32u;
                    const unsigned start = (tile % routedTiles) * 32u;
                    float g = 0.f, u = 0.f;
#pragma unroll 1
                    for (unsigned base = 0; base < 16; base += 8)
                    {
                        const unsigned k = (warp + base) * 8u;
                        float pg = 0.f, pu = 0.f;
                        const unsigned col = start + lane;
                        const auto gm = native_quantised_scale::metadataPlanes(*gate);
                        const auto um = native_quantised_scale::metadataPlanes(*up);
                        const auto load = [](const int4 *p) {
                            int4 v;
                            asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                         : "l"(p));
                            return v;
                        };
                        auto gp = reinterpret_cast<const int4 *>(gate->payload) + k * gate->n + col;
                        auto uptr = reinterpret_cast<const int4 *>(up->payload) + k * up->n + col;
                        int4 gw = load(gp), uw = load(uptr);
                        const auto consume = [&](unsigned packet, int4 gword, int4 uword) {
                            const auto *codes = reinterpret_cast<const int *>(a.hiddenCodes + packet * 32u);
                            const float scale = a.hiddenScales[packet];
                            const SignedPacketInput input(codes);
                            const auto gs = native_quantised_scale::loadBlockMetadata<mx>(
                                gm, native_quantised_scale::blockMajorAddress(gm, packet, col, gate->n));
                            const auto us = native_quantised_scale::loadBlockMetadata<mx>(
                                um, native_quantised_scale::blockMajorAddress(um, packet, col, up->n));
                            pg = __fadd_rn(pg, input.apply(gword, scale, gs.primary));
                            pu = __fadd_rn(pu, input.apply(uword, scale, us.primary));
                        };
#pragma unroll 2
                        for (unsigned packet = k; packet < k + 7u; ++packet)
                        {
                            gp += gate->n;
                            uptr += up->n;
                            int4 gn = load(gp), un = load(uptr);
                            consume(packet, gw, uw);
                            gw = gn;
                            uw = un;
                        }
                        consume(k + 7u, gw, uw);
                        bank.gates[0][warp + base][lane] = pg;
                        bank.gates[1][warp + base][lane] = pu;
                    }
                    __syncthreads();
                    if (!warp)
                    {
#pragma unroll
                        for (int part = 0; part < 16; ++part)
                        {
                            g = moe_accumulate_rn(g, bank.gates[0][part][lane]);
                            u = moe_accumulate_rn(u, bank.gates[1][part][lane]);
                        }
                    }
                    if (!warp)
                        expert::publishExpertDecodeSwiGLUK32(g, u, a.routed.codes + offset + start,
                                                             a.routed.scales + (offset + start) / 32u, lane,
                                                             a.routed.operandLimit);
                    __syncthreads();
                }
                else
                {
                    expert::publishResidentPackedExpertDecodeGateUpTile(
                        *gate, *up, a.hiddenCodes, a.hiddenScales, static_cast<int>(tile % routedTiles * 32u),
                        a.routed.operandLimit, a.routed.codes + offset, a.routed.scales + offset / 32u, scratch);
                }
            }
        }
        grid.sync(); // Both routed and shared SwiGLU inputs ready on every CTA.
        joined();
        // A release of the original shared FP8 Down tile precedes the
        // matching routed stripe. Both use the same 16-column CTA owner.
        const int packets = a.routed.intermediate / 32;
        constexpr int parts = HopperDecodeScratch::kPartitions;
        const int span = (packets + parts - 1) / parts;
        // At <=16 packets, one partition is exactly __fadd_rn(0, term).
        // Fold only real packets to match the narrow DecodeK32 recurrence.
        const int folds = min(parts, packets);
        constexpr unsigned kPanel = HopperDecodeScratch::kPanelRoutes;
        static_assert(HopperDecodeScratch::kPartitions * HopperDecodeScratch::kColumns ==
                      expert::kResidentExpertDecodeThreads);
        static_assert(kPanel <= HopperDecodeScratch::kPartitions &&
                      kPanel * HopperDecodeScratch::kColumns <= sizeof(scratch.first) / sizeof(float));
        for (auto stripe = blockIdx.x; stripe < static_cast<unsigned>(a.width / 16); stripe += gridDim.x)
        {
            const unsigned tid = threadIdx.x;
            const unsigned part = tid / 16u, lane = tid % 16u;
            const unsigned col = stripe * 16u + lane;
            const unsigned epoch = openDecodeFFNSum(a.ffnSum, stripe * 16u); // One lane covers the whole stripe.
            float total = 0.f;
            for (int base = 0; base < a.routes.topK; base += static_cast<int>(kPanel))
            {
                const unsigned live = min(kPanel, static_cast<unsigned>(a.routes.topK - base));
                if (bound.ready)
                {
                    static_assert(kPanel == 6);
                    relayPanel(a.routed, bound, bank, part, lane, col);
                }
                else
#pragma unroll 1
                    for (unsigned local = 0; local < live; ++local)
                    {
                        const int slot = base + static_cast<int>(local);
                        const auto offset = static_cast<std::size_t>(slot) * a.routed.intermediate;
                        const auto *down = bound.desc[slot][2];
                        if (down->n != a.width || down->k != a.routed.intermediate) __trap();
                        // K1024 retains sixteen ordered two-packet partials. Each half-warp
                        // owns one partition across 16 adjacent columns; reuse the native plane.
                        // Its partial stays in this route's bank until the panel join.
                        if (!native_quantised_desc_shape_ok_dynamic(*down, down->n, down->k)) __trap();
                        if (down->k == 1024 && down->codebook_id == kNativeQuantisedMXFP4Codebook)
                        {
                            constexpr auto mx = kNativeQuantisedMXFP4Codebook;
                            const unsigned k0 = 2u * part;
                            const auto *payload = reinterpret_cast<const int4 *>(down->payload) + k0 * down->n + col;
                            const auto load = [](const int4 *p) {
                                int4 v;
                                asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                                             : "l"(p));
                                return v;
                            };
                            const int4 first = load(payload), second = load(payload + down->n);
                            const auto metadata = native_quantised_scale::metadataPlanes(*down);
                            const auto contribution = [&](const int4 &v, unsigned k) {
                                const SignedPacketInput input(
                                    reinterpret_cast<const int *>(a.routed.codes + offset + k * 32u));
                                const auto ds = native_quantised_scale::loadBlockMetadata<mx>(
                                    metadata, native_quantised_scale::blockMajorAddress(metadata, k, col, down->n));
                                return input.apply(v, a.routed.scales[offset / 32u + k], ds.primary);
                            };
                            const float f = __fadd_rn(0.f, contribution(first, k0));
                            bank.partitions[local][part][lane] = __fadd_rn(f, contribution(second, k0 + 1u));
                        }
                        else
                        {
                            const int begin = static_cast<int>(part) * span;
                            const int end = min(packets, begin + span);
                            bank.partitions[local][part][lane] =
                                begin >= end
                                    ? 0.f
                                    : native_quantised_dot_desc_range_dynamic<NativeMoEDotOrder::PartitionPartial>(
                                          *down, col, a.routed.codes + offset, a.routed.scales + offset / 32u, down->n,
                                          down->k, begin, end);
                        }
                    }
                __syncthreads();
                // Half-warp `r` folds panel route `r`: the original
                // partition order, then the single route weight.
                if (part < live)
                {
                    float row = 0.f;
#pragma unroll
                    for (int k = 0; k < parts; ++k)
                        if (k < folds) row = moe_accumulate_rn(row, bank.partitions[part][k][lane]);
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
            if (!part) commitDecodeFFNColumn(commit, a.ffnSum, col, total, epoch);
        }
    }

}

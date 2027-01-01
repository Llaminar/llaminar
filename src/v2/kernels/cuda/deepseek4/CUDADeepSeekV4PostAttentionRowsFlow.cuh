/** @file CUDADeepSeekV4PostAttentionRowsFlow.cuh
 * @brief The post-attention dataflow for the two to six rows of one grouped target forward.
 *
 * A verifier row is an ordinary decode row. This kernel runs the jobs of postAttentionFlowKernel() for all rows in one launch and calls
 * its device functions unchanged, so every row gets the bits of serial decode. Each row has an argument image and a bank of its own
 * (an array of both, row after row); the event counters of the first bank serve all rows.
 *
 * What the rows share is the memory traffic. The router rows and the shared expert are read from HBM once: their blocks keep them in
 * shared memory and apply them to one row after the other. Stream update, ranking and packing exist once per row and run on separate
 * blocks at the same time. The routed half tiles are a list of (row, route, tile, half) jobs, dealt out to stripes and routers
 * (decode_flow::PostAttentionRowsSchedule). Routed Down runs per row on the stripes. The weights of the next row load while a row is computed.
 *
 * Requires what admitsPostAttentionFlow() requires, for every row. Included after CUDADeepSeekV4PostAttentionFlow.cuh.
 */
#pragma once
#include "CUDADeepSeekV4PostAttentionFlow.cuh"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace post_attention_rows
    {
        using namespace post_attention_flow;
        using Rows = decode_flow::PostAttentionRowsSchedule;
        constexpr unsigned Dealt = EventCount; ///< Counts half tiles behind the first one of every worker. Cleared like the events.
        constexpr unsigned DownDealt = Dealt + 1u;     ///< Counts the jobs of routed Down.
        constexpr unsigned SharedOut = DownDealt + 1u; ///< Stripes that have published the shared expert of every row.
        constexpr unsigned RowGates = SharedOut + 1u; ///< One event per row, in place of Gates: Up half tiles of that row.
        static_assert(RowGates + Rows::kMaxRows <= flow::Signals::kEvents);
        static_assert(Rows::kGrid == Schedule::kGrid && Rows::kStripes == kStripes && Rows::kRouters == kRouters && Rows::kPackers == kPackers);

        /** @brief Shared memory of one block: the slab of the one-row program, and what must outlive the reuse of its unions. */
        struct Scratch
        {
            Slab slab;
            float sharedOut[16];                 ///< Shared Down of the columns of this job, read back from the declared output.
            unsigned job, row;                   ///< Half tile of this block and the number of the next one, then the same for the jobs of Down: parked here while the expert math needs every register.
            unsigned side;                       ///< Which half of matrix and HalfTileRing::row belongs to `job`. The other one is the next job's.
            Pointers matrix[2];
        };
        static_assert(sizeof(Scratch) <= decode_flow::kSharedBytes);
        /**
         * @brief Two batches of routed Gate/Up weights, in place of the shared Gate/Up or the router rows once these are used up.
         *
         * A half tile is 128 packets by 32 columns, 68 KB in four batches. Loading one batch, computing it and only then requesting the next one took 18 us per
         * half tile, although neither the products nor the bytes need half of that. So one batch travels while the other one is computed, across tiles, too.
         */
        /** @brief Scratch for Routed Gate/Up: activations and partials only (payloads/exponents stream via direct __ldg). */
        struct HalfTileRing
        {
            struct { unsigned input[128][8]; float scale[128]; } row[2];
            float part[16][32];
        };
        static_assert(sizeof(HalfTileRing) <= sizeof(Slab::ring));
        __device__ __forceinline__ HalfTileRing &halfTiles(Slab &s) { return *reinterpret_cast<HalfTileRing *>(&s.ring); }
        /** @return First packet of batch @p batch for warp @p warp. Batches 0 and 1 fill the partials 0 to 7, batches 2 and 3 the others. */
        __device__ __forceinline__ unsigned firstPacket(unsigned batch, unsigned warp) { return (warp + (batch >> 1) * 8u) * 8u + (batch & 1u) * 4u; }
        /** @brief Direct __ldg read of 4 MXFP4 packets + exponents into registers (bypasses HalfTileRing smem round-trip). */
        __device__ __forceinline__ float addBatchDirect(const Pointers &matrix, unsigned first, const HalfTileRing &ring, unsigned side, unsigned batch, float sum)
        {
            const Plane w = plane(matrix);
            const unsigned t = threadIdx.x, warp = t >> 5, lane = t & 31u, k = firstPacket(batch, warp);
            const std::size_t off0 = std::size_t(k) * kMiddlePitch + first + lane;
            const std::size_t off1 = off0 + kMiddlePitch;
            const std::size_t off2 = off1 + kMiddlePitch;
            const std::size_t off3 = off2 + kMiddlePitch;
            const int4 p0 = __ldg(w.payload + off0);
            const int4 p1 = __ldg(w.payload + off1);
            const unsigned char e0 = __ldg(w.exponent + off0);
            const unsigned char e1 = __ldg(w.exponent + off1);
            sum = __fadd_rn(sum, contribution(ring.row[side].input[k], ring.row[side].scale[k], p0, e0));
            sum = __fadd_rn(sum, contribution(ring.row[side].input[k + 1u], ring.row[side].scale[k + 1u], p1, e1));
            const int4 p2 = __ldg(w.payload + off2);
            const int4 p3 = __ldg(w.payload + off3);
            const unsigned char e2 = __ldg(w.exponent + off2);
            const unsigned char e3 = __ldg(w.exponent + off3);
            sum = __fadd_rn(sum, contribution(ring.row[side].input[k + 2u], ring.row[side].scale[k + 2u], p2, e2));
            sum = __fadd_rn(sum, contribution(ring.row[side].input[k + 3u], ring.row[side].scale[k + 3u], p3, e3));
            return sum;
        }
        /** @brief Direct __ldg read of one routed Down matrix pair (bypasses s.ring[6] smem round-trip). */
        template <class Activations>
        __device__ __forceinline__ void downPartialDirect(const Activations &d, unsigned r, const Pointers &matrix, unsigned stripe, float (&to)[16][16])
        {
            const Plane w = plane(matrix);
            const unsigned part = threadIdx.x >> 4, lane = threadIdx.x & 15u, k = 2u * part;
            const std::size_t off0 = std::size_t(k) * 4096u + stripe * 16u + lane;
            const std::size_t off1 = off0 + 4096u;
            const int4 p0 = __ldg(w.payload + off0);
            const int4 p1 = __ldg(w.payload + off1);
            const unsigned char e0 = __ldg(w.exponent + off0);
            const unsigned char e1 = __ldg(w.exponent + off1);
            const float first = __fadd_rn(0.f, contribution(d.input[r][k], d.scale[r][k], p0, e0));
            to[part][lane] = __fadd_rn(first, contribution(d.input[r][k + 1u], d.scale[r][k + 1u], p1, e1));
        }
        /** @return @p sum plus the four packets of this thread, in ascending order. */
        /** @brief holdDownFrom(), but every warp copies what downPartial() reads in it. */
        __device__ __forceinline__ void holdDownOfWarp(const Pointers &matrix, unsigned stripe, Slab::Route &to)
        {
            const Plane w = plane(matrix);
            const unsigned t = threadIdx.x, c = t & 15u, row = 4u * (t >> 5) + (t & 31u);
#pragma unroll
            for (unsigned k = 2u * (t >> 4), i = 0; i < 2; ++i) held_columns::copy16(&to.payload[k + i][c], w.payload + std::size_t(k + i) * 4096u + stripe * 16u + c);
            if ((t & 31u) < 4u) held_columns::copy16(to.exponent[row], w.exponent + std::size_t(row) * 4096u + stripe * 16u);
            held_columns::closeGroup();
        }
        /** @brief The activations of one row for routed Down. */
        struct Activations
        {
            unsigned input[kRoutes][32][8];
            float scale[kRoutes][32];
        };
        static_assert(offsetof(Slab::Down, input) == offsetof(Activations, input) && offsetof(Slab::Down, scale) == offsetof(Activations, scale));
        /** @brief Slab::Down for several rows, where the shared weights were. The activations of even rows lie in `down`, those of odd rows in `odd`. */
        struct DownRows
        {
            Slab::Down down;
            Activations odd;
            Pointers routed[Rows::kMaxRows][kRoutes]; ///< Slab::routed and Slab::order of every row.
            unsigned order[Rows::kMaxRows][2 * kRoutes];
        };
        static_assert(sizeof(DownRows) <= sizeof(Slab::panel) + sizeof(Slab::sharedDown));
        __device__ __forceinline__ DownRows &downRows(Slab &s) { return *reinterpret_cast<DownRows *>(&s.down); }
        __device__ __forceinline__ Activations &activationsOf(Slab &s, unsigned row)
        {
            return row & 1u ? downRows(s).odd : *reinterpret_cast<Activations *>(&s.down);
        }
        __device__ __forceinline__ unsigned parkedWord(const unsigned &word)
        {
            unsigned v;
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&word))) : "memory");
            return v;
        }
        __device__ __forceinline__ unsigned parkedJob(const Scratch &s) { return parkedWord(s.job); }
        __device__ __forceinline__ shared_fp8::DecodeWave waveOf(const PackedDecodePostArguments &a, Bank &memory)
        {
            return {a.read.output, a.sharedFP8.gate.codes, a.sharedFP8.gate.scales, a.sharedFP8.down.codes, a.sharedFP8.down.scales,
                    memory.hiddenCodes, memory.hiddenFactors,
                    a.sharedFloating.gateScratch, a.sharedFloating.upScratch, a.sharedFloating.output, a.sharedFloating.operandLimit};
        }
        /** @brief Copy this stripe's shared Gate, Up and Down weights into shared memory. They serve every row. */
        __device__ __forceinline__ void holdShared(const PackedDecodePostArguments &a, unsigned stripe, Slab &s)
        {
            const unsigned t = threadIdx.x;
            const unsigned char *const gateUp = a.sharedFP8.gate.codes, *const down = a.sharedFP8.down.codes;
#pragma unroll
            for (unsigned part = 0; part < 4; ++part)
            {
#pragma unroll
                for (unsigned k = 0; k < 2; ++k)
                {
                    const unsigned row = 2u * part + k; // 8 KB per part
                    held_columns::copy16(s.early.gateUp[row] + t * 16u, gateUp + (std::size_t(stripe) * 8u + row) * 4096u + t * 16u);
                }
                held_columns::closeGroup();
                held_columns::awaitAllBut<0>();
            }
#pragma unroll
            for (unsigned k = 0; k < 4; ++k)
                held_columns::copy16(s.sharedDown[k * 4u + t / 64u] + t % 64u * 16u, down + (std::size_t(stripe) * 16u + k * 4u + t / 64u) * 1024u + t % 64u * 16u);
            held_columns::closeGroup();
        }

        /**
         * @tparam Experts PlacedExperts for verifier rows, StaticExpertTable for the rows of a draft block.
         * @param table One argument image per row. @param banks One bank per row; the counters and the launch number of the first serve all.
         * @param rows Rows of this launch, 1 to Rows::kMaxRows.
         */
        template <class Experts, bool Hosted = false, bool Wide = false>
        __device__ __forceinline__ void execute(const PackedDecodePostArguments *table, Bank *banks, unsigned rows, Scratch &rs,
            pa::HostedTicketScratch<decode_flow::kThreads> *hostedScratch = nullptr)
        {
            Slab &s = rs.slab;
            const unsigned t = threadIdx.x, b = decode_flow::logicalBlock(blockIdx.x, Rows::kGrid);
            flow::require([&] {
                return rows && rows <= (Wide ? decode_flow::kMaxWideBodyRows : Rows::kMaxRows) && admitsPostAttentionArguments(table[0], gridDim.x) && (Experts::kPlaced || !table[0].routes.selection.hashTable);
            });
            const unsigned tag = flow::launchTag(banks[0].signals);
            const flow::Phase phase{banks[0].signals, tag};
            if (!t)
            {
                s.ticket[0] = b;
                s.ticket[1] = tag;
                rs.job = b - Rows::kFirstStripe; // huge for block zero, which has no job
            }
            phase.arrive(Opened);

            const bool stripeBlock = b >= Rows::kFirstStripe && b < Rows::kFirstRouter, routerBlock = b >= Rows::kFirstRouter && b < Rows::kFirstSingle;
            const unsigned stripe = b - Rows::kFirstStripe;
            const bool streamBlock = stripeBlock && stripe < residual::kWorkers * rows;
            // ---- weights that this block needs whatever the routers decide. A block that updates streams first has no room for them yet.
            if (stripeBlock && !streamBlock) holdShared(table[0], stripe, s);
            else if (routerBlock) holdRouterRows(table[0].routerGate, (b - Rows::kFirstRouter) * kRowsPerRouter, s);
            // ---- residual streams, 32 blocks per row (wave-looped when rows > kMaxRows)
            if (streamBlock)
            {
                if constexpr (!Wide)
                {
                    const unsigned row = stripe / residual::kWorkers, worker = stripe % residual::kWorkers;
                    const auto &a = table[row];
                    residual::update(a.output.hc, static_cast<const float *>(a.mix.floatingWeights), worker, s.residual, residual::Arriving{a.output.sum, a.output.hc.block});
                    residual::mix(banks[row].residual, tag, worker, s.residual);
                    residual::collapse(a.read, banks[row].residual, tag, worker, s.residual);
                    phase.arrive(Hidden);
                }
                else
                {
#pragma unroll 1
                    for (unsigned row = (parked(s, 0) - Rows::kFirstStripe) / residual::kWorkers; row < rows; row += Rows::kMaxRows)
                    {
                        const unsigned worker = (parked(s, 0) - Rows::kFirstStripe) % residual::kWorkers;
                        const auto &a = table[row];
                        residual::update(a.output.hc, static_cast<const float *>(a.mix.floatingWeights), worker, s.residual, residual::Arriving{a.output.sum, a.output.hc.block});
                        residual::mix(banks[row].residual, tag, worker, s.residual);
                        residual::collapse(a.read, banks[row].residual, tag, worker, s.residual);
                        phase.arrive(Hidden);
                    }
                }
                holdShared(table[0], parked(s, 0) - Rows::kFirstStripe, s);
            }
            // ---- router: the held rows score one row after the other
            if (routerBlock)
            {
                float gain[16];
#pragma unroll
                for (unsigned j = 0; j < 16; ++j) gain[j] = table[0].read.gain[t + 256u * j];
                phase.await(Hidden, residual::kWorkers * rows);
#pragma unroll 1
                for (unsigned row = 0; row < rows; ++row)
                    scoreRows(table[row].read, gain, (b - Rows::kFirstRouter) * kRowsPerRouter, banks[row], tag, s);
            }
            // ---- single jobs that somebody waits for (wave-looped when rows > kMaxRows)
            if (b >= Rows::kFirstSingle)
            {
                const unsigned single = b - Rows::kFirstSingle, kind = single / Rows::kMaxRows, baseRow = single % Rows::kMaxRows;
                const auto runEarlySingle = [&](unsigned row) {
                    const auto &a = table[row];
                    if (kind == Rows::kRanker)
                    {
                        if (!Experts::kPlaced || !a.routes.selection.hashTable) rank<Experts>(a, banks[row], tag, s);
                        else if constexpr (Experts::kPlaced) rankGeneral(a, banks[row], tag, s);
                        if constexpr (Experts::kPlaced)
                            if (!threadIdx.x && reinterpret_cast<unsigned long long>(rank_experts::plan_body::acquire(a.experts.routes).source) != s.bank) __trap();
                        phase.arrive(Ranked);
                    }
                    else if (kind < Rows::kCoefficients)
                    {
                        const unsigned packer = kind - Rows::kFirstPacker;
                        float gain[4];
#pragma unroll
                        for (unsigned i = 0; i < 4; ++i) gain[i] = a.read.gain[(packer * 8u + (t >> 5)) * 128u + (t & 31u) + i * 32u];
                        phase.await(Hidden, residual::kWorkers * rows);
                        packHidden(a, banks[row], gain, packer, s);
                        phase.arrive(Packed);
                    }
                };
                if (kind < Rows::kKinds)
                {
                    if constexpr (!Wide)
                    {
                        if (baseRow < rows) runEarlySingle(baseRow);
                    }
                    else
                    {
#pragma unroll 1
                        for (unsigned row = baseRow; row < rows; row += Rows::kMaxRows) runEarlySingle(row);
                    }
                }
            }
            // ---- shared Gate/Up of every row, from the weights that the stripe holds
            if (stripeBlock)
            {
                phase.await(Packed, kPackers * rows);
                held_columns::awaitAllBut<0>();
                __syncthreads();
                const unsigned col = (parked(s, 0) - Rows::kFirstStripe) * 8u;
const auto request = [&](unsigned row) {
                    const auto wave = waveOf(table[row], banks[row]);
                    return requestHeld<4096>(wave.activationCodes, wave.activationScales, wave.gateUpExponents + (col / 64u) * 32u);
                };
                auto next = request(0u);
#pragma unroll 1
                for (unsigned row = 0; row < rows; ++row)
                {
                    // The next row travels while this one is multiplied.
                    const auto own = next;
                    if (row + 1u < rows) next = request(row + 1u);
                    const auto wave = waveOf(table[row], banks[row]);
                    projectHeld<4096>(s.panel, own, s.early.gateUp, (col & 64u ? wave.up : wave.gate) + (col / 128u) * 64u + col % 64u);
                }
                flow::Phase{banks[0].signals, parked(s, 1)}.arrive(SharedGates);
            }
            if constexpr (Hosted)
            {
                // All blocks have completed residual/router/rank/pack and shared Gate/Up.
                // Publish the mapped ticket now so CPU hosted experts run in parallel with
                // local GPU routed Gate/Up, shared Down, and routed Down.
                auto grid = cooperative_groups::this_grid();
                grid.sync();
                pa::publishHostedTicket(table[0].ticket.outbound, *hostedScratch, grid);
            }
            // ---- routed Gate/Up: job j is half (j & 1) of tile (j >> 1) % kTiles of row j / kJobsPerRow. The first job of a worker is its number, the
            // others are dealt out in ascending order: stripes have more to do besides than routers. Who computes a tile does not change it, and an Up
            // half only waits for a Gate half that was dealt out before it.
            if (stripeBlock || routerBlock)
            {
                if (routerBlock) phase.await(Packed, kPackers * rows);
                const auto job = [&](unsigned ahead) { return ahead ? parkedWord(rs.row) : parkedJob(rs); };
                const auto side = [&](unsigned ahead) { return parkedWord(rs.side) ^ ahead; };
                const auto exists = [&](unsigned ahead) { return job(ahead) < rows * Rows::kJobsPerRow; };
                const auto prepare = [&](unsigned ahead) { // Activations and matrix of this job or of the next one.
                    if (!exists(ahead)) return;
                    const unsigned row = job(ahead) / Rows::kJobsPerRow, half = job(ahead) % Rows::kJobsPerRow;
                    auto &to = halfTiles(s).row[side(ahead)];
                    const HiddenPart own = requestHidden(table[row]);
                    stagePacket(own.half, threadIdx.x & 1u, to.input[threadIdx.x >> 1]);
                    if (threadIdx.x < 128u) to.scale[threadIdx.x] = own.scale;
                    learnWhere(banks[row], half >> 6, 1u, half & 1u, parked(s, 1), &rs.matrix[side(ahead)]);
                };
                __syncthreads();
                if (!t) rs.side = 0u;
                __syncthreads();
                prepare(0u);
#pragma unroll 1
                while (exists(0u))
                {
                    {
                        float sum = 0.f;
                        const unsigned firstCol = (job(0u) % Rows::kJobsPerRow >> 1 & 31u) * 32u;
#pragma unroll 1
                        for (unsigned batch = 0; batch < 4u; ++batch)
                        {
                            unsigned next = 0u;
                            if (!batch && !threadIdx.x)
                                next = Rows::kWorkers + atomicAdd(flow::Phase{banks[0].signals, parked(s, 1)}.counter(Dealt), 1u);
                            sum = addBatchDirect(rs.matrix[side(0u)], firstCol, halfTiles(s), side(0u), batch, sum);
                            if (batch & 1u)
                            {
                                halfTiles(s).part[(threadIdx.x >> 5) + (batch >> 1) * 8u][threadIdx.x & 31u] = sum;
                                sum = 0.f;
                            }
                            if (!batch && !threadIdx.x) rs.row = next;
                            if (batch == 1u)
                            {
                                __syncthreads();
                                prepare(1u);
                            }
                        }
                    }
                    __syncthreads(); // All partials are complete.
                    float own = 0.f;
                    if (t < 32u)
#pragma unroll
                        for (int part = 0; part < 16; ++part) own = ::moe_accumulate_rn(own, halfTiles(s).part[part][t]);
                    const unsigned done = parkedJob(rs), row = done / Rows::kJobsPerRow, half = done % Rows::kJobsPerRow, tag = parked(s, 1);
                    const unsigned tile = half >> 1, which = half & 1u, route = tile >> 5, first = (tile & 31u) * 32u;
                    if (t < 32u)
                    {
                        if (!which) flow::send(banks[row].gate[tile] + t, tag, own);
                        else
                        {
                            float gate[1];
                            flow::collect(gate, tag, [&](unsigned) { return banks[row].gate[tile] + t; });
                            const auto &routed = table[row].experts.routed;
                            const std::size_t offset = std::size_t(route) * 1024u + first;
                            rank_experts::publishExpertDecodeSwiGLUK32(gate[0], own, routed.codes + offset, routed.scales + offset / 32u, int(t), routed.operandLimit);
                        }
                    }
                    if (which) flow::Phase{banks[0].signals, tag}.arrive(Wide ? RowGates : (RowGates + row));
                    else __syncthreads();
                    if (!t)
                    {
                        rs.job = rs.row;
                        rs.side ^= 1u;
                    }
                    __syncthreads();
                    if (done < Rows::kWorkers && parked(s, 0) < Rows::kFirstRouter)
                    {
                        // Shared Down of every row. Its activations were ready before the first half tile was. At the end it would delay the last stripes.
                        flow::Phase{banks[0].signals, parked(s, 1)}.await(SharedRow, rows);
const auto request = [&](unsigned row) {
                            const auto wave = waveOf(table[row], banks[row]);
                            const shared_fp8::SharedDownInput live(wave.gate);
                            return requestHeld<1024>(live.codes, live.scales, wave.downExponents + ((parked(s, 0) - Rows::kFirstStripe) * 16u / 128u) * 8u);
                        };
                        auto next = request(0u);
#pragma unroll 1
                        for (unsigned row = 0; row < rows; ++row)
                        {
                            const auto own = next;
                            if (row + 1u < rows) next = request(row + 1u);
                            projectHeld<1024>(s.panel, own, s.sharedDown, table[row].sharedFloating.output + (parked(s, 0) - Rows::kFirstStripe) * 16u);
                        }
                        flow::Phase{banks[0].signals, parked(s, 1)}.arrive(SharedOut); // Any worker may sum these columns.
                    }
                }
                held_columns::awaitAllBut<0>();
            }
            // ---- single jobs complete before Down so all 396 blocks (not just 342) run Routed Down jobs
            if (parked(s, 0) >= Rows::kFirstSingle)
            {
                const unsigned single = parked(s, 0) - Rows::kFirstSingle, kind = single / Rows::kMaxRows, baseRow = single % Rows::kMaxRows, tag = parked(s, 1);
                const flow::Phase phase{banks[0].signals, tag};
                __syncthreads();
                const auto runLateSingle = [&](unsigned row) {
                    const auto &a = table[row];
                    if (kind == Rows::kSwiGLU)
                    {
                        phase.await(SharedGates, kStripes);
                        const auto waveCtx = waveOf(a, banks[row]);
                        const shared_fp8::SharedDownInput live(waveCtx.gate);
                        packSharedRow(waveCtx, live);
                        phase.arrive(SharedRow);
                    }
                    if (kind == Rows::kCoefficients)
                    {
                        residual::finish(a.read, banks[row].residual, tag, a.mix.output, s.fold);
                        if (a.output.sum.endpoints) ::llaminar2::cuda::inline_rank_sum::retire(a.output.sum, 4096u);
                        phase.arrive(Coefficients);
                        phase.await(Hidden, residual::kWorkers * rows);
                        residual::publishHidden(a.read, banks[row].residual, s.fold[0]);
                    }
                    if constexpr (Experts::kPlaced)
                    if (kind == Rows::kClerk)
                    {
                        phase.await(Ranked, rows);
                        const auto held = rank_experts::plan_body::acquire(a.experts.routes);
                        rank_experts::plan_body::publishWarps(a.experts.routes, held, s.selected, [](int, const void *, const auto &) {});
                    }
                };
                if (kind < Rows::kKinds)
                {
                    if constexpr (!Wide)
                    {
                        if (baseRow < rows) runLateSingle(baseRow);
                    }
                    else
                    {
#pragma unroll 1
                        for (unsigned row = baseRow; row < rows; row += Rows::kMaxRows) runLateSingle(row);
                    }
                }
                if (single == Rows::kRanker * Rows::kMaxRows) // the ranker of the first row
                {
                    phase.await(Opened, Rows::kGrid);
                    phase.close();
                }
            }
            // ---- routed Down and the sum of the FFN: all resident blocks participate (396 vs 342: +15.8% active blocks/SM)
            {
                const auto job = [&](unsigned ahead) { return parkedWord(ahead ? rs.row : rs.job); };
                const auto side = [&](unsigned ahead) { return parkedWord(rs.side) ^ ahead; };
                const auto exists = [&](unsigned ahead) { return job(ahead) < rows * Rows::kDownJobsPerRow; };
                const auto deal = [&] { return atomicAdd(flow::Phase{banks[0].signals, parked(s, 1)}.counter(DownDealt), 1u); };
                __syncthreads();
                if constexpr (!Wide)
                {
                    if (const unsigned row = t / (4u * kRoutes), word = t % (4u * kRoutes); row < rows)
                        reinterpret_cast<unsigned *>(downRows(s).routed[row])[word] = flow::collectWord(banks[row].where[word >> 2][2] + (word & 3u), parked(s, 1));
                    if (const unsigned row = t / (2u * kRoutes), word = t % (2u * kRoutes); row < rows)
                        downRows(s).order[row][word] = flow::collectWord(banks[row].order + word, parked(s, 1)); // Sent long ago.
                }
                if (!t)
                {
                    rs.job = deal();
                    rs.side = 0u;
                }
                __syncthreads();
                // The sums of the attention outputs use the same communicators. Their retirement, which precedes Coefficients, opens the exchanges of these sums.
                flow::Phase{banks[0].signals, parked(s, 1)}.awaitBoth(SharedOut, kStripes, Coefficients, rows);
                if constexpr (Wide)
                    flow::Phase{banks[0].signals, parked(s, 1)}.await(RowGates, rows * kTiles);
                if (exists(0u))
                {
                    if constexpr (!Wide)
                        flow::Phase{banks[0].signals, parked(s, 1)}.await(RowGates + Rows::downRow(job(0u)), kTiles);
                    storeRouted(requestRouted(table[Rows::downRow(job(0u))]), activationsOf(s, 0u));
                }
#pragma unroll 1
                while (exists(0u))
                {
                    if (!t) rs.row = deal();
                    __syncthreads();
                    const auto turns = [&] { return exists(1u) && Rows::downRow(job(1u)) != Rows::downRow(job(0u)); };
                    if constexpr (!Wide)
                        if (turns()) flow::Phase{banks[0].signals, parked(s, 1)}.await(RowGates + Rows::downRow(job(1u)), kTiles);
                    {
                        const unsigned curRow = Rows::downRow(job(0u)), curStripe = Rows::downColumn(job(0u)) / 16u;
                        const float shared = t < 16u ? table[curRow].sharedFloating.output[curStripe * 16u + t] : 0.f;
                        if (t < 16u) rs.sharedOut[t] = shared;
                        if constexpr (!Wide)
                        {
#pragma unroll 1
                            for (unsigned r = 0; r < kRoutes; ++r)
                                downPartialDirect(activationsOf(s, side(0u)), r, downRows(s).routed[curRow][r], curStripe, s.down.part[r]);
                        }
                        else
                        {
                            const unsigned curTag = parked(s, 1);
                            if (t < 4u * kRoutes)
                                reinterpret_cast<unsigned *>(downRows(s).routed[0])[t] = flow::collectWord(banks[curRow].where[t >> 2][2] + (t & 3u), curTag);
                            if (t < 2u * kRoutes)
                                downRows(s).order[0][t] = flow::collectWord(banks[curRow].order + t, curTag);
                            __syncthreads();
#pragma unroll 1
                            for (unsigned r = 0; r < kRoutes; ++r)
                                downPartialDirect(activationsOf(s, side(0u)), r, downRows(s).routed[0][r], curStripe, s.down.part[r]);
                        }
                        if (turns()) storeRouted(requestRouted(table[Rows::downRow(job(1u))]), activationsOf(s, side(1u)));
                    }
                    __syncthreads(); // foldRoutes() reads the partials of all warps.
                    const float routed = foldRoutes(s.down, downRows(s).order[Wide ? 0u : Rows::downRow(job(0u))]);
                    const auto &a = table[Rows::downRow(job(0u))];
                    const unsigned epoch = pa::openDecodeFFNSum(a.experts.ffnSum, Rows::downColumn(job(0u)));
                    if (t < 16u)
                    {
                        const unsigned column = Rows::downColumn(job(0u)) + t;
                        if constexpr (!Hosted)
                        {
                            const float combined = a.terminal.shared ? __fadd_rn(rs.sharedOut[t], routed) : routed;
                            a.terminal.routed[column] = routed;
                            a.terminal.combined[column] = combined;
                            if (a.terminal.trunk.output) // One card: the FFN output goes straight into the streams.
                                cuda_detail::publishHCColumn(a.terminal.trunk, 0u, static_cast<int>(column), combined);
                            if (a.experts.ffnSum.endpoints) ::llaminar2::cuda::inline_rank_sum::send(a.experts.ffnSum, column, combined, epoch);
                        }
                        else
                        {
                            // Keep only local routed fragment until CPU hosted contributions arrive and fold.
                            a.terminal.routed[column] = routed;
                        }
                    }
                    __syncthreads(); // The next job refills the partials.
                    if (!t)
                    {
                        if (turns()) rs.side ^= 1u;
                        rs.job = rs.row;
                    }
                    __syncthreads();
                }
                held_columns::awaitAllBut<0>();
            }
            if constexpr (Hosted)
            {
                // Join CPU hosted canonical routes, fold in exact serial router order, then retire the borrowed bank.
                auto grid = cooperative_groups::this_grid();
                pa::materializeHostedTicket(table[0].ticket.inbound, *hostedScratch, grid);
                for (unsigned row = 0; row < rows; ++row)
                    pa::commitPreweightedFFN(table[row].terminal, 1u, grid);
                pa::retireHostedTicket(table[0].ticket.inbound, grid);
            }
        }
    }

#if !defined(LLAMINAR_DSV4_GROUPED_POST_TU)
    /** @brief postAttentionFlowKernel() for the rows of one grouped target forward, three blocks per SM. */
    __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void postAttentionRowsFlowKernel(const __grid_constant__ PackedDecodePostRowTable table,
        decode_flow::PostAttentionBank *banks, unsigned rows)
    {
        visitGrid<GridRegion::Post>(table.row[0].visit, rows);
        __shared__ post_attention_rows::Scratch scratch;
        post_attention_rows::execute<post_attention_flow::PlacedExperts, false>(table.row, banks, rows, scratch);
    }
    /** @brief postAttentionFlowKernel() for 9..32 rows with global-memory table pointer (no 32 KB param cap), single persistent launch. */
    __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void postAttentionWideRowsFlowKernel(
        const PackedDecodePostArguments *table, decode_flow::PostAttentionBank *banks, unsigned rows)
    {
        visitGrid<GridRegion::Post>(table[0].visit, rows);
        __shared__ post_attention_rows::Scratch scratch;
        post_attention_rows::execute<post_attention_flow::PlacedExperts, false, true>(table, banks, rows, scratch);
    }
    /** @brief The same for the rows of a DSpark draft block, whose whole experts lie in a static table. */
    __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void postAttentionDraftRowsFlowKernel(const __grid_constant__ PackedDecodePostRowTable table,
        decode_flow::PostAttentionBank *banks, unsigned rows)
    {
        __shared__ post_attention_rows::Scratch scratch;
        post_attention_rows::execute<post_attention_flow::StaticExpertTable, false>(table.row, banks, rows, scratch);
    }
    /** @brief The same for hosted GPU+CPU expert tiers (stateless mapped ticket transport, no host sync). */
    __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void postAttentionHostedRowsFlowKernel(const __grid_constant__ PackedDecodePostRowTable table,
        decode_flow::PostAttentionBank *banks, unsigned rows)
    {
        static_assert(sizeof(pa::HostedTicketScratch<decode_flow::kThreads>) <= sizeof(post_attention_flow::Slab::ring),
            "HostedTicketScratch must fit inside the overlaid ring bank");
        visitGrid<GridRegion::Post>(table.row[0].visit, rows);
        __shared__ post_attention_rows::Scratch scratch;
        // Overlay hosted ticket scratch onto the ring bank (disjoint lifetimes across grid.sync()).
        auto *hostedScratch = reinterpret_cast<pa::HostedTicketScratch<decode_flow::kThreads> *>(&scratch.slab.ring);
        post_attention_rows::execute<post_attention_flow::PlacedExperts, true>(table.row, banks, rows, scratch, hostedScratch);
    }
#endif
}
}

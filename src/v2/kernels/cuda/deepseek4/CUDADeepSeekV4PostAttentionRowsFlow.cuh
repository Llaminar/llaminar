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
 * (decode_flow::PostAttentionRowsSchedule). Routed Down runs per row on the stripes, after the shared expert of all rows.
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
        static_assert(Rows::kGrid == Schedule::kGrid && Rows::kStripes == kStripes && Rows::kRouters == kRouters && Rows::kPackers == kPackers);

        /** @brief Shared memory of one block: the slab of the one-row program, and what must outlive the reuse of its unions. */
        struct Scratch
        {
            Slab slab;
            float sharedOut[Rows::kMaxRows][16]; ///< Shared Down of every row. The routed Down of the first row overwrites the panel that computed them.
            unsigned job;                        ///< Next half tile of this block: parked here while the expert math needs every register.
        };
        static_assert(sizeof(Scratch) <= decode_flow::kSharedBytes);

        __device__ __forceinline__ unsigned parkedJob(const Scratch &s)
        {
            unsigned v;
            asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&s.job))) : "memory");
            return v;
        }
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
         * @tparam Experts PlacedExperts for verifier rows, StaticHalves for the rows of a draft block.
         * @param table One argument image per row. @param banks One bank per row; the counters and the launch number of the first serve all.
         * @param rows Rows of this launch, 1 to Rows::kMaxRows.
         */
        template <class Experts>
        __device__ __forceinline__ void execute(const PackedDecodePostArguments *table, Bank *banks, unsigned rows, Scratch &rs)
        {
            Slab &s = rs.slab;
            const unsigned t = threadIdx.x, b = decode_flow::logicalBlock(blockIdx.x, Rows::kGrid);
            {
                const auto &a = table[0];
                const auto &h = a.read;
                if (gridDim.x != Rows::kGrid || !rows || rows > Rows::kMaxRows || h.hc != 4 || h.hidden != 4096 || h.head || !h.gain ||
                    a.mix.kind != native_projection::DecodeKind::F32 || a.mix.reduction != 16384 || a.mix.columns != 24 ||
                    a.routes.selection.experts != int(kExperts) || a.routes.selection.topK != int(kRoutes) || a.experts.routed.intermediate != 1024 ||
                    a.experts.width != 4096 || !a.sharedFloating.output || a.experts.shared.output || (reinterpret_cast<std::uintptr_t>(a.routerGate) & 15u))
                    cuda_detail::invalidDeviceState();
                if (!Experts::kPlaced && (a.routes.selection.hashTable || a.expertHalf > 1u)) cuda_detail::invalidDeviceState();
            }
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
            // ---- residual streams, 32 blocks per row
            if (streamBlock)
            {
                const unsigned row = stripe / residual::kWorkers, worker = stripe % residual::kWorkers;
                const auto &a = table[row];
                residual::update(a.output.hc, static_cast<const float *>(a.mix.floatingWeights), worker, s.residual, residual::Arriving{a.output.sum, a.output.hc.block});
                residual::mix(banks[row].residual, tag, worker, s.residual);
                residual::collapse(a.read, banks[row].residual, tag, worker, s.residual);
                phase.arrive(Hidden);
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
            // ---- single jobs that somebody waits for
            if (b >= Rows::kFirstSingle)
            {
                const unsigned single = b - Rows::kFirstSingle, kind = single / Rows::kMaxRows, row = single % Rows::kMaxRows;
                if (kind < Rows::kKinds && row < rows)
                {
                    const auto &a = table[row];
                    if (kind == Rows::kRanker)
                    {
                        if (!Experts::kPlaced || !a.routes.selection.hashTable) rank<Experts>(a, banks[row], tag, s);
                        else if constexpr (Experts::kPlaced) rankGeneral(a, banks[row], tag, s);
                        // All checks of the bank, now that nobody waits for them.
                        if constexpr (Experts::kPlaced)
                            if (!threadIdx.x && reinterpret_cast<unsigned long long>(rank_experts::plan_body::acquire(a.experts.routes).source) != s.bank) __trap();
                        phase.arrive(Ranked);
                    }
                    else if (kind < Rows::kSwiGLU)
                    {
                        const unsigned packer = kind - Rows::kFirstPacker;
                        float gain[4];
#pragma unroll
                        for (unsigned i = 0; i < 4; ++i) gain[i] = a.read.gain[(packer * 8u + (t >> 5)) * 128u + (t & 31u) + i * 32u];
                        phase.await(Hidden, residual::kWorkers * rows);
                        packHidden(a, banks[row], gain, packer, s);
                        phase.arrive(Packed);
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
#pragma unroll 1
                for (unsigned row = 0; row < rows; ++row)
                {
                    const auto wave = waveOf(table[row], banks[row]);
                    projectHeld<4096>(s.panel, wave.activationCodes, wave.activationScales, s.early.gateUp, wave.gateUpExponents + (col / 64u) * 32u,
                                      (col & 64u ? wave.up : wave.gate) + (col / 128u) * 64u + col % 64u);
                }
                flow::Phase{banks[0].signals, parked(s, 1)}.arrive(SharedGates);
            }
            // ---- routed Gate/Up: job j is half (j & 1) of tile (j >> 1) % kTiles of row j / kJobsPerRow
            if (stripeBlock || routerBlock)
            {
                if (routerBlock) phase.await(Packed, kPackers * rows);
#pragma unroll 1
                for (;;)
                {
                    const unsigned job = parkedJob(rs);
                    if (job >= rows * Rows::kJobsPerRow) break;
                    {
                        const unsigned row = job / Rows::kJobsPerRow, half = job % Rows::kJobsPerRow;
                        stageHidden(requestHidden(table[row]), s.early.expert);
                        learnWhere(banks[row], half >> 6, 1u, half & 1u, parked(s, 1), &s.own);
                    }
                    const float own = halfTile<Experts::kPitch>(plane(s.own), (parkedJob(rs) % Rows::kJobsPerRow >> 1 & 31u) * 32u, s.early.expert, [](unsigned) {});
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
                    if (which) flow::Phase{banks[0].signals, tag}.arrive(Gates);
                    else __syncthreads();
                    if (!t) rs.job = done + Rows::kWorkers;
                    __syncthreads();
                }
            }
            // ---- Down and the sum of the FFN, row after row
            if (parked(s, 0) >= Rows::kFirstStripe && parked(s, 0) < Rows::kFirstRouter)
            {
                const flow::Phase phase{banks[0].signals, parked(s, 1)};
                __syncthreads();
                // The sums of the attention outputs use the same communicators. Their retirement, which precedes Coefficients, opens the exchanges of these sums.
                phase.awaitBoth(SharedRow, rows, Coefficients, rows);
#pragma unroll 1
                for (unsigned row = 0; row < rows; ++row)
                {
                    const unsigned stripe = parked(s, 0) - Rows::kFirstStripe;
                    const auto wave = waveOf(table[row], banks[row]);
                    const shared_fp8::SharedDownInput live(wave.gate);
                    projectHeld<1024>(s.panel, live.codes, live.scales, s.sharedDown, wave.downExponents + (stripe * 16u / 128u) * 8u, rs.sharedOut[row]);
                }
                phase.await(Gates, kTiles * rows);
#pragma unroll 1
                for (unsigned row = 0; row < rows; ++row)
                {
                    const unsigned stripe = parked(s, 0) - Rows::kFirstStripe, tag = parked(s, 1);
                    const auto &a = table[row];
                    stageRouted(a, s.down);
                    if (t < 4u * kRoutes) reinterpret_cast<unsigned *>(s.routed)[t] = flow::collectWord(banks[row].where[t >> 2][2] + (t & 3u), tag);
                    if (t < 2u * kRoutes) s.order[t] = flow::collectWord(banks[row].order + t, tag); // Sent long ago.
                    __syncthreads();
#pragma unroll 1
                    for (unsigned r = 0; r < kRoutes; ++r) holdDown(r, stripe, s);
                    const float routed = routedDown(s);
                    const unsigned epoch = pa::openDecodeFFNSum(a.experts.ffnSum, stripe * 16u);
                    if (t < 16u)
                    {
                        const unsigned column = stripe * 16u + t;
                        const float shared = rs.sharedOut[row][t], combined = a.terminal.shared ? __fadd_rn(shared, routed) : routed;
                        a.sharedFloating.output[column] = shared;
                        a.terminal.routed[column] = routed;
                        a.terminal.combined[column] = combined;
                        if (a.terminal.trunk.output) // One card: the FFN output goes straight into the streams.
                            cuda_detail::publishHCColumn(a.terminal.trunk, 0u, static_cast<int>(column), combined);
                        if (a.experts.ffnSum.endpoints) ::llaminar2::cuda::inline_rank_sum::send(a.experts.ffnSum, column, combined, epoch);
                    }
                    __syncthreads(); // The next row refills the ring and the activations.
                }
            }
            // ---- single jobs that nobody waits for at once
            if (parked(s, 0) >= Rows::kFirstSingle)
            {
                const unsigned single = parked(s, 0) - Rows::kFirstSingle, kind = single / Rows::kMaxRows, row = single % Rows::kMaxRows, tag = parked(s, 1);
                const flow::Phase phase{banks[0].signals, tag};
                __syncthreads();
                if (kind < Rows::kKinds && row < rows)
                {
                    const auto &a = table[row];
                    if (kind == Rows::kSwiGLU)
                    {
                        phase.await(SharedGates, kStripes);
                        const auto wave = waveOf(a, banks[row]);
                        const shared_fp8::SharedDownInput live(wave.gate);
                        packSharedRow(wave, live);
                        phase.arrive(SharedRow);
                    }
                    if (kind == Rows::kCoefficients)
                    {
                        residual::finish(a.read, banks[row].residual, tag, a.mix.output, s.fold);
                        if (a.output.sum.endpoints) ::llaminar2::cuda::inline_rank_sum::retire(a.output.sum, 4096u);
                        phase.arrive(Coefficients);
                        phase.await(Hidden, residual::kWorkers * rows); // The readers normalize the row themselves; the declared output follows here.
                        residual::publishHidden(a.read, banks[row].residual, s.fold[0]);
                    }
                    if constexpr (Experts::kPlaced)
                    if (kind == Rows::kClerk)
                    {
                        // Checks and records of the choice, beside the expert math. A failed check traps before this kernel ends, so its output is never used.
                        phase.await(Ranked, rows);
                        const auto held = rank_experts::plan_body::acquire(a.experts.routes);
                        rank_experts::plan_body::publishWarps(a.experts.routes, held, s.selected, [](int, const void *, const auto &) {});
                    }
                }
                if (single == Rows::kRanker * Rows::kMaxRows) // the ranker of the first row
                {
                    phase.await(Opened, Rows::kGrid);
                    phase.close();
                }
            }
        }
    }

    /** @brief postAttentionFlowKernel() for the rows of one grouped target forward, three blocks per SM. */
    __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void postAttentionRowsFlowKernel(const PackedDecodePostArguments *table,
        decode_flow::PostAttentionBank *banks, unsigned rows)
    {
        visitGrid<GridRegion::Post>(table[0].visit, rows);
        __shared__ post_attention_rows::Scratch scratch;
        post_attention_rows::execute<post_attention_flow::PlacedExperts>(table, banks, rows, scratch);
    }
    /** @brief The same for the rows of a DSpark draft block, whose whole experts lie in a static table. */
    __global__ __launch_bounds__(decode_flow::kThreads, decode_flow::kResidents) void postAttentionDraftRowsFlowKernel(const PackedDecodePostArguments *table,
        decode_flow::PostAttentionBank *banks, unsigned rows)
    {
        __shared__ post_attention_rows::Scratch scratch;
        post_attention_rows::execute<post_attention_flow::StaticHalves>(table, banks, rows, scratch);
    }
}
}

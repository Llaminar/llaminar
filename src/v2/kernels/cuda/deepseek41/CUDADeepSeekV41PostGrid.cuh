/**
 * @file CUDADeepSeekV41PostGrid.cuh
 * @brief Program of the post-attention grid: attention write, FFN read and mixer, router, shared and resident routed experts.
 *
 * It follows the wave scheme of the pre grid. Expert outputs leave the grid by route, weighted; the next pre grid adds them in
 * route order, so the place of an expert changes no byte. Which matrices a route uses comes from the layer's placement table alone. Rows of
 * experts on a CPU leave the grid as soon as their routes are known, and their outputs arrive in its last wave.
 * A decode grid computes its few routes one by one, a chunk grid computes expert by expert.
 */
#pragma once

#include "CUDADeepSeekV41ExpertRows.cuh"
#include "CUDADeepSeekV41GridClock.cuh"
#include "CUDADeepSeekV41HostedExperts.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
namespace plan = ::llaminar2::cuda::moe::plan_body;

enum class PostWave : int
{
    WriteAttention,
    Read,       ///< FFN input; mixer products beside it.
    Route,      ///< Router scores and shared Gate/Up; the mixer publishes; expert input codes.
    Dispatch,   ///< Selection, weights, placement or row sets; shared SwiGLU.
    Send,       ///< Rows for the experts on CPUs, if there are any.
    Order,      ///< Chunk only: entries and tiles of every expert, then the rows in order.
    GateUp,     ///< Routed Gate/Up; shared Down.
    Down,
    Collect,    ///< Outputs of the experts on CPUs.
    SendPeer,   ///< Outputs of this card go to the other card: its part of the shared expert and the slots of the routes that it holds.
    Count
};
inline constexpr int kPostWaves = static_cast<int>(PostWave::Count), kPostDensePerWave = 3;

struct PostGridImage
{
    PostGridArguments a;
    DenseTask dense[kPostWaves][kPostDensePerWave];
};

template <class G, bool Chunk> struct PostScratch
{
    union
    {
        DenseScratch<(G::hidden > G::expertWidth ? G::hidden : G::expertWidth), Chunk> dense;
        double sums[kWarps];
        struct
        {
            float partial[kThreads];
            double sums[kWarps];
        } mix;
        std::conditional_t<Chunk, char, MixRowScratch> mixRow;
        struct
        {
            float score[G::experts], key[G::experts];
            int chosen[G::routes];
            plan::AcquiredBank held;
        } route;
        float partial[2][kWarps][32];
        ExpertCounts<G> counts;
        struct
        {
            plan::AcquiredBank held;
            ExpertTileScratch tile;
        } experts;
    };
};

/** @brief The placement query of this layer. Its route bank is the row of a decode step; a chunk takes only the acquired bank from it. */
template <class G> __device__ __forceinline__ llaminar2::cuda::moe::ResidentDecodeRoutes placementRoutes(const PostGridArguments &a)
{
    return {.runtime = a.runtime, .ids = a.routeIds, .weights = a.routeWeights, .experts = G::experts, .topK = G::routes,
            .ownership = RoutedExpertRowExecutionPolicy::FullyReplicatedLocal, .peer = llaminar2::cuda::moe::ResidentDecodePeer::DeviceOnly,
            .publishHistogram = false, .expectedFormat = DeviceMoEWeightFormat::NativeQuantised};
}
/**
 * @brief Select the routes of one row, publish their weights and look up who holds them, or enter the row into the sets; one block.
 * @details Score s = sqrt(softplus(logit)); the bias only takes part in the choice. Higher s + bias first, then the lower expert.
 */
template <class G, bool Chunk> __device__ __forceinline__ void dispatchTile(const PostGridArguments &a, int row, PostScratch<G, Chunk> &scratch)
{
    auto &s = scratch.route;
    const auto routes = placementRoutes<G>(a);
    const float *const logits = atRow(a.routerLogits, row, G::experts);
    float *const ids = atRow(a.routeIds, row, G::routes), *const weights = atRow(a.routeWeights, row, G::routes);
    __syncthreads(); // The previous tile of this block has left the shared memory.
    if (threadIdx.x == 0) s.held = plan::acquire(routes);
    for (int e = static_cast<int>(threadIdx.x); e < G::experts; e += static_cast<int>(kThreads))
    {
        const double logit = logits[e];
        s.score[e] = static_cast<float>(sqrt(logit > 20.0 ? logit : log1p(exp(logit))));
        s.key[e] = __fadd_rn(s.score[e], a.routerBias[e]);
    }
    __syncthreads();
    // One warp per scan keeps the selection free of block joins.
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (threadIdx.x < 32)
    {
        const auto better = [](float value, int id, float best, int bestId) { return value > best || (value == best && id < bestId); };
#pragma unroll 1
        for (int r = 0; r < G::routes; ++r)
        {
            float best = -INFINITY;
            int id = G::experts;
            for (int e = lane; e < G::experts; e += 32)
                if (better(s.key[e], e, best, id)) { best = s.key[e]; id = e; }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
            {
                const float value = __shfl_xor_sync(kFullWarp, best, mask);
                const int other = __shfl_xor_sync(kFullWarp, id, mask);
                if (better(value, other, best, id)) { best = value; id = other; }
            }
            if (id >= G::experts) __trap(); // Only NaN scores leave no candidate.
            if (id % 32 == lane) s.key[id] = -INFINITY;
            if (lane == 0) s.chosen[r] = id;
            __syncwarp();
        }
        if (lane == 0)
        {
            float sum = 0;
#pragma unroll
            for (int r = 0; r < G::routes; ++r) sum = __fadd_rn(sum, s.score[s.chosen[r]]);
#pragma unroll
            for (int r = 0; r < G::routes; ++r)
            {
                ids[r] = static_cast<float>(s.chosen[r]);
                weights[r] = __fmul_rn(divide(s.score[s.chosen[r]], sum), a.routeScale);
            }
        }
        __syncwarp();
        // A lane looks up one route. Experts of another participant are not computed here.
        const bool routed = lane < G::routes;
        const int expert = routed ? s.chosen[lane] : 0;
        const bool mine = routed && s.held.source->local_compute_mask[expert];
        if (routed && !mine)
        {
            // Somebody must fill the slot, or it would keep the output of an earlier chunk. Experts of CPUs have no owner among the cards.
            const bool onCard = s.held.source->experts[expert].owner_participant >= 0;
            if (onCard || !servesCPUs(a) ? !a.peer : !computedByCPU(a, expert)) __trap();
        }
        if constexpr (Chunk)
        {
            if (mine) atomicOr(atRow(a.expertRows, expert, expertRowWords(a.extents.capacity)) + row / 32, 1u << row % 32);
        }
        else
        {
            const unsigned all = __ballot_sync(kFullWarp, mine);
            if (mine)
            {
                const int own = __popc(all & ((1u << lane) - 1u));
                a.experts[own] = &residentExpert<G>(s.held, expert);
                a.localRoutes[1 + own] = lane;
            }
            if (lane == 0) a.localRoutes[0] = __popc(all);
        }
    }
    __syncthreads();
}

/** @brief The admitted MXFP4 matrices of the route at place @p own in the list of this card. */
__device__ __forceinline__ const DeviceMoEExpertDescriptorView &routeExpert(const PostGridArguments &a, int own)
{
    return *static_cast<const DeviceMoEExpertDescriptorView *>(a.experts[own]);
}
/** @brief Blocks of 32 inputs of one ordered partition: MoEProjectionNumericalContract. */
struct PartitionRange
{
    int first, last;
    __device__ __forceinline__ PartitionRange(int inputs, int part)
    {
        constexpr int kParts = MoEProjectionNumericalContract::ordered_k_partitions;
        const int blocks = inputs / 32, width = (blocks + kParts - 1) / kParts;
        first = min(blocks, part * width);
        last = min(blocks, first + width);
    }
};
/** @brief Gate, Up, SwiGLU and Q8 activation of 32 adjacent intermediate values of one route of this card; one block. */
template <class G> __device__ __forceinline__ void gateUpTile(const PostGridArguments &a, unsigned tile, float (&partial)[2][kWarps][32])
{
    constexpr int kParts = MoEProjectionNumericalContract::ordered_k_partitions, kColumns = G::expertWidth / 32;
    const int route = static_cast<int>(tile) / kColumns, first = static_cast<int>(tile) % kColumns * 32, warp = static_cast<int>(threadIdx.x >> 5),
              lane = static_cast<int>(threadIdx.x & 31u);
    const auto &expert = routeExpert(a, route);
    const DeviceNativeQuantisedMatrixDesc gate = expert.gate, up = expert.up;
    requireExpertMatrix(gate, G::expertWidth, G::hidden);
    requireExpertMatrix(up, G::expertWidth, G::hidden);
    float g = 0, u = 0;
#pragma unroll 1
    for (int base = 0; base < kParts; base += static_cast<int>(kWarps))
    {
        const PartitionRange range(G::hidden, base + warp);
        float pg = 0, pu = 0;
        native_quantised_dot_admitted_pair_range<kNativeQuantisedMXFP4Codebook, kNativeQuantisedMXFP4Codebook>(
            gate, up, first + lane, a.inputCodes, a.inputScales, G::expertWidth, range.first, range.last, pg, pu);
        partial[0][warp][lane] = pg;
        partial[1][warp][lane] = pu;
        __syncthreads();
        if (warp == 0)
#pragma unroll
            for (unsigned w = 0; w < kWarps; ++w)
            {
                g = moe_accumulate_rn(g, partial[0][w][lane]);
                u = moe_accumulate_rn(u, partial[1][w][lane]);
            }
        __syncthreads();
    }
    if (warp == 0)
        llaminar2::cuda::moe::publishExpertDecodeSwiGLUK32(g, u, a.activationCodes + route * G::expertWidth + first,
                                                          a.activationScales + route * kColumns + first / 32, lane, a.routedLimit);
}
/** @brief 32 adjacent weighted outputs of one route of this card; one block. */
template <class G> __device__ __forceinline__ void downTile(const PostGridArguments &a, unsigned tile, float (&partial)[2][kWarps][32])
{
    constexpr int kParts = MoEProjectionNumericalContract::ordered_k_partitions, kColumns = G::hidden / 32;
    const int route = static_cast<int>(tile) / kColumns, column = static_cast<int>(tile) % kColumns * 32 + static_cast<int>(threadIdx.x & 31u),
              warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u);
    const DeviceNativeQuantisedMatrixDesc down = routeExpert(a, route).down;
    requireExpertMatrix(down, G::hidden, G::expertWidth);
    float value = 0;
#pragma unroll
    for (int half = 0; half < kParts / static_cast<int>(kWarps); ++half)
    {
        const PartitionRange range(G::expertWidth, half * static_cast<int>(kWarps) + warp);
        partial[half][warp][lane] = native_quantised_dot_admitted_range<kNativeQuantisedMXFP4Codebook, NativeMoEDotOrder::PartitionPartial>(
            down, column, a.activationCodes + route * G::expertWidth, a.activationScales + route * (G::expertWidth / 32), G::hidden, range.first, range.last);
    }
    __syncthreads();
    if (warp == 0)
    {
#pragma unroll
        for (int part = 0; part < kParts; ++part) value = moe_accumulate_rn(value, partial[part / static_cast<int>(kWarps)][part % static_cast<int>(kWarps)][lane]);
        const int slot = a.localRoutes[1 + route];
        a.slots[slot * G::hidden + column] = moe_weight_route_rn(a.routeWeights[slot], value);
    }
    __syncthreads();
}

/** @brief Timed grids only: the keeper waits for the CPU of this rank and notes meanwhile when the first other rank answers. */
__device__ __forceinline__ void noteLaneArrival(const PostGridArguments &a)
{
    namespace wire = llaminar2::cuda::peer_push_row_sharded;
    if (!GridClock<true>::keeper() || !a.laneCount) return;
    volatile std::uint64_t *const record = a.times.record;
    const std::uint64_t from = GridClock<true>::now();
    bool settled = false;
    while (true)
    {
        if (!settled && wire::loadAcquireSysU64(a.lanes[0].arrival.signal) >= a.lanes[0].arrival.value)
        {
            record[GridTimes::kLanesAlone] += GridClock<true>::now() - from;
            settled = true;
        }
        const auto *const control = a.hosted.returned.control;
        if (!a.hosted || wire::loadAcquireSysU64(&control->published_sequence) == __ldcv(&control->consumed_sequence) + 1) break;
        __nanosleep(64);
    }
    record[GridTimes::kCollectFrom] = settled ? 0 : from;
}

/**
 * @brief What a post grid notes beside its work.
 * @details Without anything it has the code of a build without notes. Routes: how many rows took each expert. Times: the clock of a decode
 * grid, and the routes too when they are asked for.
 */
enum class PostNotes { None, Routes, Times };
/** @brief Count the route of this thread, one of the first G::routes of the block that has selected the routes of @p row. Decode and prefill are counted apart. */
template <class G, bool Chunk> __device__ __forceinline__ void countRoute(const PostGridArguments &a, int row)
{
    auto &table = *reinterpret_cast<DeviceMoELayerRuntimeView *>(a.runtime);
    if (threadIdx.x >= static_cast<unsigned>(G::routes) || !runtime_histogram_admits_rows(table)) return;
    auto *const counts = runtime_selected_histogram(table, static_cast<std::uint32_t>(Chunk ? moe_runtime_abi::HistogramSource::Prefill : moe_runtime_abi::HistogramSource::Decode));
    atomicAdd(reinterpret_cast<unsigned long long *>(counts + static_cast<int>(atRow(a.routeIds, row, G::routes)[threadIdx.x])), 1ull);
}

/** @brief Tiles that one row has for itself in the widest wave of a post grid. */
template <class G> inline constexpr int kPostRowTiles = G::routes * G::expertWidth / 32 > G::routes * G::hidden / 32 ? G::routes * G::expertWidth / 32 : G::routes * G::hidden / 32;
template <class G, bool Chunk, PostNotes Notes> __global__ __launch_bounds__(kThreads, 2) void deepSeekV41PostGrid(const __grid_constant__ PostGridImage image)
{
    const PostGridArguments &a = image.a;
    auto &scratch = gridScratch<PostScratch<G, Chunk>>();
    auto grid = cooperative_groups::this_grid();
    constexpr bool Timed = Notes == PostNotes::Times;
    const GridClock<Timed> clock{a.times};
    clock.begin();
    // The CPU serves the tickets of all layers in order, so one block sends and collects an empty one for a layer that computes nothing.
    const LiveSpan span = liveSpan<Chunk>(a.extents, servesCPUs(a));
    const RowRange rows{span.firstInput(), span.inputs};
    // Without rows neither neighbour of this grid runs, and the other card does not start its own.
    const bool sends = a.peer && rows.count > 0;
    const auto expertTiles = [&](int columnTiles, auto compute) {
        __syncthreads(); // The dense tiles of this block have left the shared memory.
        if (threadIdx.x == 0) scratch.experts.held = plan::acquire(placementRoutes<G>(a));
        __syncthreads();
        const int tiles = a.expertFirst[2 * G::experts + 1];
        forBlockTiles(static_cast<unsigned>(tiles * columnTiles), [&](unsigned tile) {
            compute(expertTile<G>(a, static_cast<int>(tile) / columnTiles), static_cast<int>(tile) % columnTiles);
        });
    };
#pragma unroll 1
    for (int index = 0; index < kPostWaves; ++index)
    {
        if (!Chunk && index == static_cast<int>(PostWave::Order)) continue;
        if (!servesCPUs(a) && (index == static_cast<int>(PostWave::Send) || index == static_cast<int>(PostWave::Collect))) continue;
        if (!sends && index == static_cast<int>(PostWave::SendPeer)) continue;
        denseWave<Chunk>(image.dense[index], scratch.dense, [&](RowSet) { return rows; });
        switch (static_cast<PostWave>(index))
        {
        case PostWave::WriteAttention:
            if (sends)
            {
                awaitPeer(a.peer);
                clock.lap(GridTimes::kPeer);
            }
            writeStreamsWave<G::hidden>(rows, a.trunk, a.attentionPost, a.attentionComb, [&](int row, int c) { return sumOfCards<G::hidden>(a.attention, a.peer, row, c); });
            if (sends) retirePeer(a.peer, grid);
            if constexpr (Chunk) clearExpertRowsWave<G>(a, span.rows);
            break;
        case PostWave::Read:
            forRowTiles(rows, 1, [&](int row, int) {
                readStreamsTile<G::hidden>(atRow(a.trunk, row, kStreams * G::hidden), atRow(a.mixer.pre, row, kStreams), a.normGain, a.normEps, atRow(a.normalized, row, G::hidden),
                                           scratch.sums);
            });
            // The rows of a chunk read first; their mixer tiles then follow on the same blocks.
            mixProductsWave<G::hidden, Chunk>(rows, a.mixer, a.trunk, a.normEps, scratch, Chunk ? static_cast<unsigned>(rows.count) : 1);
            break;
        case PostWave::Route:
            forRowWarps(rows, 1, [&](int row, int) { mixPublishWarp(mixerRow(a.mixer, row), a.hcEps, a.sinkhornIters); }, Chunk ? 0 : gridDim.x - 1);
            forRowWarps(rows, G::hidden / 32, [&](int row, int b) {
                llaminar2::cuda::moe::publishExpertK32(atRow(a.normalized, row, G::hidden)[32 * b + (threadIdx.x & 31u)], atRow(a.inputCodes, row, G::hidden) + 32 * b,
                                                      atRow(a.inputScales, row, G::hidden / 32) + b, static_cast<int>(threadIdx.x & 31u));
            }, Chunk ? 0 : gridDim.x - 1 - G::hidden / 32 / kWarps);
            break;
        case PostWave::Dispatch:
            forRowTiles(rows, 1, [&](int row, int) {
                dispatchTile<G, Chunk>(a, row, scratch);
                if constexpr (Notes == PostNotes::Routes) countRoute<G, Chunk>(a, row);
                if constexpr (Timed)
                    if (a.countsRoutes) countRoute<G, Chunk>(a, row);
            });
            forRowTiles(rows, (a.sharedWidth + static_cast<int>(kThreads) - 1) / static_cast<int>(kThreads), [&](int row, int tile) {
                const int c = tile * static_cast<int>(kThreads) + static_cast<int>(freshThread());
                if (c >= a.sharedWidth) return;
                float &gate = atRow(a.sharedGateRow, row, a.sharedWidth)[c];
                gate = llaminar2::device_swiglu_contract::swigluValue(gate, atRow(a.sharedUpRow, row, a.sharedWidth)[c], a.sharedLimit);
            }, Chunk ? 0 : 1);
            break;
        case PostWave::Send:
            if (a.hosted) packHostedRowsWave<G, Chunk>(a, rows);
            for (int l = static_cast<int>(blockIdx.x * kWarps + (threadIdx.x >> 5)); l < a.laneCount; l += static_cast<int>(gridDim.x * kWarps)) countLaneRowsWarp<G>(a, rows, l);
            grid.sync();
            if (a.hosted && blockIdx.x == 0 && threadIdx.x == 0) releaseHostedRows(a, rows.count);
            if (!a.laneCount) break;
            packLaneRowsWave<G, Chunk>(a, rows);
            grid.sync();
            for (int l = static_cast<int>(blockIdx.x * kThreads + threadIdx.x); l < a.laneCount; l += static_cast<int>(gridDim.x * kThreads)) releaseLaneRows<G>(a, rows.count, l);
            break;
        case PostWave::Collect:
            if constexpr (Timed) noteLaneArrival(a);
            if (a.hosted)
            {
                if (blockIdx.x == 0 && threadIdx.x < 32)
                {
                    const int sent = countHostedRoutesWarp<G>(a, rows);
                    if (threadIdx.x == 0) awaitHostedOutputs(a, sent);
                }
                clock.lap(GridTimes::kHosted);
                grid.sync();
                collectHostedOutputsWave<G>(a, rows);
                grid.sync();
                if (blockIdx.x == 0 && threadIdx.x == 0) acknowledgeHostedOutputs(a);
                clock.lapWave(index);
            }
            if (!a.laneCount) break;
            for (int l = static_cast<int>(blockIdx.x * kThreads + threadIdx.x); l < a.laneCount; l += static_cast<int>(gridDim.x * kThreads)) awaitLaneOutputs(a, l);
            clock.lap(GridTimes::kLanes);
            if constexpr (Timed)
                if (clock.keeper() && a.times.record[GridTimes::kCollectFrom]) a.times.record[GridTimes::kLanesAlone] += a.times.record[GridTimes::kLast] - a.times.record[GridTimes::kCollectFrom];
            grid.sync();
            collectLaneOutputsWave<G>(a, rows);
            break;
        case PostWave::SendPeer:
        {
            __syncthreads();
            if (threadIdx.x == 0) scratch.experts.held = plan::acquire(placementRoutes<G>(a));
            const PeerMemory there = awaitPeerRetired(a.peer);
            clock.lap(GridTimes::kPeerRetired);
            const auto &bank = *scratch.experts.held.source;
            forRowWarps(rows, (G::routes + 1) * kCopyPieces<G::hidden, Chunk>, [&](int row, int item) {
                const int route = item / kCopyPieces<G::hidden, Chunk>, piece = item % kCopyPieces<G::hidden, Chunk>;
                if (route == G::routes)
                {
                    copyRowPiece<G::hidden, Chunk>(atRow(a.shared, row, G::hidden), atRow(there.of(a.peer.partial), row, G::hidden), piece);
                    return;
                }
                // The card that serves the CPUs also hands on what they return; no card owns their experts.
                const int expert = static_cast<int>(atRow(a.routeIds, row, G::routes)[route]);
                if (!bank.local_compute_mask[expert] && !(servesCPUs(a) && bank.experts[expert].owner_participant < 0)) return;
                float *const slot = atRow(a.slots, row * G::routes + route, G::hidden);
                copyRowPiece<G::hidden, Chunk>(slot, there.of(slot), piece);
            });
            releaseToPeer(a.peer, grid);
            break;
        }
        case PostWave::Order:
            if constexpr (Chunk)
            {
                __syncthreads();
                if (blockIdx.x == 0) orderExpertsTile<G>(a, span.rows, scratch.counts);
                grid.sync();
                for (int e = static_cast<int>(blockIdx.x * kWarps + (threadIdx.x >> 5)); e < G::experts; e += static_cast<int>(gridDim.x * kWarps)) listExpertRowsWarp<G>(a, span.rows, e);
            }
            break;
        case PostWave::GateUp:
            if constexpr (Chunk)
                expertTiles((G::expertWidth + kGateColumns - 1) / kGateColumns,
                            [&](const ExpertTile &tile, int column) { expertGateUpTile<G>(a, scratch.experts.held, tile, column * kGateColumns, scratch.experts.tile); });
            else
            {
                __syncthreads(); // The dense tiles of this block have left the shared memory.
                forBlockTiles(static_cast<unsigned>(a.localRoutes[0] * (G::expertWidth / 32)), [&](unsigned tile) { gateUpTile<G>(a, tile, scratch.partial); });
            }
            break;
        case PostWave::Down:
            if constexpr (Chunk)
                expertTiles((G::hidden + kDownColumns - 1) / kDownColumns,
                            [&](const ExpertTile &tile, int column) { expertDownTile<G>(a, scratch.experts.held, tile, column * kDownColumns, scratch.experts.tile); });
            else forBlockTiles(static_cast<unsigned>(a.localRoutes[0] * (G::hidden / 32)), [&](unsigned tile) { downTile<G>(a, tile, scratch.partial); });
            break;
        default: break;
        }
        grid.sync();
        clock.lapWave(index);
    }
}
} // namespace llaminar2::deepseek41::cuda_grid

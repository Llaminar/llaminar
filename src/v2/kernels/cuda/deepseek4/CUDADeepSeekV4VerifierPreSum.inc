/**
 * @file CUDADeepSeekV4VerifierPreSum.inc
 * @brief Device body and admission of the verifier's first-half grid.
 *
 * Every phase calls the block functions that ordinary decode uses, so the arithmetic and its order are the same. Only the
 * scheduling differs: a block takes every gridDim.x-th task of a phase, and a grid join separates a phase from
 * the readers of its results. The rows and the frontier give each phase its live work; nothing is sized by capacity.
 */
#include "CUDADeepSeekV4VerifierPreSum.h"
#include "CUDADeepSeekV4VerifierRawPack.cuh"
#include "CUDADeepSeekV4VerifierRowTile.cuh"
#include "kernels/deepseek4/DeepSeekV4VerifierScratchGeometry.h"

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Check geometry and ownership of one tentative compressor before any launch. */
void requireVerifierCompressor(const DeepSeekV4CUDAVerifierCompressor &a)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto &g = a.geometry;
    require(a.rows > 0 && a.rows <= a.contextLimit && (g.ratio == 4 || g.ratio == 128) &&
            g.poolRows >= a.contextLimit / g.ratio && g.headDim > 0 && g.headDim <= kMaxHeadDim &&
            a.rope.ropeDim >= 0 && a.rope.ropeDim <= g.headDim && a.rope.ropeDim % 2 == 0 && a.eps > 0.0f,
            "verifier compressor original geometry");
    require(g.stream == CompressedStream::Attention
                ? PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim
                : g.stream == CompressedStream::Indexer && g.ratio == 4 && g.indexerStorage == IndexerStorage::MXFP4 &&
                  PackedIndexerKeyFormat{g.headDim}.valid(),
            "verifier compressor packed record format");
    require(a.originalFrontier && a.kv && a.score && a.ape && a.stateKV && a.stateScore && a.gain &&
            (a.pool || a.contextLimit < g.ratio) && a.kv != a.score && a.stateKV != a.score &&
            a.stateScore != a.score && a.ape != a.score && a.gain != a.score, "verifier compressor buffer ownership");
}

/** @return Exact indexer CTA scratch, after authenticating the common original packed read roles. */
std::size_t requireVerifierIndexer(const DeepSeekV4CUDAVerifierIndexer &a)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto slots = quoteDeepSeekV4VerifierIndexerScoreFloats(a.rows, a.contextLimit);
    require(a.heads > 0 && a.heads <= INT_MAX - kIndexerHeadTile && a.format.valid() && !a.format.fp8() && a.format.headDim <= kMaxHeadDim &&
            a.topK > 0 && a.weightScale > 0.0f && std::isfinite(a.weightScale), "verifier indexer original geometry");
    require(a.originalFrontier && a.query && a.weights && a.selected &&
            (!slots || (a.pool && a.pendingPool && a.pool != a.pendingPool && a.scores &&
                        a.scores != a.query && a.scores != a.weights)), "verifier indexer buffer ownership");
    const std::size_t shared = indexerScoreSharedBytes(a.heads, a.format.headDim);
    require(shared + sizeof(float) * kIndexerHeadTile * kIndexerDotStride <= 48 * 1024,
            "verifier indexer query exceeds the original shared-memory budget");
    return shared;
}

/** @brief Check original immutable operand geometry before graph construction or submission. */
std::size_t requireVerifierSparse(const DeepSeekV4CUDAVerifierSparseAttention &a)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto scratch = quoteCUDADeepSeekV4VerifierSparsePartialFloats(a.rows, a.heads, a.format.headDim);
    require(a.rows <= a.contextLimit && a.window > 1 && a.format.valid() && a.format.ropeDim == a.rope.ropeDim &&
            a.scale > 0.0f && std::isfinite(a.scale), "verifier sparse attention original geometry");
    require(a.originalFrontier && a.query && a.chunkKV && a.sinks && a.rawRing && a.pendingRaw && a.output &&
            a.partial && a.rawRing != a.pendingRaw &&
            a.output != a.partial && a.output != a.query && a.output != a.chunkKV,
            "verifier sparse attention requires original immutable inputs and separate pending/scratch owners");
    require((a.ratio == 0 && !a.pool && !a.pendingPool && !a.selected && a.topK == 0) ||
            (a.ratio == 4 && a.selected && a.topK > 0) || (a.ratio == 128 && !a.selected && a.topK == 0),
            "verifier sparse attention has incompatible compression operands");
    if (a.ratio && a.contextLimit >= a.ratio)
        require(a.pool && a.pendingPool && a.pool != a.pendingPool, "verifier sparse attention pool owners");
    const int maxSlots = a.ratio == 4 ? a.topK : a.ratio == 128 ? a.contextLimit / a.ratio : 0;
    require(a.window <= INT_MAX - maxSlots - kAttentionKeyTile, "verifier sparse attention key limit");
    return scratch;
}
} // namespace
} // namespace llaminar2::deepseek4

namespace llaminar2::deepseek4::cuda
{
namespace
{
    using namespace ingress;
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    /** @brief Operands after the ingress. An operation that the layer does not have keeps zero rows. */
    struct VerifierPreSumArguments
    {
        DeepSeekV4CUDAVerifierPackRaw raw;
        DeepSeekV4CUDAVerifierCompressor attention, indexer;
        DeepSeekV4CUDAVerifierIndexer select;
        DeepSeekV4CUDAVerifierSparseAttention sparse;
        post_attention::PrefillProjectionTiles output;
    };
    static_assert(sizeof(PrefillIngressArgs) + sizeof(VerifierPreSumArguments) + 16u < 32764u);

    /** @brief Operands for paged per-seat continuous-batched serving verification (1..32 rows, uniform or mixed width). */
    struct ServingVerifierArguments
    {
        DeepSeekV4CUDAVerifierDecodeRows layer;
        PreAttentionSeats seats;
        unsigned seatWidth;
        const std::uint8_t *reqFirst;
        const std::uint8_t *reqWidth;
        std::uint8_t *pendingRaw;
        post_attention::PrefillProjectionTiles output;
    };
    static_assert(sizeof(PrefillIngressArgs) + sizeof(ServingVerifierArguments) + 16u < 32764u);

    /** @brief 10.1 KB CTA scratch for SMEM-staged, L2-reused coalesced Q8_0 wo_a (0 bank conflicts, 3-4 CTAs/SM). */
    struct alignas(16) ServingLowRankScratch
    {
        alignas(16) float x[8][256];       // 8,192 B: CTA-shared activations (eliminates 8x global loads & 128 KB L1 thrashing)
        alignas(16) std::uint32_t w[8][68]; // 2,176 B: warp-private Q8_0 weight staging (8 blocks/warp)
    };
    static_assert(sizeof(ServingLowRankScratch) == 10368u);

    /** @brief Shared memory of one block. A phase reuses it only after the block's last reader has passed a barrier. */
    union VerifierPreSumScratch
    {
        PrefillIngressScratch ingress;
        cuda_detail::HCReadScratch hcRead;
        cuda_detail::RawRingPackScratch rawPack;
        cuda_detail::CompressorIntervalScratch interval;
        cuda_detail::IndexerShortlistScratch shortlist;
        struct Attention
        {
            cuda_detail::SparsePartitionScratch partition;
            std::uint32_t tail[cuda_detail::kSparseStagedWords];
        } attention;
        ServingLowRankScratch lowRankFast;
        post_attention::PrefillOutputScratch output;
    };
    static_assert(alignof(VerifierPreSumScratch) <= 16);

    /** @return This block's first task in [base, ...), when consecutive task ranges are dealt out round-robin. */
    __device__ __forceinline__ unsigned firstVerifierTask(unsigned base)
    {
        const unsigned lead = base % gridDim.x;
        return base + (blockIdx.x >= lead ? blockIdx.x - lead : blockIdx.x + gridDim.x - lead);
    }

    /** @brief Pack the pending raw keys and add the positional bias to the pending compressor scores. */
    __device__ __forceinline__ void publishVerifierRows(const VerifierPreSumArguments &v, int start)
    {
        for (auto row = blockIdx.x; row < static_cast<unsigned>(v.raw.rows); row += gridDim.x)
            cuda_detail::packPendingRawRow<cuda_detail::kThreads>(v.raw, row);
        const auto addBias = [&](const DeepSeekV4CUDAVerifierCompressor &c) {
            const auto width = static_cast<unsigned>(c.geometry.projectionWidth());
            for (auto cell = blockIdx.x * cuda_detail::kThreads + threadIdx.x; cell < static_cast<unsigned>(c.rows) * width;
                 cell += gridDim.x * cuda_detail::kThreads)
            {
                const int position = start + static_cast<int>(cell / width);
                c.score[cell] += c.ape[static_cast<std::size_t>(position % c.geometry.ratio) * width + cell % width];
            }
        };
        addBias(v.attention);
        addBias(v.indexer);
    }

    /** @brief Compress every interval that these rows complete. @return Whether there was one, equal on all blocks. */
    __device__ __forceinline__ bool publishVerifierIntervals(const VerifierPreSumArguments &v, int start,
        cuda_detail::CompressorIntervalScratch &scratch)
    {
        unsigned base = 0u;
        const auto complete = [&](const DeepSeekV4CUDAVerifierCompressor &c) {
            if (!c.rows) return;
            const int first = start / c.geometry.ratio;
            const auto count = static_cast<unsigned>((start + c.rows) / c.geometry.ratio - first);
            for (auto task = firstVerifierTask(base); task < base + count; task += gridDim.x)
            {
                const int slot = static_cast<int>(task - base);
                cuda_detail::publishCompletedCompressorInterval(c, start, first + slot, scratch, slot);
                __syncthreads();
            }
            base += count;
        };
        complete(v.attention);
        complete(v.indexer);
        return base != 0u;
    }

    /** @brief Score all visible keys of each row, join, and write each row's ascending shortlist. */
    __device__ __forceinline__ void publishVerifierShortlists(const DeepSeekV4CUDAVerifierIndexer &a, int start,
        std::uint8_t *shared, cooperative_groups::grid_group grid)
    {
        auto &dots = *reinterpret_cast<cuda_detail::IndexerDotScratch *>(shared);
        const int poolRows = a.contextLimit / 4;
        unsigned base = 0u;
        for (int row = 0; row < a.rows; ++row)
        {
            const int visible = (start + row + 1) / 4;
            const auto tiles = (static_cast<unsigned>(visible) + cuda_detail::kThreads - 1u) / cuda_detail::kThreads;
            if (const auto mine = firstVerifierTask(base); mine < base + tiles)
            {
                cuda_detail::scoreVisibleIndexerTile(a, row, row, visible, static_cast<int>((mine - base) * cuda_detail::kThreads),
                    static_cast<int>(gridDim.x * cuda_detail::kThreads), shared + sizeof(dots), dots, poolRows, start / 4);
                __syncthreads();
            }
            base += tiles;
        }
        if (!base) return; // Before the first complete interval no row has a key.
        grid.sync();
        for (auto row = blockIdx.x; row < static_cast<unsigned>(a.rows); row += gridDim.x)
            if (const int visible = (start + static_cast<int>(row) + 1) / 4)
            {
                cuda_detail::publishIndexerShortlistRow(a, static_cast<int>(row), static_cast<int>(row), visible, false,
                    reinterpret_cast<VerifierPreSumScratch *>(shared)->shortlist, poolRows);
                __syncthreads();
            }
        grid.sync();
    }

    /** @brief Run the live splits of every row and head group, join, and merge them in ascending order. */
    __device__ __forceinline__ void publishVerifierAttention(const DeepSeekV4CUDAVerifierSparseAttention &a, int start,
        VerifierPreSumScratch::Attention &scratch, cooperative_groups::grid_group grid)
    {
        const auto groups = (static_cast<unsigned>(a.heads) + cuda_detail::kAttentionHeadTile - 1u) / cuda_detail::kAttentionHeadTile;
        const auto splits = [&](int row) { return verifierSparseRowSplits(start + row, a.window, a.ratio, a.topK).liveSplits; };
        unsigned base = 0u;
        for (int row = 0; row < a.rows; ++row)
        {
            const int live = splits(row);
            const auto work = static_cast<unsigned>(live) * groups;
            for (auto task = firstVerifierTask(base); task < base + work; task += gridDim.x)
            {
                cuda_detail::publishSparseAttentionPartition<true>(a, cuda_detail::VerifierSparseRow{row, start, live},
                    static_cast<int>((task - base) % groups), static_cast<int>((task - base) / groups), scratch.partition, scratch.tail);
                __syncthreads();
            }
            base += work;
        }
        grid.sync();
        for (auto task = blockIdx.x; task < static_cast<unsigned>(a.rows) * groups; task += gridDim.x)
        {
            const int row = static_cast<int>(task / groups);
            cuda_detail::combineSparseAttentionGroup<true>(a, cuda_detail::VerifierSparseRow{row, start, splits(row)},
                static_cast<int>(task % groups));
        }
        grid.sync();
    }

    /** @brief Whether the mixer and the normalized projections run as two calls instead of two passes of one loop. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    inline constexpr bool kSeparateFirstWaves = true;
#else
    inline constexpr bool kSeparateFirstWaves = false;
#endif

    /** @brief The frontier is read where it is used. Keeping it in a register would cost the projection tiles one. */
    __device__ __forceinline__ int verifierFrontier(const VerifierPreSumArguments &v) { return *v.sparse.originalFrontier; }

    /**
     * @brief Everything between the query wave and the output wave.
     * @details Only the raw keys and the compressor projections are read before the first join. Both were complete before
     * the query wave. The last join completes the low-rank rows, which are the input of the output wave.
     */
    __device__ __forceinline__ void publishVerifierHistory(const PrefillIngressArgs &a, const VerifierPreSumArguments &v,
        unsigned rows, std::uint8_t *shared, cooperative_groups::grid_group grid)
    {
        auto &scratch = *reinterpret_cast<VerifierPreSumScratch *>(shared);
        const int start = verifierFrontier(v);
        finishIngressQueryHeads(a, rows, scratch.ingress.head);
        publishVerifierRows(v, start);
        grid.sync(); // Joins the query heads, the raw records and the biased scores.
        if (publishVerifierIntervals(v, start, scratch.interval)) grid.sync();
        if (v.select.rows) publishVerifierShortlists(v.select, start, shared, grid);
        publishVerifierAttention(v.sparse, start, scratch.attention, grid);
        post_attention::publishPrefillLowRank(v.output, rows, scratch.output, grid);
    }

    /**
     * @brief The first half of one verified layer. Every block owns work in a projection wave.
     * @details The projection tiles use nearly every register of a thread. So they run in the compact form with one
     * floating body for all encodings, and no wave shares its loop with the attention. The mixer and the normalized
     * projections share one copy of the tile code, which keeps the entry inside its text budget. On SM80 even that short
     * loop makes the compiler spill; its entry is small enough for two copies.
     */
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4VerifierPreSum(
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ VerifierPreSumArguments v)
    {
        const auto rows = static_cast<unsigned>(a.rows.physicalRows());
        if (const int start = verifierFrontier(v); start < 0 || start > v.sparse.contextLimit - v.sparse.rows || a.rawFinish.positions[0] != start)
            cuda_detail::invalidDeviceState();
        extern __shared__ __align__(16) std::uint8_t verifierPreSumShared[];
        auto &scratch = *reinterpret_cast<VerifierPreSumScratch *>(verifierPreSumShared);
        const auto grid = cooperative_groups::this_grid();
        constexpr auto domain = wave::bk::ResidentBK64TileDomain::AllCodebooks;
        constexpr auto form = wave::ResidentFloatingTileForm::CompactWarpColumn;
        publishPriorFFN(a, rows, grid);
        const auto finishWave = [&](unsigned phase) {
            if (phase == 0)
            {
                for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
                {
                    cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                        cuda_detail::HCReadSchedule::DecodeIngress>(a.read, static_cast<int>(row), scratch.hcRead);
                    __syncthreads();
                }
            }
            else finishIngressBottleneckAndRaw(a, rows, scratch.ingress.head);
            grid.sync();
        };
        if constexpr (kSeparateFirstWaves)
        {
            wave::publishResidentProjectionWave<domain, false, form>(a.mix, a.bank, rows, scratch.ingress.projection, grid);
            finishWave(0);
            wave::publishResidentProjectionWave<domain, false, form>(a.normalized, a.bank, rows, scratch.ingress.projection, grid);
            finishWave(1);
        }
        else
        {
#pragma unroll 1
            for (unsigned phase = 0; phase != 2; ++phase)
            {
                const auto view = phase == 0 ? PortableWave(a.mix) : PortableWave(a.normalized);
                if (view.packs) wave::publishResidentDenseK32(view.input, view.reduction, rows, a.bank, grid);
                wave::publishResidentProjectionWaveTiles<domain, false, form>(view, a.bank, rows, scratch.ingress.projection, grid,
                    [&](unsigned r, unsigned k) { return view.input[static_cast<std::size_t>(r) * view.reduction + k]; }, view.input);
                finishWave(phase);
            }
        }
        wave::publishResidentProjectionWave<domain, false, form>(a.query, a.bank, rows, scratch.ingress.projection, grid);
        publishVerifierHistory(a, v, rows, verifierPreSumShared, grid);
        wave::publishResidentProjectionWave<domain, false, form>(v.output.output, v.output.bank, rows, scratch.output.projection, grid);
    }

    /**
     * @brief The same half layer when all four projection waves are BF16, with the row tiles of serial decode's latency.
     * @details Same phases, joins and arithmetic as the general entry; only the delivery of the operands differs.
     */
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4VerifierPreSumBF16(
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ VerifierPreSumArguments v)
    {
        const auto rows = static_cast<unsigned>(a.rows.physicalRows());
        if (const int start = verifierFrontier(v); start < 0 || start > v.sparse.contextLimit - v.sparse.rows || a.rawFinish.positions[0] != start)
            cuda_detail::invalidDeviceState();
        extern __shared__ __align__(16) std::uint8_t verifierPreSumShared[];
        auto &scratch = *reinterpret_cast<VerifierPreSumScratch *>(verifierPreSumShared);
        const auto grid = cooperative_groups::this_grid();
        publishPriorFFN(a, rows, grid);
        verifier_rows::publish(a.mix, rows);
        grid.sync();
        hc_warp::publishRows(a.read, rows, scratch.ingress.hcWarp);
        grid.sync();
        verifier_rows::publish(a.normalized, rows);
        grid.sync();
        finishIngressBottleneckAndRaw(a, rows, scratch.ingress.head);
        grid.sync();
        verifier_rows::publish(a.query, rows);
        grid.sync();
        publishVerifierHistory(a, v, rows, verifierPreSumShared, grid);
        verifier_rows::publish(v.output.output, rows);
        grid.sync();
    }

    /** @brief Tiny 4 KB static scratch for high-occupancy (3-4 CTAs/SM) serving ingress projections & HC read. */
    union ServingIngressScratch
    {
        cuda_detail::HCReadScratch hcRead;
        cuda_detail::HeadNormRopeTileScratch head;
        verifier_rows::Q8PartialScratch q8;
    };
    static_assert(alignof(ServingIngressScratch) <= 16);

    /** @brief Dedicated scratch for the serving history/indexer/sparse-attention phase (no dense GEMM bloat). */
    union ServingHistoryScratch
    {
        cuda_detail::HeadNormRopeTileScratch head;
        cuda_detail::RawRingPackScratch rawPack;
        cuda_detail::CompressorIntervalScratch interval;
        cuda_detail::IndexerShortlistScratch shortlist;
        struct Attention
        {
            cuda_detail::SparsePartitionScratch partition;
            std::uint32_t tail[cuda_detail::kSparseStagedWords];
        } attention;
    };
    static_assert(alignof(ServingHistoryScratch) <= 16);

    /** @brief 10.1 KB static scratch for high-occupancy (3-4 CTAs/SM) serving wo_a + wo_b output projections. */
    union ServingOutputScratch
    {
        ServingLowRankScratch lowRank;
        verifier_rows::Q8PartialScratch q8;
    };
    static_assert(alignof(ServingOutputScratch) <= 16 && sizeof(ServingOutputScratch) == sizeof(ServingLowRankScratch));

    inline constexpr unsigned kServingWoRows = 8u;

    /**
     * @brief SMEM-staged, L2-swizzled coalesced Q8_0 wo_a projection (100% 0-ULP bit-exact, 10.1 KB SMEM).
     * @tparam AllowFloat When false, compiles only the Q8_0 path for pure-Q8 serving models.
     * @details When `rank % 8 == 0`, all 8 warps of a CTA belong to ONE group `g` and cooperatively load
     *          `x[0..live-1][k0..k0+255]` ONCE into SMEM (eliminating 8x redundant global reads and 128 KB-stride
     *          L1 set conflicts). CTA tasks iterate with `pass` fastest + `ld.global.cg.v4.u32` so sibling CTAs
     *          at `R > 8` reuse the 35.6 MB Q8_0 weights directly from H100's 50 MB L2 cache!
     */
    template<bool AllowFloat>
    __device__ __forceinline__ void publishServingLowRankFast(const GroupedProjectionArgs &a, unsigned rows,
        ServingLowRankScratch &scratch, cooperative_groups::grid_group grid)
    {
        const unsigned groups = static_cast<unsigned>(a.groups);
        const unsigned rank = static_cast<unsigned>(a.rank);
        const unsigned groupWidth = static_cast<unsigned>(a.groupWidth);
        const unsigned totalOutputs = groups * rank;
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5u;
        const unsigned lane = tid & 31u;
        const std::size_t xRowStride = static_cast<std::size_t>(groups) * groupWidth;
        const unsigned passes = (rows + kServingWoRows - 1u) / kServingWoRows;

        if (a.format == WeightFormat::Q8_0 && (groupWidth % 256u) == 0u && (rank % cuda_detail::kWarps) == 0u &&
            (reinterpret_cast<std::uintptr_t>(a.weight) % 16u) == 0u &&
            (reinterpret_cast<std::uintptr_t>(a.input) % 16u) == 0u)
        {
            const std::size_t rowStrideBytes = static_cast<std::size_t>(groupWidth / 32u) * math::kQ8BlockBytes;
            const unsigned colBlocks = totalOutputs / cuda_detail::kWarps;
            const unsigned totalBlockTasks = colBlocks * passes;
            auto *wBuf4 = reinterpret_cast<uint4 *>(scratch.w[warp]);
            const auto *wb = reinterpret_cast<const std::uint8_t *>(scratch.w[warp]);
            auto ld_cg_v4 = [](const uint4 *ptr) __attribute__((always_inline)) -> uint4 {
                uint4 v;
                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
                return v;
            };

            auto runRows = [&](auto maxRTag, unsigned out, unsigned firstRow, unsigned live,
                               const float *xGroupBase, const std::uint8_t *wRow) __attribute__((always_inline)) {
                constexpr unsigned kMaxR = maxRTag.value;
                float acc[kMaxR];
#pragma unroll
                for (unsigned r = 0u; r < kMaxR; ++r) acc[r] = 0.0f;

                uint4 wNext{};
                if (lane < 17u)
                    wNext = ld_cg_v4(reinterpret_cast<const uint4 *>(wRow) + lane);

#pragma unroll 1
                for (unsigned k0 = 0u; k0 < groupWidth; k0 += 256u)
                {
                    if (lane < 17u) wBuf4[lane] = wNext;
                    if constexpr (kMaxR == 1u)
                    {
                        if (tid < 64u)
                            reinterpret_cast<float4 *>(scratch.x[0])[tid] =
                                __ldg(reinterpret_cast<const float4 *>(xGroupBase + k0) + tid);
                    }
                    else if constexpr (kMaxR == 4u)
                    {
                        const unsigned xr = tid >> 6u;
                        const unsigned xc4 = tid & 63u;
                        if (xr < live)
                            reinterpret_cast<float4 *>(scratch.x[xr])[xc4] = __ldg(reinterpret_cast<const float4 *>(
                                xGroupBase + static_cast<std::size_t>(xr) * xRowStride + k0) + xc4);
                    }
                    else
                    {
                        const unsigned xr0 = tid >> 6u;
                        const unsigned xc4 = tid & 63u;
                        reinterpret_cast<float4 *>(scratch.x[xr0])[xc4] = __ldg(reinterpret_cast<const float4 *>(
                            xGroupBase + static_cast<std::size_t>(xr0) * xRowStride + k0) + xc4);
                        const unsigned xr1 = xr0 + 4u;
                        if (xr1 < live)
                            reinterpret_cast<float4 *>(scratch.x[xr1])[xc4] = __ldg(reinterpret_cast<const float4 *>(
                                xGroupBase + static_cast<std::size_t>(xr1) * xRowStride + k0) + xc4);
                    }
                    __syncthreads();

                    const unsigned kNext = k0 + 256u;
                    if (kNext < groupWidth && lane < 17u)
                    {
                        const std::size_t nextOff = static_cast<std::size_t>(kNext / 32u) * math::kQ8BlockBytes;
                        wNext = ld_cg_v4(reinterpret_cast<const uint4 *>(wRow + nextOff) + lane);
                    }

#pragma unroll 1
                    for (unsigned blk = 0u; blk < 8u; ++blk)
                    {
                        const std::uint8_t *b = wb + blk * math::kQ8BlockBytes;
                        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t *>(b)));
                        const float q = static_cast<float>(static_cast<std::int8_t>(b[2u + lane]));
                        const unsigned xOff = blk * 32u + lane;
#pragma unroll
                        for (unsigned r = 0u; r < kMaxR; ++r)
                        {
                            if (kMaxR > 1u && r >= live) break;
                            acc[r] = fmaf(d, q * scratch.x[r][xOff], acc[r]);
                        }
                    }
                    __syncthreads();
                }

#pragma unroll
                for (unsigned r = 0u; r < kMaxR; ++r)
                {
                    if (kMaxR > 1u && r >= live) break;
                    const float sum = cuda_detail::warpSum(acc[r]);
                    if (lane == 0u)
                        a.output[static_cast<std::size_t>(firstRow + r) * totalOutputs + out] = sum;
                }
            };

#pragma unroll 1
            for (unsigned task = blockIdx.x; task < totalBlockTasks; task += gridDim.x)
            {
                const unsigned colBlock = task / passes;
                const unsigned pass = task % passes;
                const unsigned out = colBlock * cuda_detail::kWarps + warp;
                const unsigned g = out / rank;
                const unsigned firstRow = pass * kServingWoRows;
                const unsigned left = rows - firstRow;
                const unsigned live = left < kServingWoRows ? left : kServingWoRows;
                const float *xGroupBase = a.input + (static_cast<std::size_t>(firstRow) * groups + g) * groupWidth;
                const std::uint8_t *wRow = static_cast<const std::uint8_t *>(a.weight) + static_cast<std::size_t>(out) * rowStrideBytes;
                if (live == 1u)
                    runRows(std::integral_constant<unsigned, 1u>{}, out, firstRow, 1u, xGroupBase, wRow);
                else if (live <= 4u)
                    runRows(std::integral_constant<unsigned, 4u>{}, out, firstRow, live, xGroupBase, wRow);
                else
                    runRows(std::integral_constant<unsigned, kServingWoRows>{}, out, firstRow, live, xGroupBase, wRow);
            }
            grid.sync();
            return;
        }

        // General fallback for non-256-aligned Q8_0 or BF16/FP32 wo_a.
        const unsigned tasks = totalOutputs * passes;
        const unsigned warpMine = blockIdx.x * cuda_detail::kWarps + warp;
        const unsigned warpStride = gridDim.x * cuda_detail::kWarps;
#pragma unroll 1
        for (unsigned task = warpMine; task < tasks; task += warpStride)
        {
            const unsigned pass = task / totalOutputs;
            const unsigned out = task % totalOutputs;
            const unsigned g = out / rank;
            const unsigned firstRow = pass * kServingWoRows;
            const unsigned left = rows - firstRow;
            const unsigned live = left < kServingWoRows ? left : kServingWoRows;
            const float *xBase = a.input + (static_cast<std::size_t>(firstRow) * groups + g) * groupWidth;
            float acc[kServingWoRows];
#pragma unroll
            for (unsigned r = 0u; r < kServingWoRows; ++r) acc[r] = 0.0f;

            if (a.format == WeightFormat::Q8_0)
            {
                const unsigned blocks = groupWidth / 32u;
                const std::uint8_t *wRow = static_cast<const std::uint8_t *>(a.weight) +
                    static_cast<std::size_t>(out) * blocks * math::kQ8BlockBytes;
#pragma unroll 1
                for (unsigned blk = 0u; blk < blocks; ++blk)
                {
                    const std::uint8_t *b = wRow + static_cast<std::size_t>(blk) * math::kQ8BlockBytes;
                    const std::uint16_t rawD = (lane == 0u)
                        ? static_cast<std::uint16_t>(__ldg(b) | (static_cast<unsigned>(__ldg(b + 1u)) << 8u))
                        : 0u;
                    const float d = __shfl_sync(0xffffffffu, math::halfToFloat(rawD), 0);
                    const float q = static_cast<float>(static_cast<std::int8_t>(__ldg(b + 2u + lane)));
                    const unsigned c = blk * 32u + lane;
#pragma unroll
                    for (unsigned r = 0u; r < kServingWoRows; ++r)
                    {
                        if (r >= live) break;
                        acc[r] = fmaf(d, q * xBase[static_cast<std::size_t>(r) * xRowStride + c], acc[r]);
                    }
                }
            }
            else if constexpr (AllowFloat)
            {
#pragma unroll 1
                for (unsigned c0 = 0u; c0 < groupWidth; c0 += 32u)
                {
                    const unsigned c = c0 + lane;
                    if (c < groupWidth)
                    {
                        const std::size_t wOff = static_cast<std::size_t>(out) * groupWidth + c;
                        const float w = a.format == WeightFormat::BF16
                            ? math::bf16ToFloat(__ldg(static_cast<const std::uint16_t *>(a.weight) + wOff))
                            : __ldg(static_cast<const float *>(a.weight) + wOff);
#pragma unroll
                        for (unsigned r = 0u; r < kServingWoRows; ++r)
                        {
                            if (r >= live) break;
                            acc[r] = fmaf(w, xBase[static_cast<std::size_t>(r) * xRowStride + c], acc[r]);
                        }
                    }
                }
            }
            else
            {
                cuda_detail::invalidDeviceState();
            }

#pragma unroll
            for (unsigned r = 0u; r < kServingWoRows; ++r)
            {
                if (r >= live) break;
                const float sum = cuda_detail::warpSum(acc[r]);
                if (lane == 0u)
                    a.output[static_cast<std::size_t>(firstRow + r) * totalOutputs + out] = sum;
            }
        }
        grid.sync();
    }

    /** @return Seat owning @p row (per-row array when reqFirst is set, else per-request window->owner). */
    __device__ __forceinline__ std::uint32_t servingSeatOf(const ServingVerifierArguments &sv, unsigned row)
    {
        return sv.reqFirst ? sv.seats.seat[row] : sv.seats.seat[row / sv.seatWidth];
    }

    /** @brief Pack per-seat raw keys (staged until attention finishes), commit compressor intervals/carries, select CSA shortlists and run paged sparse attention. */
    template<class Scratch>
    __device__ __forceinline__ void publishServingHistory(const PrefillIngressArgs &a, const ServingVerifierArguments &sv,
        unsigned rows, std::uint8_t *shared, std::uint32_t &sServingSeat, cooperative_groups::grid_group grid)
    {
        auto &scratch = *reinterpret_cast<Scratch *>(shared);
        if constexpr (std::is_same_v<Scratch, ServingHistoryScratch>)
            finishIngressQueryHeads(a, rows, scratch.head);
        else
            finishIngressQueryHeads(a, rows, scratch.ingress.head);
        __syncthreads();
        const DeepSeekV4CUDAVerifierPackRaw pendingPack{
            .rows = static_cast<int>(rows), .format = sv.layer.format,
            .currentKeys = sv.layer.currentKeys, .pendingRaw = sv.pendingRaw};
        for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
        {
            const int pos = a.rawFinish.positions[row];
            const unsigned rf = sv.reqFirst ? static_cast<unsigned>(sv.reqFirst[row]) : (row / sv.seatWidth) * sv.seatWidth;
            const unsigned rw = sv.reqWidth ? static_cast<unsigned>(sv.reqWidth[row]) : sv.seatWidth;
            if (pos < 0 || pos >= sv.layer.contextLimit || rf > row || rw < 1u || rf + rw > rows ||
                rw > static_cast<unsigned>(sv.layer.window) || servingSeatOf(sv, row) != servingSeatOf(sv, rf) ||
                pos != a.rawFinish.positions[rf] + static_cast<int>(row - rf))
                cuda_detail::invalidDeviceState();
            cuda_detail::packPendingRawRow<cuda_detail::kThreads>(pendingPack, row);
            __syncthreads();
        }
        unsigned compTask = 0u;
        const auto commitStream = [&](bool enabled, const DeepSeekV4CUDADecodeRowsCarry &c, const PreAttentionSeats::Compressor &sc) {
            if (!enabled) return;
            const auto width = static_cast<unsigned>(c.geometry.projectionWidth());
            for (unsigned r = 0u; r < rows; ++r)
            {
                const unsigned rf = sv.reqFirst ? static_cast<unsigned>(sv.reqFirst[r]) : (r / sv.seatWidth) * sv.seatWidth;
                if (rf != r) continue;
                const unsigned rw = sv.reqWidth ? static_cast<unsigned>(sv.reqWidth[r]) : sv.seatWidth;
                if (compTask % gridDim.x == blockIdx.x)
                {
                    if (!threadIdx.x) sServingSeat = servingSeatOf(sv, r);
                    __syncthreads();
                    for (unsigned off = 0u; off < rw; ++off)
                    {
                        const unsigned cur = r + off;
                        const CompressorPoolArgs cArgs{
                            .extent = {1, nullptr}, .geometry = c.geometry,
                            .positions = a.rawFinish.positions + cur,
                            .kv = c.projectedKV + static_cast<std::size_t>(cur) * width,
                            .score = c.projectedScore + static_cast<std::size_t>(cur) * width,
                            .ape = c.ape, .stateKV = sc.kv, .stateScore = sc.score,
                            .gain = c.gain, .eps = c.epsilon, .rope = c.rope,
                            .pool = sc.entries.section,
                            .paged = PieceSeat{&sServingSeat, sc.entries}};
                        cuda_detail::commitCompressorSingleRow<true>(cArgs, sc.kv, sc.score, scratch.interval);
                        __syncthreads();
                    }
                }
                ++compTask;
            }
        };
        commitStream(sv.layer.attentionCarry, sv.layer.attention, sv.seats.attention);
        commitStream(sv.layer.indexerCarry, sv.layer.indexer, sv.seats.indexer);
        grid.sync(); // Joins query heads, raw rings and compressor pool/carry commits.
        if (sv.layer.index)
        {
            const auto &i = sv.layer.shortlist;
            const int poolRows = sv.layer.contextLimit / 4;
            unsigned base = 0u;
            for (int row = 0; row < static_cast<int>(rows); ++row)
            {
                const int visible = (a.rawFinish.positions[row] + 1) / 4;
                const auto tiles = (static_cast<unsigned>(visible) + cuda_detail::kThreads - 1u) / cuda_detail::kThreads;
                if (const auto mine = firstVerifierTask(base); mine < base + tiles)
                {
                    if (!threadIdx.x) sServingSeat = servingSeatOf(sv, static_cast<unsigned>(row));
                    __syncthreads();
                    const IndexerTopKArgs idxArgs{
                        .extent = {static_cast<int>(rows), nullptr}, .heads = i.heads, .format = i.format,
                        .ratio = 4, .topK = i.topK, .poolRows = poolRows, .scoreRows = static_cast<int>(rows),
                        .positions = a.rawFinish.positions, .query = i.query, .weights = i.weights,
                        .weightScale = i.weightScale, .pool = sv.seats.indexer.entries.section,
                        .scores = i.scores, .selected = i.selected,
                        .paged = PieceSeat{&sServingSeat, sv.seats.indexer.entries}};
                    cuda_detail::scoreVisibleIndexerTile<false>(idxArgs, row, row, visible,
                        static_cast<int>((mine - base) * cuda_detail::kThreads),
                        static_cast<int>(gridDim.x * cuda_detail::kThreads),
                        shared + sizeof(cuda_detail::IndexerDotScratch),
                        *reinterpret_cast<cuda_detail::IndexerDotScratch *>(shared));
                    __syncthreads();
                }
                base += tiles;
            }
            grid.sync();
            for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
            {
                const int visible = (a.rawFinish.positions[row] + 1) / 4;
                const IndexerTopKArgs idxArgs{
                    .extent = {static_cast<int>(rows), nullptr}, .heads = i.heads, .format = i.format,
                    .ratio = 4, .topK = i.topK, .poolRows = poolRows, .scoreRows = static_cast<int>(rows),
                    .positions = a.rawFinish.positions, .query = i.query, .weights = i.weights,
                    .weightScale = i.weightScale, .pool = sv.seats.indexer.entries.section,
                    .scores = i.scores, .selected = i.selected};
                cuda_detail::publishIndexerShortlistRow(idxArgs, static_cast<int>(row), static_cast<int>(row),
                    visible, false, scratch.shortlist, poolRows);
                __syncthreads();
            }
            grid.sync();
        }
        const cuda_detail::ServingSparseAttentionArgs sa{
            .rows = static_cast<int>(rows), .window = sv.layer.window, .heads = sv.layer.heads,
            .ratio = sv.layer.ratio, .topK = sv.layer.index ? sv.layer.shortlist.topK : 0,
            .format = sv.layer.format, .scale = sv.layer.scale, .rope = sv.layer.rope,
            .query = sv.layer.query, .chunkKV = sv.layer.currentKeys, .sinks = sv.layer.sinks,
            .rawRing = sv.seats.ring, .pendingRaw = sv.pendingRaw, .pool = sv.seats.attention.entries,
            .selected = sv.layer.index ? sv.layer.shortlist.selected : nullptr,
            .output = sv.layer.output, .partial = sv.layer.partial};
        const auto groups = (static_cast<unsigned>(sa.heads) + cuda_detail::kAttentionHeadTile - 1u) / cuda_detail::kAttentionHeadTile;
        unsigned base = 0u;
        for (int row = 0; row < sa.rows; ++row)
        {
            const int pos = a.rawFinish.positions[row];
            const int live = verifierSparseRowSplits(pos, sa.window, sa.ratio, sa.topK).liveSplits;
            const auto seat = servingSeatOf(sv, static_cast<unsigned>(row));
            const unsigned rf = sv.reqFirst ? static_cast<unsigned>(sv.reqFirst[row]) : (static_cast<unsigned>(row) / sv.seatWidth) * sv.seatWidth;
            const int reqStartPos = a.rawFinish.positions[rf];
            const auto work = static_cast<unsigned>(live) * groups;
            for (auto task = firstVerifierTask(base); task < base + work; task += gridDim.x)
            {
                cuda_detail::publishSparseAttentionPartition<true>(sa,
                    cuda_detail::ServingSparseRow{row, pos, live, seat, reqStartPos, static_cast<int>(rf)},
                    static_cast<int>((task - base) % groups), static_cast<int>((task - base) / groups),
                    scratch.attention.partition, scratch.attention.tail);
                __syncthreads();
            }
            base += work;
        }
        grid.sync();
        // Attention readers are done with the pre-step raw rings; now commit staged raw records into per-seat rings.
        const std::size_t entryBytes = static_cast<std::size_t>(sv.layer.format.entryBytes());
        const unsigned entryWords = static_cast<unsigned>(entryBytes / sizeof(std::uint32_t));
        for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
        {
            const int pos = a.rawFinish.positions[row];
            const std::uint32_t seat = servingSeatOf(sv, row);
            const auto *src = reinterpret_cast<const std::uint32_t *>(sv.pendingRaw + static_cast<std::size_t>(row) * entryBytes);
            auto *dst = reinterpret_cast<std::uint32_t *>(
                sv.seats.ring + (static_cast<std::size_t>(seat) * sv.layer.window + static_cast<std::size_t>(pos % sv.layer.window)) * entryBytes);
            for (unsigned w = threadIdx.x; w < entryWords; w += cuda_detail::kThreads) dst[w] = src[w];
        }
        for (auto task = blockIdx.x; task < static_cast<unsigned>(sa.rows) * groups; task += gridDim.x)
        {
            const int row = static_cast<int>(task / groups);
            const int pos = a.rawFinish.positions[row];
            const int live = verifierSparseRowSplits(pos, sa.window, sa.ratio, sa.topK).liveSplits;
            cuda_detail::combineSparseAttentionGroup<true>(sa,
                cuda_detail::ServingSparseRow{row, pos, live, 0u, 0, 0}, static_cast<int>(task % groups));
        }
        grid.sync();
    }

    /** @brief General all-codebook serving ingress (split from history/output so all 5 CUDA archs stay zero-spill). */
    union ServingGeneralIngressScratch
    {
        PrefillIngressScratch ingress;
        cuda_detail::HCReadScratch hcRead;
    };
    static_assert(alignof(ServingGeneralIngressScratch) <= 16);

    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4ServingIngressGeneral(
        const __grid_constant__ PrefillIngressArgs a)
    {
        const auto rows = static_cast<unsigned>(a.rows.physicalRows());
        if (!rows) cuda_detail::invalidDeviceState();
        extern __shared__ __align__(16) std::uint8_t shared[];
        auto &scratch = *reinterpret_cast<ServingGeneralIngressScratch *>(shared);
        const auto grid = cooperative_groups::this_grid();
        constexpr auto domain = wave::bk::ResidentBK64TileDomain::AllCodebooks;
        constexpr auto form = wave::ResidentFloatingTileForm::CompactWarpColumn;
        publishPriorFFN(a, rows, grid);
        const auto finishWave = [&](unsigned phase) {
            if (phase == 0)
            {
                for (unsigned row = blockIdx.x; row < rows; row += gridDim.x)
                {
                    cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                        cuda_detail::HCReadSchedule::DecodeIngress>(a.read, static_cast<int>(row), scratch.hcRead);
                    __syncthreads();
                }
            }
            else finishIngressBottleneckAndRaw(a, rows, scratch.ingress.head);
            grid.sync();
        };
        if constexpr (kSeparateFirstWaves)
        {
            wave::publishResidentProjectionWave<domain, false, form>(a.mix, a.bank, rows, scratch.ingress.projection, grid);
            finishWave(0);
            wave::publishResidentProjectionWave<domain, false, form>(a.normalized, a.bank, rows, scratch.ingress.projection, grid);
            finishWave(1);
        }
        else
        {
#pragma unroll 1
            for (unsigned phase = 0; phase != 2; ++phase)
            {
                const auto view = phase == 0 ? PortableWave(a.mix) : PortableWave(a.normalized);
                if (view.packs) wave::publishResidentDenseK32(view.input, view.reduction, rows, a.bank, grid);
                wave::publishResidentProjectionWaveTiles<domain, false, form>(view, a.bank, rows, scratch.ingress.projection, grid,
                    [&](unsigned r, unsigned k) { return view.input[static_cast<std::size_t>(r) * view.reduction + k]; }, view.input);
                finishWave(phase);
            }
        }
        wave::publishResidentProjectionWave<domain, false, form>(a.query, a.bank, rows, scratch.ingress.projection, grid);
    }

    /** @brief General output projections of all codebooks over @p shared. */
    __device__ __forceinline__ void executeServingOutputGeneral(const ServingVerifierArguments &sv, std::uint8_t *shared)
    {
        const auto rows = static_cast<unsigned>(sv.layer.rows);
        if (!rows) cuda_detail::invalidDeviceState();
        auto &scratch = *reinterpret_cast<post_attention::PrefillOutputScratch *>(shared);
        const auto grid = cooperative_groups::this_grid();
        constexpr auto domain = wave::bk::ResidentBK64TileDomain::AllCodebooks;
        constexpr auto form = wave::ResidentFloatingTileForm::CompactWarpColumn;
        post_attention::publishPrefillLowRank(sv.output, rows, scratch, grid);
        wave::publishResidentProjectionWave<domain, false, form>(sv.output.output, sv.output.bank, rows, scratch.projection, grid);
    }

    /** @brief General all-codebook serving attention output: wo_a + wo_b (zero-spill across all 5 CUDA archs). */
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4ServingOutputGeneral(
        const __grid_constant__ ServingVerifierArguments sv)
    {
        extern __shared__ __align__(16) std::uint8_t shared[];
        executeServingOutputGeneral(sv, shared);
    }

    /** @brief High-occupancy (3-4 CTAs/SM, 4 KB SMEM, L1I-fit) serving ingress: priorFFN, mix, HC read, norm, bottleneck, query. */
    template<bool AllowFloat>
    __device__ __forceinline__ void executeServingIngressFast(const PrefillIngressArgs &a, ServingIngressScratch &scratch)
    {
        const auto rows = static_cast<unsigned>(a.rows.physicalRows());
        if (!rows) cuda_detail::invalidDeviceState();
        const auto grid = cooperative_groups::this_grid();
        publishPriorFFN(a, rows, grid);
        verifier_rows::publishQ8OrFloat<AllowFloat>(a.mix, a.bank, rows, scratch.q8, grid);
        {
            const auto rRead = static_cast<unsigned>(a.rows.physicalRows());
            for (unsigned row = blockIdx.x; row < rRead; row += gridDim.x)
            {
                cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                    cuda_detail::HCReadSchedule::DecodeIngress>(a.read, static_cast<int>(row), scratch.hcRead);
                __syncthreads();
            }
            grid.sync();
        }
        {
            const auto rNorm = static_cast<unsigned>(a.rows.physicalRows());
            verifier_rows::publishQ8OrFloat<AllowFloat>(a.normalized, a.bank, rNorm, scratch.q8, grid);
            finishIngressBottleneckAndRaw(a, rNorm, scratch.head);
            grid.sync();
        }
        verifier_rows::publishQ8OrFloat<AllowFloat>(a.query, a.bank,
            static_cast<unsigned>(a.rows.physicalRows()), scratch.q8, grid);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads, 2) void deepSeekV4ServingIngressQ8(
#else
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4ServingIngressQ8(
#endif
        const __grid_constant__ PrefillIngressArgs a)
    {
        __shared__ ServingIngressScratch scratch;
        executeServingIngressFast<false>(a, scratch);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads, 2) void deepSeekV4ServingIngressFast(
#else
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4ServingIngressFast(
#endif
        const __grid_constant__ PrefillIngressArgs a)
    {
        __shared__ ServingIngressScratch scratch;
        executeServingIngressFast<true>(a, scratch);
    }

    /** @brief Dedicated serving history/compressor/CSA-indexer/paged-sparse-attention kernel (isolated from dense GEMM occupancy). */
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4ServingHistoryKernel(
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ ServingVerifierArguments sv)
    {
        const auto rows = static_cast<unsigned>(a.rows.physicalRows());
        if (!rows || rows != static_cast<unsigned>(sv.layer.rows)) cuda_detail::invalidDeviceState();
        extern __shared__ __align__(16) std::uint8_t servingHistoryShared[];
        __shared__ std::uint32_t sServingSeat;
        publishServingHistory<ServingHistoryScratch>(a, sv, rows, servingHistoryShared, sServingSeat,
            cooperative_groups::this_grid());
    }

    /** @brief High-occupancy (3-4 CTAs/SM, 4 KB SMEM, L1I-fit) serving attention output: wo_a + wo_b. */
    template<bool AllowFloat>
    __device__ __forceinline__ void executeServingOutputFast(const ServingVerifierArguments &sv, ServingOutputScratch &scratch)
    {
        const auto rows = static_cast<unsigned>(sv.layer.rows);
        if (!rows) cuda_detail::invalidDeviceState();
        const auto grid = cooperative_groups::this_grid();
        publishServingLowRankFast<AllowFloat>(sv.output.lowRank, rows, scratch.lowRank, grid);
        verifier_rows::publishQ8OrFloat<AllowFloat>(sv.output.output, sv.output.bank, rows, scratch.q8, grid);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads, 3) void deepSeekV4ServingOutputQ8(
#else
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4ServingOutputQ8(
#endif
        const __grid_constant__ ServingVerifierArguments sv)
    {
        __shared__ ServingOutputScratch scratch;
        executeServingOutputFast<false>(sv, scratch);
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads, 2) void deepSeekV4ServingOutputFast(
#else
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4ServingOutputFast(
#endif
        const __grid_constant__ ServingVerifierArguments sv)
    {
        __shared__ ServingOutputScratch scratch;
        executeServingOutputFast<true>(sv, scratch);
    }

    /**
     * @brief The history kernel and behind it the output projection, in one grid.
     *
     * The phases and their arithmetic are those of the two separate kernels. The attention ends with a grid join, so the output
     * reads complete rows, and the two phases share the block's dynamic memory one after the other.
     */
    template<bool General>
    __device__ __forceinline__ void executeServingHistoryOutput(const PrefillIngressArgs &a, const ServingVerifierArguments &sv,
        std::uint8_t *shared, std::uint32_t &seat)
    {
        const auto rows = static_cast<unsigned>(a.rows.physicalRows());
        if (!rows || rows != static_cast<unsigned>(sv.layer.rows)) cuda_detail::invalidDeviceState();
        publishServingHistory<ServingHistoryScratch>(a, sv, rows, shared, seat, cooperative_groups::this_grid());
        if constexpr (General) executeServingOutputGeneral(sv, shared);
        else executeServingOutputFast<true>(sv, *reinterpret_cast<ServingOutputScratch *>(shared));
    }
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4ServingHistoryOutputFast(
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ ServingVerifierArguments sv)
    {
        extern __shared__ __align__(16) std::uint8_t servingHistoryShared[];
        __shared__ std::uint32_t sServingSeat;
        executeServingHistoryOutput<false>(a, sv, servingHistoryShared, sServingSeat);
    }
    extern "C" __global__ __launch_bounds__(cuda_detail::kThreads) void deepSeekV4ServingHistoryOutputGeneral(
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ ServingVerifierArguments sv)
    {
        extern __shared__ __align__(16) std::uint8_t servingHistoryShared[];
        __shared__ std::uint32_t sServingSeat;
        executeServingHistoryOutput<true>(a, sv, servingHistoryShared, sServingSeat);
    }
}

struct VerifierPreSumProgram::Impl
{
    PrefillIngressArgs ingress;
    VerifierPreSumArguments banks;
    ServingVerifierArguments serving;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
    bool rowTiles;
    bool splitServing = false;
    std::optional<NativeCooperativeKernelAdmission> servingHistory;
    std::optional<NativeCooperativeKernelAdmission> servingOutput;
    unsigned historyBlocks = 0u;
    unsigned outputBlocks = 0u;
};

VerifierPreSumProgram VerifierPreSumProgram::prepare(DeviceId device, const DecodeIngressBinding &ingress,
    const std::optional<DSparkHCTape> &priorTape, const VerifierBankBinding &banks,
    const AttentionOutputPartialBinding &output, std::uint64_t generation, NativeCoResidencyReservation reserve)
{
    const auto check = [](bool ok, const char *why) {
        if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 verifier pre-sum: ") + why);
    };
    const auto projections = PrefillIngressProgram::prepareExactProjections(device, ingress, generation, priorTape);
    const auto &a = projections.impl_->arguments;
    const int rows = a.rows.physicalRows();
    const auto &s = banks.sparse;
    check(!output.raw, "the output projection cannot write the committed ring");
    check(a.member == IngressMember::Original && !a.bf16Trunk && !a.mix.fixedKDouble && !a.normalized.fixedKDouble &&
        !a.query.fixedKDouble, "the projections must have the arithmetic of serial decode");
    check(banks.raw.rows == rows && s.rows == rows && banks.raw.currentKeys == a.rawFinish.data && s.chunkKV == a.rawFinish.data &&
        banks.raw.pendingRaw && banks.raw.pendingRaw == s.pendingRaw && banks.raw.format.headDim == s.format.headDim &&
        banks.raw.format.ropeDim == s.format.ropeDim && banks.raw.format.headDim == a.rawFinish.headDim && a.rawFinish.positions,
        "the pending raw records need the projected keys of the same rows");
    check(s.query == a.queryFinish.data && s.heads == a.queryFinish.heads && s.format.headDim == a.queryFinish.headDim &&
        s.originalFrontier, "attention needs the projected queries and the frontier");
    (void)requireVerifierSparse(s);
    const auto role = [&](NormalizedRole r) {
        const auto i = static_cast<unsigned>(r);
        return i < a.normalized.count ? a.normalized.projections[i].output : nullptr;
    };
    const auto compressor = [&](const std::optional<DeepSeekV4CUDAVerifierCompressor> &c, CompressedStream stream,
                                NormalizedRole kv, NormalizedRole score, const std::uint8_t *reader) {
        if (!c) return DeepSeekV4CUDAVerifierCompressor{};
        requireVerifierCompressor(*c);
        check(c->rows == rows && c->contextLimit == s.contextLimit && c->originalFrontier == s.originalFrontier &&
            c->geometry.stream == stream && c->geometry.ratio == s.ratio && c->kv == role(kv) && c->score == role(score) && c->pool == reader,
            "a compressor lost its projections, its rows or its reader");
        return *c;
    };
    check(banks.attention.has_value() == (s.ratio != 0) && banks.indexer.has_value() == (s.ratio == 4) &&
        banks.select.has_value() == (s.ratio == 4), "the operations do not match the compression of the layer");
    VerifierPreSumArguments v{.raw = banks.raw,
        .attention = compressor(banks.attention, CompressedStream::Attention, NormalizedRole::CompressorKV,
            NormalizedRole::CompressorGate, s.pendingPool),
        .indexer = compressor(banks.indexer, CompressedStream::Indexer, NormalizedRole::IndexKV, NormalizedRole::IndexGate,
            banks.select ? banks.select->pendingPool : nullptr),
        .select = {}, .sparse = s, .output = post_attention::preparePrefillProjectionTiles(device, a.rows, output)};
    check(v.output.lowRank.input == s.output && static_cast<std::int64_t>(v.output.lowRank.groups) * v.output.lowRank.groupWidth ==
        static_cast<std::int64_t>(s.heads) * s.format.headDim, "the output projection does not read this attention");
    auto shared = sizeof(VerifierPreSumScratch);
    if (banks.select)
    {
        const auto &i = *banks.select;
        check(i.rows == rows && i.contextLimit == s.contextLimit && i.originalFrontier == s.originalFrontier && i.query == a.indexFinish.data &&
            i.heads == a.indexFinish.heads && i.format.headDim == a.indexFinish.headDim && i.weights == role(NormalizedRole::IndexWeight) &&
            i.selected == s.selected && i.topK == s.topK, "the selection lost its query, its weights or its reader");
        shared = std::max(shared, sizeof(cuda_detail::IndexerDotScratch) + requireVerifierIndexer(i));
        v.select = i;
    }
    const bool rowTiles = verifier_rows::admits(a.mix) && verifier_rows::admits(a.normalized) && verifier_rows::admits(a.query) &&
        verifier_rows::admits(v.output.output);
    const auto native = Native::prepare(device, rowTiles ? reinterpret_cast<const void *>(deepSeekV4VerifierPreSumBF16)
        : reinterpret_cast<const void *>(deepSeekV4VerifierPreSum), cuda_detail::kThreads,
        shared, generation, NativeResidentLaunchPolicy::Cooperative, reserve);
    const auto resident = native.maximumGrid(), live = static_cast<unsigned>(rows);
    const auto blocks = std::min(resident, std::max(prefillIngressGrid(a, live, resident), post_attention::prefillProjectionWork(v.output, live)));
    return VerifierPreSumProgram(std::make_shared<const Impl>(Impl{a, v, {}, native, blocks, rowTiles, false}));
}

VerifierPreSumProgram VerifierPreSumProgram::prepareServing(DeviceId device, const DecodeIngressBinding &ingress,
    const std::optional<DSparkHCTape> &priorTape, const VerifierServingBinding &serving,
    const AttentionOutputPartialBinding &output, std::uint64_t generation, NativeCoResidencyReservation reserve)
{
    const auto check = [](bool ok, const char *why) {
        if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 serving verifier pre-sum: ") + why);
    };
    const auto projections = PrefillIngressProgram::prepareExactProjections(device, ingress, generation, priorTape);
    const auto &a = projections.impl_->arguments;
    const int rows = a.rows.physicalRows();
    const auto &s = serving.layer;
    const auto &seats = serving.seats;
    check(!output.raw, "the output projection cannot write the committed ring");
    check(a.member == IngressMember::Original && !a.bf16Trunk && !a.mix.fixedKDouble && !a.normalized.fixedKDouble &&
        !a.query.fixedKDouble, "the projections must have the arithmetic of serial decode");
    check(s.rows == rows && s.contextLimit > 0 && s.window > 1 && s.heads == a.queryFinish.heads &&
        s.format.headDim == a.queryFinish.headDim && s.format.headDim == a.rawFinish.headDim &&
        s.format.valid() && s.format.ropeDim == s.rope.ropeDim && s.scale > 0.0f && std::isfinite(s.scale) &&
        s.query == a.queryFinish.data && s.currentKeys == a.rawFinish.data && s.sinks && s.output && s.partial &&
        s.output != s.partial && s.output != s.query && s.output != s.currentKeys &&
        a.rawFinish.positions && a.queryFinish.positions == a.rawFinish.positions,
        "serving pre-sum lost its projected queries, keys or attention outputs");
    check(seats.seat && seats.ring && serving.pendingRaw && seats.ring != serving.pendingRaw &&
        (reinterpret_cast<std::uintptr_t>(seats.ring) % sizeof(std::uint32_t)) == 0u &&
        (reinterpret_cast<std::uintptr_t>(serving.pendingRaw) % sizeof(std::uint32_t)) == 0u &&
        (static_cast<std::size_t>(s.format.entryBytes()) % sizeof(std::uint32_t)) == 0u &&
        (serving.reqFirst != nullptr) == (serving.reqWidth != nullptr) &&
        (serving.reqFirst || (serving.seatWidth >= 1u && static_cast<unsigned>(rows) % serving.seatWidth == 0u &&
            serving.seatWidth <= static_cast<unsigned>(s.window))),
        "serving pre-sum requires aligned per-seat ring, pending raw scratch and valid request-width layout");
    check(s.attentionCarry == (s.ratio != 0) && s.indexerCarry == (s.ratio == 4) && s.index == (s.ratio == 4),
        "serving pre-sum operations do not match the compression of the layer");
    const auto role = [&](NormalizedRole r) {
        const auto i = static_cast<unsigned>(r);
        return i < a.normalized.count ? a.normalized.projections[i].output : nullptr;
    };
    if (s.attentionCarry)
        check(seats.attention.kv && seats.attention.score && seats.attention.entries.table &&
            seats.attention.entries.entry_bytes == static_cast<std::uint32_t>(s.attention.geometry.entryBytes()) &&
            s.attention.geometry.stream == CompressedStream::Attention && s.attention.geometry.ratio == s.ratio &&
            s.attention.projectedKV == role(NormalizedRole::CompressorKV) &&
            s.attention.projectedScore == role(NormalizedRole::CompressorGate),
            "serving pre-sum lost its per-seat attention compressor state or projection roles");
    if (s.indexerCarry)
        check(seats.indexer.kv && seats.indexer.score && seats.indexer.entries.table &&
            seats.indexer.entries.entry_bytes == static_cast<std::uint32_t>(s.indexer.geometry.entryBytes()) &&
            s.indexer.geometry.stream == CompressedStream::Indexer && s.indexer.geometry.ratio == 4 &&
            s.indexer.projectedKV == role(NormalizedRole::IndexKV) &&
            s.indexer.projectedScore == role(NormalizedRole::IndexGate),
            "serving pre-sum lost its per-seat indexer compressor state or projection roles");
    auto outTiles = post_attention::preparePrefillProjectionTiles(device, a.rows, output);
    check(outTiles.lowRank.input == s.output && static_cast<std::int64_t>(outTiles.lowRank.groups) * outTiles.lowRank.groupWidth ==
        static_cast<std::int64_t>(s.heads) * s.format.headDim, "the output projection does not read this attention");
    const bool fastIngress = verifier_rows::admitsQ8OrFloat(a.mix) &&
        verifier_rows::admitsQ8OrFloat(a.normalized) && verifier_rows::admitsQ8OrFloat(a.query);
    const bool pureQ8Ingress = fastIngress &&
        verifier_rows::admitsQ8Only(a.mix) && verifier_rows::admitsQ8Only(a.normalized) &&
        verifier_rows::admitsQ8Only(a.query);
    const bool fastOutput = outTiles.stripeReader != post_attention::PrefillOutputStripeReader::CountedFixedKDouble &&
        outTiles.fullReader != post_attention::PrefillOutputFullReader::CountedFixedKDouble &&
        verifier_rows::admitsQ8OrFloat(outTiles.output);
    const bool pureQ8Output = fastOutput && outTiles.lowRank.format == WeightFormat::Q8_0 &&
        verifier_rows::admitsQ8Only(outTiles.output);
    std::size_t idxSharedTotal = 0u;
    if (s.index)
    {
        const auto &i = s.shortlist;
        check(i.heads == a.indexFinish.heads && i.format.headDim == a.indexFinish.headDim && i.format.valid() && !i.format.fp8() &&
            i.topK > 0 && i.weightScale > 0.0f && std::isfinite(i.weightScale) && i.query == a.indexFinish.data &&
            i.weights == role(NormalizedRole::IndexWeight) && i.selected && (s.contextLimit < 4 || i.scores),
            "serving pre-sum lost its indexer operands");
        const auto idxShared = cuda_detail::indexerScoreSharedBytes(i.heads, i.format.headDim);
        check(idxShared + sizeof(float) * cuda_detail::kIndexerHeadTile * cuda_detail::kIndexerDotStride <= 48 * 1024,
            "serving pre-sum indexer query exceeds the shared-memory budget");
        idxSharedTotal = sizeof(cuda_detail::IndexerDotScratch) + idxShared;
    }
    ServingVerifierArguments sv{s, seats, serving.seatWidth, serving.reqFirst, serving.reqWidth, serving.pendingRaw, outTiles};
    const auto live = static_cast<unsigned>(rows);
    const unsigned woPasses = (live + kServingWoRows - 1u) / kServingWoRows;
    const unsigned woTotalOutputs = static_cast<unsigned>(sv.output.lowRank.groups) * static_cast<unsigned>(sv.output.lowRank.rank);
    const unsigned woWork = (woTotalOutputs * woPasses + cuda_detail::kWarps - 1u) / cuda_detail::kWarps;
    const auto outputShared = !serving.joinsOutput ? std::size_t{0} : fastOutput ? sizeof(ServingOutputScratch) : sizeof(post_attention::PrefillOutputScratch);
    const auto historyShared = std::max({sizeof(ServingHistoryScratch), idxSharedTotal, outputShared});
    const auto historyNative = Native::prepare(device,
        !serving.joinsOutput ? reinterpret_cast<const void *>(deepSeekV4ServingHistoryKernel)
            : fastOutput ? reinterpret_cast<const void *>(deepSeekV4ServingHistoryOutputFast)
                         : reinterpret_cast<const void *>(deepSeekV4ServingHistoryOutputGeneral),
        cuda_detail::kThreads, historyShared, generation, NativeResidentLaunchPolicy::Cooperative, reserve);
    const unsigned headWork = live * static_cast<unsigned>(a.queryFinish.heads + (s.index ? s.shortlist.heads : 0));
    const unsigned sparseWork = live * ((static_cast<unsigned>(s.heads) + cuda_detail::kAttentionHeadTile - 1u) / cuda_detail::kAttentionHeadTile) *
        static_cast<unsigned>(kDeepSeekV4SparseAttentionChunks);
    const unsigned idxWork = s.index ? live * static_cast<unsigned>((s.contextLimit / 4 + static_cast<int>(cuda_detail::kThreads) - 1) / static_cast<int>(cuda_detail::kThreads)) : 0u;
    const unsigned attentionWork = std::max({headWork, sparseWork, idxWork, live});

    const auto ingressNative = fastIngress
        ? Native::prepare(device,
            pureQ8Ingress ? reinterpret_cast<const void *>(deepSeekV4ServingIngressQ8)
                          : reinterpret_cast<const void *>(deepSeekV4ServingIngressFast),
            cuda_detail::kThreads, 0u, generation, NativeResidentLaunchPolicy::Cooperative, reserve)
        : Native::prepare(device,
            reinterpret_cast<const void *>(deepSeekV4ServingIngressGeneral),
            cuda_detail::kThreads, sizeof(ServingGeneralIngressScratch), generation, NativeResidentLaunchPolicy::Cooperative, reserve);
    const auto outputNative = serving.joinsOutput ? std::nullopt : std::optional{fastOutput
        ? Native::prepare(device,
            pureQ8Output ? reinterpret_cast<const void *>(deepSeekV4ServingOutputQ8)
                         : reinterpret_cast<const void *>(deepSeekV4ServingOutputFast),
            cuda_detail::kThreads, 0u, generation, NativeResidentLaunchPolicy::Cooperative, reserve)
        : Native::prepare(device,
            reinterpret_cast<const void *>(deepSeekV4ServingOutputGeneral),
            cuda_detail::kThreads, sizeof(post_attention::PrefillOutputScratch), generation, NativeResidentLaunchPolicy::Cooperative, reserve)};

    unsigned ingressWork = prefillIngressGrid(a, live, ingressNative.maximumGrid());
    if (fastIngress)
    {
        ingressWork = std::max(ingressWork, verifier_rows::q8OrFloatWork(a.mix, live));
        ingressWork = std::max(ingressWork, verifier_rows::q8OrFloatWork(a.normalized, live));
        ingressWork = std::max(ingressWork, verifier_rows::q8OrFloatWork(a.query, live));
    }
    const unsigned ingressBlocks = std::min(ingressNative.maximumGrid(), ingressWork);
    const unsigned outputWork = fastOutput
        ? std::max(woWork, verifier_rows::q8OrFloatWork(sv.output.output, live))
        : std::max(post_attention::prefillProjectionWork(sv.output, live), woWork);
    const unsigned historyBlocks = std::min(historyNative.maximumGrid(), serving.joinsOutput ? std::max(attentionWork, outputWork) : attentionWork);
    const unsigned outputBlocks = outputNative ? std::min(outputNative->maximumGrid(), outputWork) : 0u;

    return VerifierPreSumProgram(std::make_shared<const Impl>(Impl{
        a, {}, sv, ingressNative, ingressBlocks, fastIngress && fastOutput, true,
        historyNative, outputNative, historyBlocks, outputBlocks}));
}

void VerifierPreSumProgram::record(void *stream, std::uint64_t generation) const
{
    auto ingress = impl_->ingress;
    if (impl_->splitServing)
    {
        auto serving = impl_->serving;
        void *inArgs[]{&ingress};
        void *histArgs[]{&ingress, &serving};
        void *outArgs[]{&serving};
        Native::launch(impl_->native, inArgs, impl_->blocks, stream, generation);
        Native::launch(*impl_->servingHistory, histArgs, impl_->historyBlocks, stream, generation);
        if (impl_->servingOutput) Native::launch(*impl_->servingOutput, outArgs, impl_->outputBlocks, stream, generation);
        return;
    }
    auto banks = impl_->banks;
    void *arguments[]{&ingress, &banks};
    Native::launch(impl_->native, arguments, impl_->blocks, stream, generation);
}

unsigned VerifierPreSumProgram::blocks() const noexcept { return impl_->blocks; }

bool VerifierPreSumProgram::usesRowTiles() const noexcept { return impl_->rowTiles; }
} // namespace llaminar2::deepseek4::cuda

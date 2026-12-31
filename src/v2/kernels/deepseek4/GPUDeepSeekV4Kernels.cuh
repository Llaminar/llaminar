/**
 * @file GPUDeepSeekV4Kernels.cuh
 * @brief Standalone DeepSeek-V4 primitive __global__ kernels and IDeepSeekV4Kernels host bundle.
 *
 * Shared device helpers and inline host utilities live in GPUDeepSeekV4Primitives.cuh
 * so parallel backend translation units never compile duplicate primitive kernels.
 */
#pragma once
#include "GPUDeepSeekV4Primitives.cuh"

namespace llaminar2::deepseek4
{
namespace DSV4_BACKEND_NAMESPACE
{
/** @brief Original one-CTA-per-row HC adapter; counted launches prove their actual submitted geometry. */
template<bool Counted = false>
__global__ __launch_bounds__(kThreads) void hcReadKernel(HCReadArgs a)
{
    const int row = static_cast<int>(blockIdx.x);
    const int live = liveRows(a.extent);
    if constexpr (Counted)
        if (live == 0 || gridDim.x != static_cast<unsigned>(live)) invalidDeviceState();
    if (row >= live) return;
    __shared__ HCReadScratch scratch;
    executeHCReadRow<false, HCCoefficientOwnership::Cell>(a, row, scratch);
}

/** @brief Original one-thread-per-output-column HC publication adapter. */
template<bool Counted = false>
__global__ __launch_bounds__(kThreads) void hcWriteKernel(HCWriteArgs a)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const std::size_t r = index / a.hidden;
    const int d = static_cast<int>(index % a.hidden);
    if (index >= hcLiveColumns<Counted>(a.extent, a.hidden)) return;
    publishHCColumn(a, r, d, a.block[index]);
}

/** @brief Publish the selected live embedding column into every HC copy, without an intermediate write. */
template<bool Counted = false, bool WithImages = false>
__global__ __launch_bounds__(kThreads) void hcExpandKernel(HCExpandArgs a)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const std::size_t r = index / a.hidden;
    const int d = static_cast<int>(index % a.hidden);
    if (index >= hcLiveColumns<Counted>(a.extent, a.hidden)) return;
    const float *source = a.input + index;
    if constexpr (WithImages)
    {
        const int mapped = a.image.sourceRow(static_cast<int>(r));
        if (mapped < 0) invalidDeviceState();
        if (mapped) source = a.image.bank + static_cast<std::size_t>(mapped - 1) * a.hidden + d;
    }
    const float v = *source;
    for (int j = 0; j < a.hc; ++j) a.output[(r * a.hc + j) * a.hidden + d] = v;
}

/** @brief Original one-CTA-per-head launch adapter. */
__global__ __launch_bounds__(kThreads) void headNormRopeKernel(HeadNormRopeArgs a)
{
    const int task = static_cast<int>(blockIdx.x);
    if (task / a.heads >= liveRows(a.extent)) return;
    __shared__ HeadNormRopeTileScratch scratch;
    executeHeadNormRopeTile(a, task, scratch);
}

__global__ __launch_bounds__(kThreads) void compressorStoreKernel(CompressorStoreArgs a)
{
    const int width = a.geometry.projectionWidth();
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x;
    const std::size_t r = index / width;
    const int c = static_cast<int>(index % width);
    const int live = liveRows(a.extent);
    if (r >= static_cast<std::size_t>(live)) return;
    const int start = contiguousStart(a.positions, static_cast<int>(r));
    const int pos = start + static_cast<int>(r);
    const int states = a.geometry.stateRows();
    // Only the final stateRows() positions survive; each slot has one writer.
    if (pos <= start + live - 1 - states) return;
    const std::size_t slot = static_cast<std::size_t>(pos % states) * width + c;
    a.stateKV[slot] = a.kv[index];
    a.stateScore[slot] = a.score[index] + a.ape[static_cast<std::size_t>(pos % a.geometry.ratio) * width + c];
}

/** @brief Preserve the original separate prefill pooling and carry lifetimes. */
__global__ __launch_bounds__(kThreads) void compressorPoolKernel(CompressorPoolArgs a)
{
    const int r = static_cast<int>(blockIdx.x);
    if (r >= liveRows(a.extent)) return;
    const int start = contiguousStart(a.positions, r);
    const int pos = start + r;
    if ((pos + 1) % a.geometry.ratio == 0)
        publishCompletedCompressorInterval(a, start, pos / a.geometry.ratio);
}

#if defined(DSV4_CUDA)
/** @brief Original standalone arithmetic oracle for the same fixed-row commit. */
__global__ __launch_bounds__(kThreads) void compressorCommitSingleRowKernel(CompressorPoolArgs a,
    float *stateKV, float *stateScore)
{
    __shared__ CompressorIntervalScratch scratch;
    commitCompressorSingleRow(a, stateKV, stateScore, scratch);
}
#endif
/** @brief Standalone adapter for declared raw publications outside a native live program. */
__global__ __launch_bounds__(kThreads) void rawStoreKernel(RawStoreArgs a)
{
    const int r = static_cast<int>(blockIdx.x);
    const int live = liveRows(a.extent);
    if (r >= live) return;
    const int start = contiguousStart(a.positions, r);
    const int pos = start + r;
    if (pos > start + live - 1 - a.window) packRawRingRow(a, r, pos);
}

/** @brief Standalone score publication keeps the original fixed-shape diagnostic operator. */
__global__ __launch_bounds__(kThreads) void indexerScoreKernel(IndexerTopKArgs a, int rowBase)
{
    const int passRow = static_cast<int>(blockIdx.y);
    const int row = rowBase + passRow;
    if (row >= liveRows(a.extent)) return;
    const int visible = min((a.positions[row] + 1) / a.ratio, a.poolRows);
    const int first = static_cast<int>(blockIdx.x) * kThreads;
    if (first < visible)
        scoreVisibleIndexerTile(a, row, passRow, visible, first, static_cast<int>(gridDim.x) * kThreads);
}

/** @brief Preserve the standalone score/selection boundary for explicit diagnostic callers. */
__global__ __launch_bounds__(kThreads) void indexerSelectKernel(IndexerTopKArgs a, int rowBase)
{
    const int passRow = static_cast<int>(blockIdx.x);
    const int row = rowBase + passRow;
    if (row < liveRows(a.extent))
        publishIndexerShortlistRow(a, row, passRow, min((a.positions[row] + 1) / a.ratio, a.poolRows), false);
}

template<bool NativeLive = false, class AttentionArgs = SparseAttentionArgs>
__global__ __launch_bounds__(kThreads, NativeLive ? kCountedSparseMinBlocksPerSM : 1)
void sparseAttentionKernel(AttentionArgs a)
{
    sparseAttentionBody<NativeLive>(a, SparseFP32Publication{});
}

/** @brief Standalone original split arithmetic for the kernel API and bytewise oracle. */
template<bool Compact = false>
__global__ __launch_bounds__(kThreads) void sparseAttentionChunkedKernel(SparseAttentionArgs a)
{
    const int groups = (a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile;
    const int chunks = a.keyChunks > 0 ? a.keyChunks : 1;
    const int cg = Compact ? 0 : static_cast<int>(blockIdx.x) / chunks;
    if constexpr (Compact)
        if (gridDim.x != static_cast<unsigned>(groups) || gridDim.y > static_cast<unsigned>(chunks) || gridDim.z != 1u)
            invalidDeviceState();
    __shared__ SparsePartitionScratch scratch;
    publishSparseAttentionPartition<Compact>(a, Compact ? 0 : cg / groups,
        Compact ? static_cast<int>(blockIdx.x) : cg % groups,
        Compact ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x) % chunks, scratch);
}

/** @brief Standalone ordered epilogue keeps the public kernel/oracle path. */
template<bool Compact = false>
__global__ __launch_bounds__(kThreads) void sparseAttentionCombineKernel(SparseAttentionArgs a)
{
    const int groups = (a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile;
    combineSparseAttentionGroup<Compact>(a, static_cast<int>(blockIdx.x) / groups, static_cast<int>(blockIdx.x) % groups);
}

/** @brief Original `(output tile, row tile)` adapter shares the resident projection body. */
__global__ __launch_bounds__(kThreads) void groupedProjectionKernel(GroupedProjectionArgs a)
{
    const int live = liveRows(a.extent);
    const int r0 = static_cast<int>(blockIdx.y) * kProjectionRowTile;
    if (r0 >= live) return;
    __shared__ float inputTile[kProjectionRowTile][kProjectionColumns];
    executeGroupedProjectionTile(a, static_cast<int>(blockIdx.x), r0, min(kProjectionRowTile, live - r0), inputTile);
}

/** @brief A one-group mixer over a few fixed rows: the same bits with one warp per (row, output). */
__global__ __launch_bounds__(kThreads) void mixerWarpKernel(GroupedProjectionArgs a)
{
    publishMixerWarps(a, static_cast<unsigned>(a.extent.rows));
}

__global__ __launch_bounds__(kThreads) void routeKernel(SqrtSoftplusRouteArgs a)
{
    const int r = static_cast<int>(blockIdx.x);
    if (r >= liveRows(a.extent)) return;
    if (threadIdx.x != 0) return;
    // Lane-0 per row: experts (<= 256) x topK (<= 16) comparisons are tiny.
    const float *logit = a.logits + static_cast<std::size_t>(r) * a.experts;
    std::int32_t *ids = a.ids + static_cast<std::size_t>(r) * a.topK;
    float *w = a.weights + static_cast<std::size_t>(r) * a.topK;
    if (a.hashTable)
    {
        const int token = a.tokens[r];
        if (token < 0 || token >= a.vocab) invalidDeviceState();
        for (int i = 0; i < a.topK; ++i)
        {
            ids[i] = a.hashTable[static_cast<std::size_t>(token) * a.topK + i];
            if (ids[i] < 0 || ids[i] >= a.experts) invalidDeviceState();
        }
    }
    else
    {
        for (int i = 0; i < a.topK; ++i)
        {
            int best = -1;
            float bestScore = -FLT_MAX;
            for (int e = 0; e < a.experts; ++e)
            {
                bool taken = false;
                for (int j = 0; j < i; ++j) taken |= ids[j] == e;
                if (taken) continue;
                const float s = math::sqrtSoftplus(logit[e]) + a.bias[e];
                if (best < 0 || s > bestScore) { best = e; bestScore = s; }
            }
            ids[i] = best;
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < a.topK; ++i) { w[i] = math::sqrtSoftplus(logit[ids[i]]); sum += w[i]; }
    for (int i = 0; i < a.topK; ++i) w[i] = w[i] / sum * a.routeScale;
}

/** @brief Grid-stride zero fill of 32-bit words. */
__global__ __launch_bounds__(kThreads) void zeroWordsKernel(std::uint32_t *words, std::size_t count)
{
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * kThreads + threadIdx.x; i < count;
         i += static_cast<std::size_t>(gridDim.x) * kThreads)
        words[i] = 0u;
}


class DSV4_IMPLEMENTATION final : public IDeepSeekV4Kernels
{
public:
    void hcRead(const HCReadArgs &a, void *stream) const override
    {
        require(a.trunk && a.mixes && a.scale && a.base && a.output && a.hc > 0 && a.hc <= 4,
                "hcRead operands (GPU supports hc <= 4)");
        require(a.head || (a.post && a.comb), "hcRead block site requires post/comb");
        hcReadKernel<false><<<grid(a.extent.rows, 1), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("hcRead");
    }
    void hcWrite(const HCWriteArgs &a, void *stream) const override
    {
        require(a.block && a.post && a.comb && a.trunk && a.output && a.hc <= 4, "hcWrite operands (GPU supports hc <= 4)");
        hcWriteKernel<false><<<grid(static_cast<std::size_t>(a.extent.rows) * a.hidden), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("hcWrite");
    }
    void hcExpand(const HCExpandArgs &a, void *stream) const override
    {
        require(a.input && a.output && a.input != a.output && a.image.valid(), "hcExpand operands");
        const auto blocks = grid(static_cast<std::size_t>(a.extent.rows) * a.hidden);
        if (a.image.enabled())
            hcExpandKernel<false, true><<<blocks, kThreads, 0, explicitStream(stream)>>>(a);
        else
            hcExpandKernel<false, false><<<blocks, kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("hcExpand");
    }
    void headNormRope(const HeadNormRopeArgs &a, void *stream) const override
    {
        // Heads wider than the staging buffer are admitted only as a plain
        // RMS norm (no RoPE, no QAT), which the kernel applies in place.
        require(a.data && (a.positions || a.rope.ropeDim == 0) && a.headDim >= a.rope.ropeDim && a.headDim > 0 &&
                    (a.headDim <= kMaxHeadDim || (a.rope.ropeDim == 0 && a.quant == ActivationQuant::None)),
                "headNormRope operands");
        require(a.quant == ActivationQuant::None ||
                    (a.quant == ActivationQuant::FP8NopeBF16Rope ? PackedKVEntryFormat{a.headDim, a.rope.ropeDim}.valid()
                    : a.quant == ActivationQuant::HadamardE4M3 ? a.headDim == 128
                    : a.quant == ActivationQuant::HadamardFP4 && PackedIndexerKeyFormat{a.headDim}.valid()),
                "headNormRope QAT geometry is not representable");
        headNormRopeKernel<<<grid(static_cast<std::size_t>(a.extent.rows) * a.heads, 1), kThreads, 0,
                             explicitStream(stream)>>>(a);
        checkLaunch("headNormRope");
    }
    void compressorStore(const CompressorStoreArgs &a, void *stream) const override
    {
        require(a.positions && a.kv && a.score && a.ape && a.stateKV && a.stateScore, "compressorStore operands");
        compressorStoreKernel<<<grid(static_cast<std::size_t>(a.extent.rows) * a.geometry.projectionWidth()), kThreads, 0,
                                explicitStream(stream)>>>(a);
        checkLaunch("compressorStore");
    }
    void compressorPool(const CompressorPoolArgs &a, void *stream) const override
    {
        const auto &g = a.geometry;
        require(a.positions && a.kv && a.score && a.ape && a.stateKV && a.stateScore && a.gain && a.pool &&
                    g.headDim <= kMaxHeadDim,
                "compressorPool operands");
        require(g.stream == CompressedStream::Indexer ? PackedIndexerKeyFormat{g.headDim, g.indexerStorage}.valid()
                    : PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim,
                "compressorPool record geometry is not representable");
        compressorPoolKernel<<<grid(a.extent.rows, 1), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("compressorPool");
    }
#if defined(DSV4_CUDA)
    /** @copydoc IDeepSeekV4Kernels::compressorCommitSingleRow */
    void compressorCommitSingleRow(const CompressorPoolArgs &a, float *stateKV, float *stateScore,
        void *stream) const override
    {
        const auto &g = a.geometry;
        require(a.extent.rows == 1 && !a.extent.liveRows && a.positions && a.kv && a.score && a.ape && a.gain &&
                    a.pool && g.poolRows > 0 && stateKV && stateScore && stateKV == a.stateKV &&
                    stateScore == a.stateScore && stateKV != stateScore && g.headDim > 0 &&
                    g.headDim <= kMaxHeadDim && (g.ratio == 4 || g.ratio == 128),
                "single-row compressor commit requires the original FP32 carry aliases and position");
        require(g.stream == CompressedStream::Indexer ? g.ratio == 4 && PackedIndexerKeyFormat{g.headDim, g.indexerStorage}.valid()
                    : PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim,
                "single-row compressor commit geometry is not representable");
        compressorCommitSingleRowKernel<<<1u, kThreads, 0, explicitStream(stream)>>>(a, stateKV, stateScore);
        checkLaunch("compressorCommitSingleRow");
    }
#endif
    void rawStore(const RawStoreArgs &a, void *stream) const override
    {
        require(a.positions && a.kv && a.ring && a.window > 0 && a.format.valid() && a.format.headDim <= kMaxHeadDim,
                "rawStore operands");
        rawStoreKernel<<<grid(a.extent.rows, 1), kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("rawStore");
    }
    void indexerTopK(const IndexerTopKArgs &a, void *stream) const override
    {
        require(a.positions && a.query && a.weights && a.pool && a.selected && a.scores && a.topK > 0 &&
                    a.scoreRows > 0 && a.poolRows > 0 && a.format.valid() && !a.format.fp8(),
                "indexerTopK operands (GPU requires bounded score scratch)");
        // The int8 query, its bases and the static head-tile dots share the
        // default (non-opt-in) shared-memory budget.
        const std::size_t shared = indexerScoreSharedBytes(a.heads, a.format.headDim);
        require(shared + sizeof(float) * kIndexerHeadTile * kIndexerDotStride <= 48 * 1024,
                "indexer query exceeds the default shared-memory budget");
        const auto native = explicitStream(stream);
        // Fixed pass count from the admitted row bound: the scratch holds
        // scoreRows rows, reused in stream order by consecutive passes.
        for (int base = 0; base < a.extent.rows; base += a.scoreRows)
        {
            const int passRows = std::min(a.scoreRows, a.extent.rows - base);
            const dim3 scoreGrid(static_cast<unsigned>(deepSeekV4IndexerScoreGridX(a.poolRows)),
                                 static_cast<unsigned>(passRows));
            indexerScoreKernel<<<scoreGrid, kThreads, shared, native>>>(a, base);
            checkLaunch("indexerScore");
            indexerSelectKernel<<<grid(passRows, 1), kThreads, 0, native>>>(a, base);
            checkLaunch("indexerSelect");
        }
    }
    void sparseAttention(const SparseAttentionArgs &a, void *stream) const override
    {
        require(a.positions && a.query && a.chunkKV && a.rawRing && a.sinks && a.output && a.window > 0 &&
                    a.format.valid() && a.format.headDim <= kMaxHeadDim && a.format.ropeDim == a.rope.ropeDim,
                "sparseAttention operands");
        require(a.access == CompressedAccess::None || (a.pool && a.ratio > 0), "compressed access requires a pool");
        require(a.heads > 0 && a.format.headDim % 2 == 0, "sparseAttention head geometry");
        const std::size_t headGroups = static_cast<std::size_t>((a.heads + kAttentionHeadTile - 1) / kAttentionHeadTile);
        if (a.keyChunks > 1)
        {
            require(a.partial, "sparseAttention split decode requires the admitted partial buffer");
            SparseAttentionArgs args = a;
            args.keyChunks = kDeepSeekV4SparseAttentionChunks;
            sparseAttentionChunkedKernel<false><<<grid(a.extent.rows * headGroups * args.keyChunks, 1), kThreads, 0,
                                            explicitStream(stream)>>>(args);
            checkLaunch("sparseAttention");
            sparseAttentionCombineKernel<false><<<grid(a.extent.rows * headGroups, 1), kThreads, 0,
                                          explicitStream(stream)>>>(args);
            checkLaunch("sparseAttentionCombine");
            return;
        }
        sparseAttentionKernel<false><<<grid(static_cast<std::size_t>(a.extent.rows) * headGroups, 1), kThreads, 0,
                                explicitStream(stream)>>>(a);
        checkLaunch("sparseAttention");
    }
    void groupedProjection(const GroupedProjectionArgs &a, void *stream) const override
    {
        require(a.weight && a.input && a.output && (a.format != WeightFormat::Q8_0 || a.groupWidth % 32 == 0),
                "groupedProjection operands");
        require(a.groups > 0 && a.rank > 0 && a.groupWidth > 0 && a.extent.rows > 0, "groupedProjection geometry");
        // The tile shares each weight among 16 rows. Fewer rows or narrow mixers (rank <= 32, e.g. batched draft head)
        // would leave the whole mixer to a block or two in groupedProjectionKernel.
        if (a.groups == 1 && !a.extent.liveRows && (a.extent.rows <= kProjectionRowTile || a.rank <= 32))
        {
            mixerWarpKernel<<<mixerWarpBlocks(a, static_cast<unsigned>(a.extent.rows)), kThreads, 0, explicitStream(stream)>>>(a);
            checkLaunch("mixerProjection");
            return;
        }
        const dim3 tiles(grid(static_cast<std::size_t>(a.groups) *
                                  ((a.rank + kProjectionOutputsPerCTA - 1) / kProjectionOutputsPerCTA), 1),
                         grid(static_cast<std::size_t>(a.extent.rows), kProjectionRowTile));
        groupedProjectionKernel<<<tiles, kThreads, 0, explicitStream(stream)>>>(a);
        checkLaunch("groupedProjection");
    }
    void route(const SqrtSoftplusRouteArgs &a, void *stream) const override
    {
        require(a.logits && a.ids && a.weights && a.topK > 0 && a.topK <= a.experts, "route operands");
        require(a.hashTable ? (a.tokens != nullptr) : (a.bias != nullptr), "route policy operands");
        routeKernel<<<grid(a.extent.rows, 1), 32, 0, explicitStream(stream)>>>(a);
        checkLaunch("route");
    }
    void zeroBank(void *destination, std::size_t bytes, void *stream) const override
    {
        require(destination && bytes % 4 == 0, "zeroBank requires 4-byte aligned device storage");
        const std::size_t words = bytes / 4;
        zeroWordsKernel<<<std::min<unsigned>(grid(words), 4096u), kThreads, 0, explicitStream(stream)>>>(
            static_cast<std::uint32_t *>(destination), words);
        checkLaunch("zeroBank");
    }
};
} // namespace DSV4_BACKEND_NAMESPACE

std::unique_ptr<IDeepSeekV4Kernels> DSV4_FACTORY()
{
    return std::make_unique<DSV4_BACKEND_NAMESPACE::DSV4_IMPLEMENTATION>();
}
#if defined(DSV4_CUDA)
void runCUDADeepSeekV4DSparkBlockAttention(const DSparkBlockAttentionArgs &a, void *stream)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto native = explicitStream(stream);
    require(a.positions && a.query && a.blockKV && a.ring && a.sinks && a.output &&
            a.output != a.query && a.output != a.blockKV && std::isfinite(a.scale) && a.scale > 0.0f &&
            a.format.valid() && a.format.headDim <= kMaxHeadDim && a.format.headDim % 2 == 0 &&
            a.format.ropeDim == a.rope.ropeDim && a.blockRows > 0 && a.heads > 0 && a.window > 0 &&
            a.requests > 0 && (a.requests == 1 || a.seat != nullptr) &&
            a.heads <= INT_MAX - (kAttentionHeadTile - 1) &&
            a.window <= INT_MAX - (kAttentionKeyTile - 1) - a.blockRows, "DSpark block attention operands or geometry");
    const std::size_t totalRows = static_cast<std::size_t>(a.blockRows) * static_cast<std::size_t>(a.requests);
    const std::size_t groups = (static_cast<std::size_t>(a.heads) + kAttentionHeadTile - 1) / kAttentionHeadTile;
    require(groups <= static_cast<std::size_t>(INT_MAX) / totalRows, "DSpark block attention grid exceeds device indexing");
    sparseAttentionKernel<false, DSparkBlockAttentionArgs>
        <<<grid(groups * totalRows, 1), kThreads, 0, native>>>(a);
    checkLaunch("DSparkBlockAttention");
}
#endif
} // namespace llaminar2::deepseek4

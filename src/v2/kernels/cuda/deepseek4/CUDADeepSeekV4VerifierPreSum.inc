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

    /** @brief Shared memory of one block. A phase reuses it only after the block's last reader has passed a barrier. */
    union VerifierPreSumScratch
    {
        PrefillIngressScratch ingress;
        cuda_detail::CompressorIntervalScratch interval;
        cuda_detail::IndexerShortlistScratch shortlist;
        struct Attention
        {
            cuda_detail::SparsePartitionScratch partition;
            std::uint32_t tail[cuda_detail::kSparseStagedWords];
        } attention;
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
            if (phase == 0) hc_warp::publishRows(a.read, rows, scratch.ingress.hcWarp);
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
}

struct VerifierPreSumProgram::Impl
{
    PrefillIngressArgs ingress;
    VerifierPreSumArguments banks;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
    bool rowTiles;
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
    return VerifierPreSumProgram(std::make_shared<const Impl>(Impl{a, v, native, blocks, rowTiles}));
}

void VerifierPreSumProgram::record(void *stream, std::uint64_t generation) const
{
    auto ingress = impl_->ingress;
    auto banks = impl_->banks;
    void *arguments[]{&ingress, &banks};
    Native::launch(impl_->native, arguments, impl_->blocks, stream, generation);
}

unsigned VerifierPreSumProgram::blocks() const noexcept { return impl_->blocks; }

bool VerifierPreSumProgram::usesRowTiles() const noexcept { return impl_->rowTiles; }
} // namespace llaminar2::deepseek4::cuda

/**
 * @file CUDADeepSeekV4NativeAttention.inc
 * @brief Device-issued shortlist, sparse attention and surviving raw-window writes.
 *
 * The driver counts every work definition in this ordered child. Only their
 * selector is shared. No work node executes for an empty row prefix, and
 * compact CTA coordinates neither allocate nor traverse padded score tiles.
 */
#include "CUDADeepSeekV4NativeAttention.h"
#include "CUDADeepSeekV4CountedPreAttention.h"
#include "CUDADeepSeekV4FusedWo.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "CUDADeepSeekV4CountedIndexer.cuh"
#include "CUDADeepSeekV4FixedDecodeGrid.h"
#include "CUDADeepSeekV4SpreadGeometry.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/CountedIndexerPass.h"
#include "kernels/deepseek4/DeepSeekV4ShortlistStripe.cuh"
#include "kernels/common/CountedIndexerOwnership.h"
#include "kernels/common/NativeCooperativeKernel.cuh"

#include <cooperative_groups.h>
#include <array>
#include <limits>

namespace llaminar2::deepseek4::cuda
{
#ifdef LLAMINAR_CUDA_DSV4_HOPPER_SPLIT
namespace indexer_fp8 {
const void *shortlistEntry(IndexQueryImage);
unsigned shortlistSharedBytes() noexcept;
}
#endif
namespace
{
    namespace backend = cuda_detail;
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;

    /** @brief Exact original positive-count domain; positions are a chunk-owned contiguous publication. */
    struct AttentionRows
    {
        DeviceRowRange rows;
        const std::int32_t *positions;
        unsigned groups, window;
        unsigned decodedRatio = 0, decodedResident = 0;
        unsigned windowResident = 0;
    };
    static_assert(offsetof(AttentionRows,windowResident)==sizeof(DeviceRowRange)+sizeof(void*)+4u*sizeof(unsigned));
    static_assert(sizeof(AttentionRows)==sizeof(DeviceRowRange)+sizeof(void*)+6u*sizeof(unsigned));

    /** @brief A bounded score window, including rows that need a shortlist but not scores. */
    struct CompetitiveShortlist
    {
        IndexerTopKArgs indexer;
        OrderedVisibleTileWork work; ///< Fixed-row decode keeps its original score tile domain.
        unsigned firstCompetitivePosition;
        counted_indexer::TileLayout tile; ///< Only for counted prefill's adjacent row groups.
        IndexerArithmetic arithmetic = IndexerArithmetic::Exact;
    };

    /** @brief Reject foreign original position/count pairs before any unsigned prefix arithmetic. */
    __device__ __forceinline__ unsigned checkedStart(const std::int32_t *positions, unsigned rows)
    {
        const int start = positions[0];
        if (start < 0 || static_cast<unsigned>(start) > static_cast<unsigned>(INT_MAX) - rows)
            backend::invalidDeviceState();
        return static_cast<unsigned>(start);
    }

    /** @brief Derive the same compact slab view in the launch selector and resident body. */
    __device__ __forceinline__ CountedIndexerPass countedScorePass(const CompetitiveShortlist &s,
        unsigned start, unsigned rows)
    {
        return CountedIndexerPass::forChunk(start, rows, s.work.interval, s.indexer.topK,
            s.indexer.poolRows, s.indexer.scoreRows);
    }

    __device__ __forceinline__ CountedIndexerKeyRanges countedScoreRanges(const CompetitiveShortlist &s,
        OrderedVisibleTileSpan span)
    {
        return {span.first, span.rows, s.tile.rows, s.work.interval, s.tile.keys(),
            static_cast<unsigned>(s.indexer.poolRows)};
    }

    /** @brief Peak live work occurs in the deepest full pass or the ragged tail. */
    __device__ __forceinline__ unsigned countedScoreBlocks(const CompetitiveShortlist &s, unsigned start,
        unsigned rows, CountedIndexerPass pass, unsigned resident)
    {
        if (s.arithmetic != IndexerArithmetic::Exact)
            return min(resident, min(rows, pass.rows)); // One radix owner per live pass row.
        if (!rows || !pass.pitch || pass.rows >= resident) return pass.blocks(resident);
        const auto bound = [&](unsigned base, unsigned count) {
            const auto span = OrderedVisibleTileSpan::atOrAfter(start + base, count, s.firstCompetitivePosition);
            return CountedIndexerOwnership{countedScoreRanges(s, span), resident}.scoreBlocks();
        };
        const unsigned full = rows / pass.rows, tail = rows % pass.rows;
        const auto fullWork = bound((full - 1u) * pass.rows, pass.rows);
        const auto tailWork = tail ? bound(full * pass.rows, tail) : 0u;
        const auto scorePeak = fullWork > tailWork ? fullWork : tailWork;
        const auto peak = scorePeak > pass.rows ? scorePeak : pass.rows;
        return peak < resident ? static_cast<unsigned>(peak) : resident;
    }

    /** @brief Resident row-group × key-range scoring and original ordered radix selection.
     * A joined projection can have more work than a score pass. Its caller
     * owns both grid sizing and the final barrier before sparse consumption. */
    template<bool Joined>
    __device__ __forceinline__ void publishCompetitiveShortlist(const CompetitiveShortlist &s, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(backend::liveRows(s.indexer.extent));
        if (!rows) backend::invalidDeviceState();
        const auto start = checkedStart(s.indexer.positions, rows);
        const auto pass = countedScorePass(s, start, rows);
        if (blockDim.x != s.tile.threads() || (!Joined && gridDim.x != countedScoreBlocks(s, start, rows, pass, resident)))
            backend::invalidDeviceState();
        const auto grid = cooperative_groups::this_grid();
        extern __shared__ __align__(16) std::uint8_t scoreShared[];
        for (unsigned base = 0u; base < rows;)
        {
            const auto count = min(pass.rows, rows - base);
            const auto span = OrderedVisibleTileSpan::atOrAfter(start + base, count, s.firstCompetitivePosition);
            const CountedIndexerOwnership work{countedScoreRanges(s, span), gridDim.x};
            auto owner = work.begin(blockIdx.x);
            while (owner.more())
            {
                const auto range = work.take(owner);
                const auto row = range.group * s.tile.rows;
                const auto owners = counted_indexer::scoreRowsForGroup(base, span.skipped + row,
                    min(s.tile.rows, span.rows - row));
                if constexpr (Joined)
                    counted_indexer::scoreRowsGeneral(s.indexer, s.tile, start, owners, pass.pitch,
                        range.firstTile, range.pastTile, scoreShared);
                else
                    counted_indexer::scoreRows(s.indexer, s.tile, start, owners, pass.pitch,
                        range.firstTile, range.pastTile, scoreShared);
            }
            // No score has a reader before the whole pass is complete. An
            // all-fit pass needs neither score writes nor this dependency.
            if (span.rows) grid.sync();
            auto &radix = counted_indexer::radixBank(scoreShared);
            // scoreShared is this launch's dynamic base: keys that fit after the bank are staged once.
            const auto stageWords = counted_indexer::radixStageWords();
            const auto select = [&]<unsigned FixedWidth>() {
                for (auto k = blockIdx.x; k < count; k += gridDim.x)
                {
                    const auto address = counted_indexer::scoreRowsForGroup(base, k, 1u).at(0u);
                    const auto visible = min((start + address.query + 1u) / s.work.interval,
                        static_cast<unsigned>(s.indexer.poolRows));
                    counted_indexer::publishShortlistRow<FixedWidth>(s.indexer, static_cast<int>(address.query),
                        static_cast<int>(address.score), static_cast<int>(visible), true, pass.pitch, radix, stageWords);
                    __syncthreads();
                }
            };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            if (!Joined && counted_indexer::usesFixedScoreLayout(s.indexer, s.tile))
                select.template operator()<counted_indexer::kMaxThreads>();
            else
#endif
                select.template operator()<0>();
            base += count;
            if (base < rows && span.rows) grid.sync(); // Last readers release reusable score storage.
        }
    }

    /** @brief Independent counted scorer for a standalone attention program. */
    __global__ __launch_bounds__(counted_indexer::kCompileThreads, 1) void competitiveShortlistKernel(
        const __grid_constant__ CompetitiveShortlist s, unsigned resident)
    {
        publishCompetitiveShortlist<false>(s, resident);
    }

    /** @brief Pack just the suffix that survives in the original raw window, after all readers. */
    __global__ __launch_bounds__(backend::kThreads) void prefillSurvivingRawRowsKernel(const __grid_constant__ RawStoreArgs a)
    {
        const auto rows = static_cast<unsigned>(backend::liveRows(a.extent));
        const auto keep = min(rows, static_cast<unsigned>(a.window));
        if (!rows || gridDim.x != keep) backend::invalidDeviceState();
        const auto r = rows - keep + blockIdx.x;
        backend::packRawRingRow(a, static_cast<int>(r), static_cast<int>(checkedStart(a.positions, rows) + r));
    }

    /** @brief All ordinary M1 sparse roles share one CTA scratch bank and the original partial arena. */
    struct ResidentSparseDecode
    {
        SparseAttentionArgs attention;
        RawStoreArgs raw;
        CompetitiveShortlist shortlist;
        unsigned groups;
        int admittedContext;
        GridVisit visit{};
    };

    /** @return Resident work is sized to the widest *live* score or split wave, never its capacity. */
    template<bool Selected>
    __device__ unsigned residentSparseDecodeBlocks(const ResidentSparseDecode &a, unsigned start, unsigned resident)
    {
        const auto chunks = backend::sparseDecodeSplitWork(a.attention).activeChunks(start, backend::kAttentionKeyTile);
        const auto sparseBlocks = a.groups * chunks;
        if constexpr (Selected)
            return fixedSelectedDecodeBlocks(a.shortlist.work, start, a.shortlist.firstCompetitivePosition,
                sparseBlocks, resident);
        return min(sparseBlocks, resident);
    }

    /** @brief Shared CSA shortlist, live split partials and ordered sparse combine.
     * The caller owns launch sizing and joins the combine before raw retirement. */
    template<bool Selected, bool Spread, backend::SparseSlotExchange Exchange = backend::SparseSlotExchange::Warp>
    __device__ __forceinline__ void executeResidentSparseDecode(const ResidentSparseDecode &a,
        unsigned start, std::uint8_t *scratch, bool hopperKeys)
    {
        const auto grid = cooperative_groups::this_grid();
        if constexpr (Selected)
        {
            const auto &s = a.shortlist;
            const auto &i = s.indexer;
            const auto span = OrderedVisibleTileSpan::atOrAfter(start, 1, s.firstCompetitivePosition);
            const auto tiles = s.work.count(span);
            const auto visible = min((start + 1u) / s.work.interval, static_cast<unsigned>(i.poolRows));
            // Exactly one row: each eligible compact task is its original
            // key tile. The score routine keeps each tile's original stride.
            const auto stride = deepSeekV4IndexerScoreGridX(static_cast<int>(visible)) * backend::kThreads;
            auto &dots = *reinterpret_cast<backend::IndexerDotScratch *>(scratch);
            for (std::uint64_t task = blockIdx.x; task < tiles; task += gridDim.x)
            {
                const int first = static_cast<int>(task * backend::kThreads);
                // Integer and E4M3 use different original post-Hadamard images.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
                if (hopperKeys)
                    backend::scoreVisibleIndexerTile<true>(i, 0, 0, static_cast<int>(visible), first,
                        static_cast<int>(stride), scratch + sizeof(dots), dots);
                else
#endif
                    backend::scoreVisibleIndexerTile<false>(i, 0, 0, static_cast<int>(visible), first,
                        static_cast<int>(stride), scratch + sizeof(dots), dots);
                __syncthreads();
            }
            if (tiles) grid.sync();
            if (!blockIdx.x)
                backend::publishIndexerShortlistRow<IndexerTopKArgs, false, true>(i, 0, 0, static_cast<int>(visible), true,
                    *reinterpret_cast<backend::IndexerShortlistScratch *>(scratch));
            grid.sync();
        }
        const auto chunks = backend::sparseDecodeSplitWork(a.attention).activeChunks(start, backend::kAttentionKeyTile);
        std::uint32_t *staged = nullptr;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        constexpr bool useSpread = Spread;
        if constexpr (useSpread)
        {
            static_assert(Selected);
            const auto &i = a.shortlist.indexer;
            const auto &att = a.attention;
            const int pos = static_cast<int>(start);
            const int rawFirst = max(0, pos - (att.window - 1));
            const int rawCount = pos - rawFirst + 1;
            const int liveKeys = rawCount + min(att.topK, (pos + 1) / att.ratio);
            const SparseSpreadGeometry geometry{a.admittedContext, att.window, att.ratio,
                att.topK, att.format.headDim, i.scoreRows, i.poolRows};
            if (pos >= a.admittedContext || !geometry.fits())
                backend::invalidDeviceState();
            staged = reinterpret_cast<std::uint32_t *>(i.scores + i.poolRows);
            backend::stageSpreadPackedKeys(att, pos, rawFirst, rawCount, liveKeys, staged);
            grid.sync(); // Every staged word precedes its original partition consumer.
        }
#else
        constexpr bool useSpread = false;
#endif
        // Admission sealed one row and a non-null split bank. The partition
        // and merge share this checked position and identical live prefix,
        // rather than repeating generic row selection inside the MMA body.
        const backend::ResidentSparseDecodeRow row{static_cast<int>(start), static_cast<int>(chunks)};
        for (auto task = blockIdx.x; task < a.groups * chunks; task += gridDim.x)
        {
            backend::publishSparseAttentionPartition<true, Selected, useSpread, Exchange>(a.attention, row, static_cast<int>(task % a.groups),
                static_cast<int>(task / a.groups), *reinterpret_cast<backend::SparsePartitionScratch *>(scratch), nullptr, staged);
            __syncthreads();
        }
        grid.sync(); // The ordered combine reads only this position's issued partitions.
        for (auto group = blockIdx.x; group < a.groups; group += gridDim.x)
            backend::combineSparseAttentionGroup<true>(a.attention, row, static_cast<int>(group));
    }

    /** @brief Original attention-only region, with no projection work to size its grid. */
    template<bool Selected, bool PublishesRaw, bool Spread = false, bool HopperKeys = false>
    __global__ __launch_bounds__(backend::kThreads) void residentSparseDecodeKernel(
        const __grid_constant__ ResidentSparseDecode a, unsigned resident)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 900
        if constexpr (HopperKeys) { backend::invalidDeviceState(); return; }
#endif
        const auto start = checkedStart(a.attention.positions, 1u);
        if (gridDim.x != residentSparseDecodeBlocks<Selected>(a, start, resident)) backend::invalidDeviceState();
        extern __shared__ __align__(16) std::uint8_t scratch[];
        executeResidentSparseDecode<Selected, Spread>(a, start, scratch, HopperKeys);
        if constexpr (PublishesRaw)
        {
            cooperative_groups::this_grid().sync();
            if (!blockIdx.x)
                backend::packRawRingRow(a.raw, 0, static_cast<int>(start),
                    *reinterpret_cast<backend::RawRingPackScratch *>(scratch));
        }
    }

#if CUDART_VERSION >= 13000
    /** @brief Zero native geometry means disable, never submit a sentinel CTA. */
    __device__ __forceinline__ void setAttentionWork(cudaGraphDeviceNode_t handle, unsigned blocks)
    {
        if (blocks && cudaGraphKernelNodeSetGridDim(handle, dim3(blocks)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, blocks != 0u) != cudaSuccess) __trap();
    }

    /** @brief Selector and resident body use the same live-work equation. */
    __device__ __forceinline__ unsigned sparsePrefillBlocks(const AttentionRows &a, unsigned first, unsigned rows)
    {
        if (a.windowResident) return min(a.windowResident, rows * a.groups);
        return a.decodedResident ? prefillDecodedKVGrid(prefillDecodedKVWork(first, rows, a.decodedRatio, a.window),
            a.groups, backend::kWarps, a.decodedResident) : rows * a.groups;
    }

    /** @brief W/HCA use the exact same row publication for attention and surviving raw writes. */
    __global__ void selectPrefillWindowGrids(cudaGraphDeviceNode_t attention, cudaGraphDeviceNode_t raw, AttentionRows a)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (rows) (void)checkedStart(a.positions, rows);
        setAttentionWork(attention, rows * a.groups);
        setAttentionWork(raw, min(rows, a.window));
    }

    /** @brief The same controller also binds the independent CSA shortlist work definition. */
    __global__ void selectPrefillCSAGrids(cudaGraphDeviceNode_t shortlist, cudaGraphDeviceNode_t attention,
        cudaGraphDeviceNode_t raw, AttentionRows a, CompetitiveShortlist s, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        const auto first = rows ? checkedStart(a.positions, rows) : 0u;
        const auto pass = countedScorePass(s, first, rows);
        setAttentionWork(shortlist, countedScoreBlocks(s, first, rows, pass, resident));
        setAttentionWork(attention, rows * a.groups);
        setAttentionWork(raw, min(rows, a.window));
    }
    /** @brief Size only the original attention leaves when an ordered projection owns raw publication. */
    __global__ void selectPrefillProjectionOwnedRawGrids(cudaGraphDeviceNode_t attention, AttentionRows a)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        const auto first = rows ? checkedStart(a.positions, rows) : 0u;
        setAttentionWork(attention, sparsePrefillBlocks(a, first, rows));
    }

    __global__ void selectPrefillCSAProjectionOwnedRawGrids(cudaGraphDeviceNode_t shortlist,
        cudaGraphDeviceNode_t attention, AttentionRows a, CompetitiveShortlist s, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        const auto first = rows ? checkedStart(a.positions, rows) : 0u;
        const auto pass = countedScorePass(s, first, rows);
        setAttentionWork(shortlist, countedScoreBlocks(s, first, rows, pass, resident));
        setAttentionWork(attention, sparsePrefillBlocks(a, first, rows));
    }

    /** @brief The original positive one-row position sizes all resident attention work together. */
    template<bool Selected>
    __global__ void selectResidentSparseDecodeGrid(cudaGraphDeviceNode_t body,
        const __grid_constant__ ResidentSparseDecode a, unsigned resident)
    {
        const auto blocks = residentSparseDecodeBlocks<Selected>(a, checkedStart(a.attention.positions, 1u), resident);
        if (!blocks || cudaGraphKernelNodeSetGridDim(body, dim3(blocks)) != cudaSuccess) __trap();
    }
#endif
}

} // namespace llaminar2::deepseek4::cuda
#include "CUDADeepSeekV4DecodePreSum.inc"
#include "CUDADeepSeekV4PreAttentionFlow.inc"
#include "CUDADeepSeekV4GeneralPreSum.inc"
#include "CUDADeepSeekV4PortablePreSum.inc"
namespace llaminar2::deepseek4::cuda {
struct NativeAttentionProgram::PreSumCut {
    const DecodeIngressBinding &ingress;
    const AttentionOutputPartialBinding &projection;
    DecodeAttentionLayout layout;
};

/** @brief Cold-bound original operand image, including a real CSA function admission when present. */
struct NativeAttentionProgram::Impl
{
    AttentionRows rows;
    SparseAttentionArgs attention;
    RawStoreArgs raw;
    std::optional<CompetitiveShortlist> indexed;
    std::optional<NativeCooperativeKernelAdmission> cooperative;
    std::optional<NativeCooperativeKernelAdmission> countedSparse;
    std::optional<NativeCooperativeKernelAdmission> decode;
    std::variant<std::monostate, PreSumArguments, GeneralPreSumArguments> preSum;
    std::optional<backend::CountedPredecodedSparseArgs> predecoded;
    struct FusedWo
    {
        split_output::FusedWoArguments arguments;
        split_output::Descriptors maps;
    };
    std::optional<FusedWo> fusedWo;
    std::optional<post_attention::PrefillProjectionTiles> originalWo;
    post_attention::tiles::BorrowedResidentBK64IQ woIQ{}; ///< Device-link-local view of the prepared Wo-B codebook.
    std::uint64_t generation;
    NativeAttentionPhase phase;
    IndexQueryImage queryImage = IndexQueryImage::FloatHeads;
    SparseQueryImage sparseImage = SparseQueryImage::FloatHeads;
    NativeAttentionDecodeMode decodeMode = NativeAttentionDecodeMode::NotDecode;
    GridVisit visit{};
    int admittedContext = 0;
    unsigned liveOutputBlocks = 0;
    decode_flow::PreAttentionBank *flow = nullptr; ///< Bound for the dataflow only.
    decode_flow::PreAttentionWeights exact{};
    std::optional<pre_attention::Ingress> joined; ///< Residual and sum contract, sealed before capture.
    std::optional<PeerPushPrefixBinding> exchange; ///< Original participant-local endpoint, never a new communicator.
};

NativeAttentionDecodeMode nativeAttentionDecodeMode(DeviceId device, NativeAttentionPhase phase,
    const SparseSpreadGeometry &geometry)
{
    if (phase != NativeAttentionPhase::FixedDecodePosition && phase != NativeAttentionPhase::FixedDecodeProjectionOwnsRaw)
        return NativeAttentionDecodeMode::NotDecode;
    if (device.is_cuda() && geometry.fits())
    {
        const auto &h = cudaHardwareMetadata().at(device.ordinal);
        if (h.sm_major == 9 && h.sm_minor == 0) return NativeAttentionDecodeMode::Spread;
    }
    return NativeAttentionDecodeMode::Direct;
}

NativeAttentionDecodeMode NativeAttentionProgram::decodeMode() const noexcept
{
    return impl_->decodeMode;
}

bool prefillDecodedKVCompiled() noexcept
{
#if defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE)
    return true;
#else
    return false;
#endif
}

DecodedSparseQP prefillDecodedKVArithmetic() noexcept
{
    return backend::kCompiledDecodedSparseQP;
}

bool prefillDecodedKVSelected(DeviceId device, NativeAttentionPhase phase, int ratio, bool transposed)
{
    if (!prefillDecodedKVCompiled() || !device.is_cuda() || phase != NativeAttentionPhase::CountedTensorParallelPrefill ||
        (ratio != 4 && ratio != 128 && !(ratio == 0 && transposed))) return false;
    const auto &h = cudaHardwareMetadata().at(device.ordinal);
    return h.sm_major == 9 && h.sm_minor == 0;
}

NativeAttentionProgram NativeAttentionProgram::prepare(DeviceId device, const NativeAttentionBinding &b,
    std::uint64_t generation, NativeCoResidencyReservation reserve)
{
    return prepareRegion(device, b, generation, reserve, nullptr);
}

NativeAttentionProgram NativeAttentionProgram::preparePreSum(DeviceId device, const DecodeIngressBinding &ingress,
    const NativeAttentionBinding &b, const AttentionOutputPartialBinding &projection,
    std::uint64_t generation, NativeCoResidencyReservation reserve, DecodeAttentionLayout layout)
{
    if (b.phase != NativeAttentionPhase::FixedDecodeProjectionOwnsRaw)
        throw std::invalid_argument("DeepSeek-V4 pre-sum requires a fixed projection-owned raw edge");
    const PreSumCut cut{ingress, projection, layout};
    return prepareRegion(device, b, generation, reserve, &cut);
}

NativeAttentionProgram NativeAttentionProgram::prepareRegion(DeviceId device, const NativeAttentionBinding &b,
    std::uint64_t generation, NativeCoResidencyReservation reserve, const PreSumCut *cut)
{
    const auto identity = b.rows.captureIdentity();
    const int m = b.rows.physicalRows();
    const auto same = [&](RowExtent e) { return e.rows == m && e.liveRows == identity.count; };
    const auto &a = b.attention;
    const auto &raw = b.raw;
    const bool prefill = b.phase == NativeAttentionPhase::CountedPrefill ||
        b.phase == NativeAttentionPhase::CountedPrefillProjectionOwnsRaw ||
        b.phase == NativeAttentionPhase::CountedTensorParallelPrefill;
    if (!device.is_cuda() || !generation || identity.count_capacity != m ||
        (prefill ? !identity.count || a.keyChunks != 1 || a.partial :
            (b.phase != NativeAttentionPhase::FixedDecodePosition && b.phase != NativeAttentionPhase::FixedDecodeProjectionOwnsRaw) ||
            identity.count || m != 1 || a.keyChunks != kDeepSeekV4SparseAttentionChunks || !a.partial) ||
        identity.first_physical_row != 0 || identity.repeats_per_row != 1 || !same(a.extent) || !same(raw.extent) ||
        !a.positions || raw.positions != a.positions || !a.query || !a.chunkKV || raw.kv != a.chunkKV || !a.rawRing ||
        raw.ring != a.rawRing || raw.paged.seat != a.paged.seat || (a.paged.seat && (!prefill || (a.pool && !a.paged.entries.table))) ||
        (b.indexer && (b.indexer->paged.seat != a.paged.seat || (a.paged.seat && !b.indexer->paged.entries.table))) || !a.output || !a.sinks || !a.format.valid() || a.format.headDim > kMaxHeadDim ||
        a.format.ropeDim != a.rope.ropeDim || raw.format.headDim != a.format.headDim || raw.format.ropeDim != a.format.ropeDim ||
        a.window <= 0 || raw.window != a.window || a.heads <= 0 ||
        (a.access != CompressedAccess::None && (!a.pool || a.ratio <= 0)) ||
        (a.access == CompressedAccess::Selected) != b.indexer.has_value())
        throw std::invalid_argument("DeepSeek-V4 native attention requires the original row, window and compact-state roles");
    // Both sparse epilogues store channel pairs directly into the original
    // output view. The shape keeps every head stride aligned; the base
    // address must carry the same float2 alignment even for a tensor view.
    if (reinterpret_cast<std::uintptr_t>(a.output) % alignof(float2) != 0u)
        throw std::invalid_argument("DeepSeek-V4 native attention output requires an aligned FP32 channel pair");
    // Counted prefill loads packed FP8 pairs and BF16 rope words directly.
    // Its compact arena views have INT32 bases and eight-byte record strides;
    // reject a foreign byte view before recording either counted binding.
    const auto packedWordAligned = [](const std::uint8_t *base) {
        return reinterpret_cast<std::uintptr_t>(base) % alignof(std::uint32_t) == 0u;
    };
    if (prefill && (!packedWordAligned(a.rawRing) || (a.access != CompressedAccess::None && !packedWordAligned(a.pool))))
        throw std::invalid_argument("DeepSeek-V4 counted sparse attention requires word-aligned compact KV views");
    const auto groups = 1u + static_cast<unsigned>(a.heads - 1) / backend::kAttentionHeadTile;
    if (static_cast<std::uint64_t>(m) * groups > INT_MAX)
        throw std::invalid_argument("DeepSeek-V4 prefill attention exceeds native CTA extent");
    Impl p{.rows = {b.rows, a.positions, groups, static_cast<unsigned>(a.window)}, .attention = a,
        .raw = raw, .generation = generation, .phase = b.phase, .queryImage = b.queryImage, .sparseImage = b.sparseImage,
        .visit = b.visit};
    const bool transposed = b.sparseImage == SparseQueryImage::TransposedBF16;
    if (b.sparseImage != sparseQueryImage(transposed, b.fusedWo &&
            b.phase == NativeAttentionPhase::CountedTensorParallelPrefill, a.heads, a.format.headDim, a.rope.ropeDim) ||
        (!transposed && a.stripeDegree))
        throw std::invalid_argument("DeepSeek-V4 sparse operand, head geometry and stripe ownership disagree");
    validateIndexQueryImage(b.queryImage, b.indexer.has_value() &&
        b.phase == NativeAttentionPhase::CountedTensorParallelPrefill &&
        b.indexerArithmetic == IndexerArithmetic::HopperDirectQuery);
    const bool predecode = prefillDecodedKVSelected(device, b.phase, a.ratio, transposed);
    if (b.decoded.has_value() != predecode)
        throw std::invalid_argument("DeepSeek-V4 counted compressed TP sparse requires its original admitted decoded KV workspace");
    const bool fusedWindow = b.fusedWo && !predecode && a.ratio == 0 && a.access == CompressedAccess::None;
    p.joined = b.joinedIngress;
    const bool original = p.joined == pre_attention::Ingress::Original;
    const bool nativeWo = p.joined && pre_attention::hopperNativeWo(*p.joined);
    const bool groupedWo = p.joined == pre_attention::Ingress::HopperNativeGrouped;
    const bool directIndex = groupedWo && a.access == CompressedAccess::Selected;
    if ((original || nativeWo) != (b.originalWo != nullptr) || (b.originalWo && (b.fusedWo || transposed ||
        (original && predecode) || (nativeWo && ((a.ratio != 0) != predecode)) ||
        b.phase != NativeAttentionPhase::CountedTensorParallelPrefill ||
        b.indexerArithmetic != (directIndex ? IndexerArithmetic::HopperDirectQuery : IndexerArithmetic::Exact) ||
        b.queryImage != (directIndex ? IndexQueryImage::SwizzledE4M3 : IndexQueryImage::FloatHeads))))
        throw std::invalid_argument("DeepSeek-V4 original counted pre-sum requires a matching TP projection and key image");
    const void *nativeEntry = nullptr;
    if (b.originalWo)
    {
        const auto &output = *b.originalWo;
        if (!output.raw || !same(output.raw->extent) || output.raw->ring != raw.ring || output.raw->paged.seat != raw.paged.seat || output.raw->kv != raw.kv ||
            output.raw->window != raw.window || output.raw->positions != raw.positions ||
            output.raw->format.headDim != raw.format.headDim || output.raw->format.ropeDim != raw.format.ropeDim ||
            !output.splitPlanes.empty() || output.lowRank.input != a.output ||
            std::int64_t(output.lowRank.groups) * output.lowRank.groupWidth != std::int64_t(a.heads) * a.format.headDim)
            throw std::invalid_argument("DeepSeek-V4 pre-sum lost its raw or attention-to-Wo edge");
        auto &tiles = p.originalWo.emplace(post_attention::preparePrefillProjectionTiles(device, b.rows, output));
        if (nativeWo)
        {
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
            const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
            const auto &full = tiles.output.projections[0];
            if (hardware.sm_major != 9 || hardware.sm_minor != 0 || (output.lowRank.format == WeightFormat::BF16 &&
                full.kind == wave::ResidentProjectionEncoding::BF16))
                throw std::invalid_argument("DeepSeek-V4 native Hopper Wo cannot replace the split BF16 pair");
            if (tiles.output.packs && nativeCodebookUsesSourceIQGrids(full.packed.weights.codebook_id) &&
                !prepareNativeIQGridViewCUDA(device.ordinal, p.woIQ.view))
                throw std::invalid_argument("DeepSeek-V4 native Wo-B lost the owning device's prepared IQ grids");
            nativeEntry = pre_attention::prepareNativeWoJoined(a.access, *p.joined, tiles.stripeReader);
#else
            throw std::invalid_argument("DeepSeek-V4 native Hopper Wo grid is absent from the compiled member");
#endif
        }
    }
    const bool general = nativeWo || p.joined == pre_attention::Ingress::HopperGeneral ||
        p.joined == pre_attention::Ingress::HopperVariable;
    const bool variable = general && !groupedWo;
    const bool exact = (general && !groupedWo) || p.joined == pre_attention::Ingress::Exact;
    // The device-linked projection loop has a single resident CTA, as in
    // standalone general ingress. The hot BF16 images retain their two-CTA gate.
    const auto joinedBytes = general ? pre_attention::kGeneralDynamicBytes : pre_attention::kDynamicBytes;
    const auto minimumBlocks = general ? 1u : backend::kHopperCountedSparseMinBlocksPerSM;
    const bool packedSum = p.joined == pre_attention::Ingress::GroupedInterior;
    const auto family = exact ? CountedRoutedArithmetic::ExactQ8 : CountedRoutedArithmetic::GroupedBF16;
    const bool supportedHead = variable || (a.format.headDim == 512 && a.format.ropeDim == 64);
    const bool decoded = !transposed && (b.fusedWo || nativeWo) && predecode && supportedHead;
    const bool joinedHCA = a.access == CompressedAccess::All && a.ratio == 128 && (decoded || transposed);
    const bool joinedCSA = p.joined && a.access == CompressedAccess::Selected && a.ratio == 4 &&
        (exact ? decoded && b.queryImage == IndexQueryImage::FloatHeads && b.indexerArithmetic == IndexerArithmetic::Exact :
            (transposed || decoded) && b.queryImage == IndexQueryImage::SwizzledE4M3 &&
                b.indexerArithmetic == IndexerArithmetic::HopperDirectQuery);
    const bool nativeWindow = nativeWo && !a.ratio && a.access == CompressedAccess::None;
    const bool transposedWindow = p.joined && transposed && predecode && !a.ratio && a.access == CompressedAccess::None && !a.pool;
    if ((transposed && !packedSum) ||
        (p.joined && !original && !joinedHCA && !joinedCSA && !transposedWindow && (!(fusedWindow || nativeWindow) || a.pool || !supportedHead)))
        throw std::invalid_argument("DeepSeek-V4 joined ingress requires matching trunk, query and sparse reader roles");
    if (b.exchange.has_value() != (a.stripeDegree != 0) || b.exchange.has_value() != (a.rankMajor != nullptr) ||
        (b.exchange && !joinedCSA))
        throw std::invalid_argument("DeepSeek-V4 peer prefix requires an explicitly striped joined CSA reader");
    p.exchange = b.exchange;
    if (b.fusedWo && (!p.joined || b.phase != NativeAttentionPhase::CountedTensorParallelPrefill || (!predecode && !fusedWindow)))
        throw std::invalid_argument("DeepSeek-V4 fused Wo requires the joined counted TP window or decoded sparse owner");
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
    if (const auto &f = b.fusedWo)
    {
        const auto &out = f->projection;
        if (out.bf16Sum != packedSum ||
            out.rows.captureIdentity() != identity || out.raw.positions != raw.positions ||
            out.raw.ring != raw.ring || out.raw.paged.seat != raw.paged.seat || out.raw.kv != raw.kv || out.raw.window != raw.window ||
            out.stripe.input != a.output || f->stripeActivation != reinterpret_cast<std::uint16_t *>(a.output) ||
            reinterpret_cast<std::uintptr_t>(f->stripeActivation) % kSplitOutputAlignment ||
            !out.stripe.groups || std::uint64_t(out.stripe.groups)*out.stripe.reduction !=
                std::uint64_t(a.heads)*a.format.headDim || out.stripe.reduction % kSplitOutputReduction ||
            out.full.input != out.stripe.output || f->stripeLayout.rowsPerGroup() != static_cast<unsigned>(m))
            throw std::invalid_argument("DeepSeek-V4 fused Wo lost its original attention and output operands");
        f->stripeLayout.requireDisjoint(f->stripeActivation, out.planes,
            prefillOutputSplitBytes(m, out.stripe.groups, out.stripe.reduction, out.full.reduction));
        f->stripeLayout.requireDisjoint(f->stripeActivation, out.stripe.output,
            std::size_t(m) * out.stripe.groups * out.stripe.columns * sizeof(float));
        f->stripeLayout.requireDisjoint(f->stripeActivation, out.full.output,
            std::size_t(m) * out.full.columns * sizeof(float));
    }
#endif
    if (prefill && !original)
    {
#if defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE)
        if (predecode)
        {
            const auto &d = *b.decoded;
            const auto &layout = d.layout;
            if (!d.operandImage || reinterpret_cast<std::uintptr_t>(d.operandImage) % kDecodedKVAlignment != 0u ||
                layout.chunkCapacity() != static_cast<unsigned>(m) || layout.window() != static_cast<unsigned>(a.window) ||
                layout.rowWords() != ((static_cast<unsigned>(a.format.headDim) + 7u) & ~7u) ||
                (b.indexer && layout.poolRows() != static_cast<unsigned>(b.indexer->poolRows)) ||
                (a.ratio == 4 ? a.access != CompressedAccess::Selected :
                    a.access != (a.ratio ? CompressedAccess::All : CompressedAccess::None)))
                throw std::invalid_argument("DeepSeek-V4 decoded KV bank lost its compiled stride, pool, or capture capacity");
            const void *entry = reinterpret_cast<const void *>(backend::sparseAttentionKernel<true, backend::CountedPredecodedSparseArgs>);
            auto shared = backend::decodedSparseTilesSharedBytes(a.format.headDim);
            if (nativeWo)
            {
                entry = nativeEntry;
                shared = joinedBytes;
            }
            else if (const auto &f = b.fusedWo)
            {
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
                // Decoded KV and the split bank can share backing only across
                // sparse retirement; neither may overlap the live Wo-a stripe.
                f->stripeLayout.requireDisjoint(f->stripeActivation, d.operandImage, layout.bytes());
                if (transposed) p.rows.groups = 1u; // One CTA owns all heads of a live query.
                entry = general ? pre_attention::prepareGeneralJoined(a.access, *p.joined) :
                    pre_attention::prepareJoined(a.access, b.sparseImage, family);
                shared = joinedBytes;
#else
                throw std::invalid_argument("DeepSeek-V4 fused Wo kernel is absent from the compiled member");
#endif
            }
            p.countedSparse.emplace(Native::prepare(device, entry, backend::kThreads,
                shared, generation, NativeResidentLaunchPolicy::Cooperative, reserve));
            if (p.countedSparse->resources().blocks_per_processor < minimumBlocks)
                throw std::invalid_argument("DeepSeek-V4 decoded KV sparse kernel fell below its required loaded residency");
            p.rows.decodedRatio = static_cast<unsigned>(a.ratio);
            p.rows.decodedResident = p.countedSparse->maximumGrid();
            p.predecoded.emplace(backend::CountedPredecodedSparseArgs{a, d.operandImage, layout, p.rows.decodedResident});
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
            if (const auto &f = b.fusedWo)
                p.fusedWo.emplace(Impl::FusedWo{
                    {a,{.decoded=d},f->projection,f->stripeLayout,f->stripeActivation,p.rows.decodedResident},
                    split_output::bindFusedDescriptors(f->projection,f->stripeActivation,
                        transposed ? d.operandImage : nullptr,layout.totalRows())});
#endif
        }
        else
#endif
        if (nativeWindow)
        {
            p.countedSparse.emplace(Native::prepare(device, nativeEntry, backend::kThreads, joinedBytes,
                generation, NativeResidentLaunchPolicy::Cooperative, reserve));
            p.rows.windowResident = p.countedSparse->maximumGrid();
        }
        else if (fusedWindow)
        {
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
            const auto &f = *b.fusedWo;
            const auto &out = f.projection;
            const auto *entry = general ? pre_attention::prepareGeneralJoined(a.access, *p.joined) :
                pre_attention::prepareJoined(a.access, b.sparseImage, family);
            p.countedSparse.emplace(Native::prepare(device, entry, backend::kThreads, joinedBytes,
                generation, NativeResidentLaunchPolicy::Cooperative, reserve));
            if (p.countedSparse->resources().blocks_per_processor < minimumBlocks)
                throw std::invalid_argument("DeepSeek-V4 joined window fell below its required loaded residency");
            p.rows.windowResident = p.countedSparse->maximumGrid();
            p.fusedWo.emplace(Impl::FusedWo{{a,{.window={}},out,f.stripeLayout,f.stripeActivation,p.rows.windowResident},
                split_output::bindFusedDescriptors(out,f.stripeActivation,nullptr,0u)});
#else
            throw std::invalid_argument("DeepSeek-V4 fused window Wo is absent from the compiled member");
#endif
        }
        else p.countedSparse.emplace(Native::prepare(device, reinterpret_cast<const void *>(backend::sparseAttentionKernel<true>),
            backend::kThreads, backend::countedSparsePackedBytes(a.format), generation, NativeResidentLaunchPolicy::Ordinary));
    }
    if (b.indexer)
    {
        const auto &i = *b.indexer;
        if (!same(i.extent) || i.positions != a.positions || !i.query || !i.weights || !i.pool || !i.scores ||
            i.stripeDegree != a.stripeDegree || (!p.exchange && i.stripeRank) ||
            !i.selected || i.selected != a.selected || i.topK <= 0 || i.topK != a.topK || i.ratio != 4 || i.ratio != a.ratio ||
            i.poolRows <= 0 || i.scoreRows <= 0 || !i.format.valid() || i.heads <= 0)
            throw std::invalid_argument("DeepSeek-V4 native CSA requires the original bounded score window and shortlist view");
        if (prefill && i.format.fp8() != (b.indexerArithmetic == IndexerArithmetic::HopperDirectQuery))
            throw std::invalid_argument("DeepSeek-V4 CSA query and persistent key formats disagree");
        if (i.format.fp8())
        {
            const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
            if (hardware.sm_major != 9 || hardware.sm_minor != 0 || i.heads != 64 || i.topK != 512)
                throw std::invalid_argument("DeepSeek-V4 E4M3 keys require a Hopper 64x128 top-512 owner");
        }
        const auto scratch = backend::indexerScoreSharedBytes(i.heads, i.format.headDim);
        if (scratch + sizeof(float) * backend::kIndexerHeadTile * backend::kIndexerDotStride > 48u * 1024u)
            throw std::invalid_argument("DeepSeek-V4 native CSA score scratch exceeds the admitted CTA layout");
        const auto first = (static_cast<std::uint64_t>(i.topK) + 1u) * i.ratio - 1u;
        const auto threshold = i.poolRows <= i.topK || first >= INT_MAX ? INT_MAX : static_cast<unsigned>(first);
        p.indexed = CompetitiveShortlist{i, {static_cast<unsigned>(i.ratio), backend::kThreads,
            static_cast<unsigned>(deepSeekV4IndexerScoreGridX(i.poolRows))}, threshold};
        if (joinedCSA)
        {
            // No second admission or launch for the shortlist. The score and radix
            // phases borrow the already admitted joined window of dynamic storage.
            if (i.format.fp8() == exact || (!variable && (i.format.headDim != 128 || i.heads != 64 || i.topK != 512)))
                throw std::invalid_argument("DeepSeek-V4 joined indexer has inconsistent score or transport operands");
            if (variable)
                p.indexed->tile = counted_indexer::quoteJoined(i, joinedBytes);
            p.indexed->arithmetic = b.indexerArithmetic;
            if (const auto &exchange = p.exchange)
            {
                const auto &peer = exchange->binding;
                const auto &layout = peer.layout;
                const auto src = reinterpret_cast<std::uintptr_t>(i.selected);
                const auto dst = reinterpret_cast<std::uintptr_t>(i.query);
                const auto bytes = std::size_t(m) * PeerPushPrefix::columns * sizeof(std::int32_t);
                if (!peer.endpoints || !peer.abort || !layout.blocks || layout.blocks > INT_MAX ||
                    layout.bank_elements != layout.blocks * PeerPushLayout::elements_per_block ||
                    layout.participants < 2 || static_cast<unsigned>(layout.participants) != i.stripeDegree ||
                    peer.rank < 0 || peer.rank >= layout.participants || static_cast<unsigned>(peer.rank) != i.stripeRank ||
                    i.stripeDegree > static_cast<unsigned>(m) / ShortlistStripe::group || i.scoreRows < 8 || i.poolRows <= i.topK ||
                    exchange->rankMajor != a.rankMajor || reinterpret_cast<std::uintptr_t>(a.rankMajor) != dst ||
                    src % alignof(uint4) || dst % alignof(uint4) || (src > dst ? src - dst : dst - src) < bytes)
                    throw std::invalid_argument("DeepSeek-V4 peer prefix lost its communicator or exact rank-major banks");
            }
        }
        else if (prefill && !original)
        {
            if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 counted indexer requires cold shared-memory admission");
            const auto check = [](cudaError_t status, const char *operation) {
                if (status != cudaSuccess)
                    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
            };
            int current = -1;
            check(cudaGetDevice(&current), "DeepSeek-V4 counted indexer current device");
            if (current != device.ordinal) throw std::logic_error("DeepSeek-V4 counted indexer has a foreign device worker");
            const auto *entry = reinterpret_cast<const void *>(competitiveShortlistKernel);
            const auto &hardware = cudaHardwareMetadata().at(current);
            p.indexed->arithmetic = resolveCountedIndexerArithmetic(b.indexerArithmetic,
                b.phase == NativeAttentionPhase::CountedTensorParallelPrefill,
#ifdef LLAMINAR_CUDA_DSV4_HOPPER_SPLIT
                true,
#else
                false,
#endif
                true, hardware.sm_major, hardware.sm_minor);
#ifdef LLAMINAR_CUDA_DSV4_HOPPER_SPLIT
            if (p.indexed->arithmetic != IndexerArithmetic::Exact) {
                if (i.heads != 64 || i.format.headDim != 128 || i.topK != 512)
                    throw std::invalid_argument("FP8 indexer measurement requires SM90 and 64x128 heads with top-512");
                entry = indexer_fp8::shortlistEntry(b.queryImage);
            }
#endif
            cudaFuncAttributes attr{};
            check(cudaFuncGetAttributes(&attr, entry), "DeepSeek-V4 counted indexer resources");
            const auto limit = cudaHardwareMetadata().at(current).shared_memory_optin_per_block;
            if (limit <= attr.sharedSizeBytes) throw std::invalid_argument("DeepSeek-V4 counted indexer has no dynamic shared budget");
            const auto admittedThreads = static_cast<unsigned>(attr.maxThreadsPerBlock);
            if (admittedThreads != 256u && admittedThreads != counted_indexer::kMaxThreads)
                throw std::invalid_argument("DeepSeek-V4 counted indexer has an unexpected loaded CTA bound");
            p.indexed->tile = counted_indexer::quote(i, limit - attr.sharedSizeBytes, admittedThreads);
            auto bytes = p.indexed->tile.sharedBytes(static_cast<unsigned>(i.heads), i.format);
#ifdef LLAMINAR_CUDA_DSV4_HOPPER_SPLIT
            if (p.indexed->arithmetic != IndexerArithmetic::Exact) {
                if (p.indexed->tile.threads() != 512)
                    throw std::invalid_argument("FP8 indexer measurement requires a 512-thread selector");
                bytes = indexer_fp8::shortlistSharedBytes();
            }
#endif
            p.cooperative.emplace(Native::prepare(device, entry, p.indexed->tile.threads(), bytes, generation,
                NativeResidentLaunchPolicy::Cooperative, reserve));
        }
    }
    if (original) p.countedSparse.emplace(preparePortablePreSum(device, a, p.indexed, generation, reserve));
    if (!prefill)
    {
        const bool rawOwner = b.phase == NativeAttentionPhase::FixedDecodePosition;
        const auto entry = [rawOwner]<bool Selected, bool Spread, bool HopperKeys> {
            return rawOwner ? reinterpret_cast<const void *>(residentSparseDecodeKernel<Selected, true, Spread, HopperKeys>)
                            : reinterpret_cast<const void *>(residentSparseDecodeKernel<Selected, false, Spread, HopperKeys>);
        };
        const auto *function = entry.template operator()<false, false, false>();
        p.decodeMode = NativeAttentionDecodeMode::Direct;
        p.admittedContext = b.admittedContext;
        if (p.indexed)
        {
            const auto &i = p.indexed->indexer;
            const SparseSpreadGeometry geometry{p.admittedContext, a.window, a.ratio,
                a.topK, a.format.headDim, i.scoreRows, i.poolRows};
            p.decodeMode = nativeAttentionDecodeMode(device, b.phase, geometry);
            if (cut){
                // The live score prefix can be read concurrently with QK publication.
                // Check the entire original bindings once, before capture. Compare
                // distances, not end pointers, to avoid wrapping an address.
                const auto scores=reinterpret_cast<std::uintptr_t>(i.scores);
                const auto partial=reinterpret_cast<std::uintptr_t>(a.partial);
                const auto scoreBytes=std::uint64_t(i.scoreRows)*i.poolRows*sizeof(float);
                const auto partialBytes=deepSeekV4SparseAttentionPartialElements(a.heads,a.format.headDim)*sizeof(float);
                if(scores<=partial ? partial-scores<scoreBytes : scores-partial<partialBytes)
                    throw std::invalid_argument("DeepSeek-V4 fixed score and partial planes overlap");
                // The raw wave is concurrent with shortlist publication. Check
                // both writer intervals against each other and the live readers.
                const auto ids=reinterpret_cast<std::uintptr_t>(i.selected);
                const auto idBytes=std::uint64_t(i.topK)*sizeof(std::int32_t);
                const auto overlaps=[](std::uintptr_t x,std::uint64_t nx,std::uintptr_t y,std::uint64_t ny){
                    return x<=y ? y-x<nx : x-y<ny;
                };
                const auto touched=[&](const void *ptr,std::uint64_t bytes){
                    const auto address=reinterpret_cast<std::uintptr_t>(ptr);
                    return overlaps(ids,idBytes,address,bytes) || overlaps(scores,scoreBytes,address,bytes);
                };
                const auto headBytes=std::uint64_t(a.format.headDim)*sizeof(float);
                if(overlaps(ids,idBytes,scores,scoreBytes) ||
                   touched(a.query,headBytes*a.heads) || touched(a.chunkKV,headBytes) ||
                   touched(a.rawRing,std::uint64_t(a.window)*a.format.entryBytes()))
                    throw std::invalid_argument("DeepSeek-V4 CSA shortlist and raw QK bindings overlap");
            }
            const auto select = [&]<bool Spread> {
                return i.format.fp8() ? entry.template operator()<true, Spread, true>()
                                      : entry.template operator()<true, Spread, false>();
            };
            function = p.decodeMode == NativeAttentionDecodeMode::Spread
                ? select.template operator()<true>() : select.template operator()<false>();
        }
        static_assert(sizeof(backend::RawRingPackScratch) <= sizeof(backend::SparsePartitionScratch));
        auto shared = sizeof(backend::SparsePartitionScratch);
        if (b.indexer)
        {
            const auto &i = *b.indexer;
            shared = std::max({shared, sizeof(backend::IndexerShortlistScratch),
                sizeof(backend::IndexerDotScratch) + backend::indexerScoreSharedBytes(i.heads, i.format.headDim)});
        }
        if (cut) p.decodeMode = joinedDecodeMode(cut->layout, p.decodeMode);
        if (cut && cut->layout == DecodeAttentionLayout::GeneralPreSum)
        {
            p.preSum.emplace<GeneralPreSumArguments>(bindGeneralPreSum(device, cut->ingress, b, cut->projection,
                p.decodeMode, p.liveOutputBlocks));
            function = std::get<GeneralPreSumArguments>(p.preSum).codebooks ? reinterpret_cast<const void *>(&deepSeekV4GeneralPreSum)
                                                                          : reinterpret_cast<const void *>(&deepSeekV4GeneralPreSumQ8);
            shared = std::max(shared, sizeof(IngressScratch));
        }
        else if (cut)
        {
            p.preSum.emplace<PreSumArguments>(bindPreSum(device, cut->ingress, b, cut->projection, p.decodeMode));
            function = !p.indexed ? reinterpret_cast<const void *>(&deepSeekV4PreSumWindowOrHCA)
                : p.indexed->indexer.format.fp8() ? reinterpret_cast<const void *>(&deepSeekV4PreSumCSA)
                                                  : reinterpret_cast<const void *>(&deepSeekV4PreSumCSAMXFP4);
            std::size_t slab = sizeof(backend::pre_sum::StripPV);
            if (cut->layout == DecodeAttentionLayout::HopperFlow)
            {
                validatePreAttentionFlow(std::get<PreSumArguments>(p.preSum), b, cut->projection);
                p.flow = b.flow;
                p.exact = b.exact;
                function = p.indexed ? reinterpret_cast<const void *>(&deepSeekV4PreAttentionFlowCSA)
                                     : reinterpret_cast<const void *>(&deepSeekV4PreAttentionFlowWindowOrHCA);
                slab = decode_flow::kSharedBytes;
            }
            if (shared > slab) throw std::invalid_argument("DeepSeek-V4 pre-sum scratch obligation exceeds the strip bank");
            shared = slab;
        }
        p.decode.emplace(Native::prepare(device, function, backend::kThreads, shared, generation,
            NativeResidentLaunchPolicy::Cooperative, reserve));
        if (cut && cut->layout == DecodeAttentionLayout::GeneralPreSum)
            p.liveOutputBlocks = std::min(p.liveOutputBlocks, p.decode->maximumGrid());
        else if (cut)
        {
            p.liveOutputBlocks = std::min(p.decode->maximumGrid(), 4096u / (backend::kThreads/32u));
            if (p.liveOutputBlocks < 64u || groups > p.liveOutputBlocks / 32u)
                throw std::invalid_argument("DeepSeek-V4 pre-sum needs all concurrent local PV partitions");
            if (p.flow)
            {
                // The graph chose this layout from the device. The loaded kernel must now really have a resident block for every job.
                const auto roles = decode_flow::PreAttentionSchedule::of(p.liveOutputBlocks, p.indexed ? 64u : 0u);
                if (!roles.admits(static_cast<unsigned>(a.heads)))
                    throw std::invalid_argument("DeepSeek-V4 pre-attention dataflow lost the residency that its layout was admitted with");
            }
        }
    }
    return NativeAttentionProgram(std::make_shared<const Impl>(std::move(p)));
}

VerifierUndoLayer NativeAttentionProgram::committedAttentionState() const
{
    const auto &p = *impl_;
    if (!std::holds_alternative<PreSumArguments>(p.preSum)) throw std::logic_error("DeepSeek-V4 attention: only a fixed decode row names its committed state");
    const auto &ingress = std::get<PreSumArguments>(p.preSum).ingress;
    VerifierUndoLayer u{.ring = const_cast<std::uint8_t *>(reinterpret_cast<const std::uint8_t *>(p.attention.rawRing)),
        .entryBytes = static_cast<std::uint32_t>(p.attention.format.entryBytes()), .window = static_cast<std::uint32_t>(p.attention.window)};
    if (const auto &s = ingress.compressedAttention; s.pool.pool)
    {
        u.attentionKV = s.stateKV;
        u.attentionScore = s.stateScore;
        u.attentionRows = static_cast<std::uint32_t>(s.pool.geometry.stateRows());
        u.attentionWidth = static_cast<std::uint32_t>(s.pool.geometry.projectionWidth());
    }
    if (const auto &s = ingress.compressedIndexer; s.pool.pool)
    {
        u.indexerKV = s.stateKV;
        u.indexerScore = s.stateScore;
        u.indexerRows = static_cast<std::uint32_t>(s.pool.geometry.stateRows());
        u.indexerWidth = static_cast<std::uint32_t>(s.pool.geometry.projectionWidth());
    }
    return u;
}

const std::int32_t *NativeAttentionProgram::decodePosition() const
{
    if (!std::holds_alternative<PreSumArguments>(impl_->preSum)) throw std::logic_error("DeepSeek-V4 attention: only a fixed decode row has one position");
    return impl_->attention.positions;
}

void NativeAttentionProgram::record(void *stream, std::uint64_t generation) const
{
#if CUDART_VERSION >= 13000
    const auto native = static_cast<cudaStream_t>(stream);
    if (!impl_ || generation != impl_->generation || !native || native == cudaStreamLegacy || native == cudaStreamPerThread)
        throw std::invalid_argument("DeepSeek-V4 prefill attention requires its original stream and storage generation");
    if (impl_->joined) throw std::logic_error("Joined attention requires its original ingress grid roster");
    auto rows = impl_->rows;
    auto attention = impl_->attention;
    auto predecoded = impl_->predecoded;
    auto raw = impl_->raw;
    void *attentionArgs[]{predecoded ? static_cast<void *>(&*predecoded) : static_cast<void *>(&attention)}, *rawArgs[]{&raw};
    const auto work = [](void *function, void **arguments, unsigned shared = 0u,
        CUDACapturedKernelGrid grid = CUDACapturedKernelGrid::Ordinary, unsigned threads = backend::kThreads) {
        return CUDACapturedKernelWork{{.func = function, .gridDim = dim3(1), .blockDim = dim3(threads),
            .sharedMemBytes = shared, .kernelParams = arguments}, grid};
    };
    cudaGraphDeviceNode_t shortlist{}, sparseHandle{}, rawHandle{};
    cudaKernelNodeParams control{};
    control.gridDim = control.blockDim = dim3(1);
    cudaError_t status;
    if (impl_->decode)
    {
        auto full = ResidentSparseDecode{attention, raw, impl_->indexed.value_or(CompetitiveShortlist{}), rows.groups, impl_->admittedContext, impl_->visit};
        if (const auto *general = std::get_if<GeneralPreSumArguments>(&impl_->preSum))
        {
            auto args = *general;
            void *params[]{&args, &full};
            Native::launch(*impl_->decode, params, impl_->liveOutputBlocks, stream, generation);
            return;
        }
        if (const auto *hopper = std::get_if<PreSumArguments>(&impl_->preSum))
        {
            auto blocks = impl_->liveOutputBlocks;
            auto args = *hopper;
            auto *flow = impl_->flow;
            auto exact = impl_->exact;
            if (flow)
            {
                const auto proves = [&]<bool Selected>() {
                    return pre_attention_flow::admitsOperands<Selected>(args.ingress, full, args.output) && (!Selected || pre_attention_flow::admitsShortlist(full)) &&
                           pre_attention_flow::admitsSchedule<Selected>(args.ingress, args.output, decode_flow::PreAttentionSchedule::of(blocks, Selected ? 64u : 0u),
                                                                        static_cast<unsigned>(attention.heads));
                };
                if (!(impl_->indexed ? proves.template operator()<true>() : proves.template operator()<false>()))
                    throw std::logic_error("DeepSeek-V4 pre-attention dataflow would be launched with arguments that it does not compute");
            }
            void *params[]{&args.ingress, &full, &args.output, flow ? static_cast<void *>(&exact) : static_cast<void *>(&blocks), &flow};
            Native::launch(*impl_->decode, params, blocks, stream, generation);
            return;
        }
        auto resident = impl_->decode->maximumGrid();
        void *bodyArgs[]{&full, &resident};
        void *controlArgs[]{&sparseHandle, &full, &resident};
        control.func = impl_->indexed ? reinterpret_cast<void *>(selectResidentSparseDecodeGrid<true>)
                                      : reinterpret_cast<void *>(selectResidentSparseDecodeGrid<false>);
        control.kernelParams = controlArgs;
        const auto body = work(const_cast<void *>(impl_->decode->function()), bodyArgs,
            static_cast<unsigned>(impl_->decode->dynamicSharedBytes()), CUDACapturedKernelGrid::Cooperative);
        status = appendCUDADeferredKernelChain(native, control, std::size(controlArgs), {&body, 1});
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("DeepSeek-V4 resident decode attention recording: ") + cudaGetErrorString(status));
        return;
    }
    const auto sparse = work(const_cast<void *>(impl_->countedSparse->function()), attentionArgs,
        static_cast<unsigned>(impl_->countedSparse->dynamicSharedBytes()),
        predecoded ? CUDACapturedKernelGrid::Cooperative : CUDACapturedKernelGrid::Ordinary,
        impl_->countedSparse->threads());
    const auto window = work(reinterpret_cast<void *>(prefillSurvivingRawRowsKernel), rawArgs);
    if (impl_->phase == NativeAttentionPhase::CountedPrefillProjectionOwnsRaw ||
        impl_->phase == NativeAttentionPhase::CountedTensorParallelPrefill)
    {
        if (impl_->indexed)
        {
            auto indexed = *impl_->indexed;
            // Bound the counted grid to one CTA per available processor even
            // when smaller admitted tiles permit higher native occupancy.
            auto resident = impl_->cooperative->availableProcessors();
            void *scoreArgs[]{&indexed, &resident};
            if (indexed.arithmetic != IndexerArithmetic::Exact)
                scoreArgs[0] = &indexed.indexer;
            void *controlArgs[]{&shortlist, &sparseHandle, &rows, &indexed, &resident};
            control.func = reinterpret_cast<void *>(selectPrefillCSAProjectionOwnedRawGrids);
            control.kernelParams = controlArgs;
            const std::array chain{work(const_cast<void *>(impl_->cooperative->function()), scoreArgs,
                static_cast<unsigned>(impl_->cooperative->dynamicSharedBytes()), CUDACapturedKernelGrid::Cooperative,
                impl_->cooperative->threads()), sparse};
            status = appendCUDADeferredKernelChain(native, control, std::size(controlArgs), chain);
        }
        else
        {
            void *controlArgs[]{&sparseHandle, &rows};
            control.func = reinterpret_cast<void *>(selectPrefillProjectionOwnedRawGrids);
            control.kernelParams = controlArgs;
            status = appendCUDADeferredKernelChain(native, control, std::size(controlArgs), {&sparse, 1});
        }
    }
    else if (impl_->indexed)
    {
        auto indexed = *impl_->indexed;
        auto resident = impl_->cooperative->availableProcessors();
        void *scoreArgs[]{&indexed, &resident};
        void *controlArgs[]{&shortlist, &sparseHandle, &rawHandle, &rows, &indexed, &resident};
        control.func = reinterpret_cast<void *>(selectPrefillCSAGrids);
        control.kernelParams = controlArgs;
        const std::array chain{work(const_cast<void *>(impl_->cooperative->function()), scoreArgs,
            static_cast<unsigned>(impl_->cooperative->dynamicSharedBytes()), CUDACapturedKernelGrid::Cooperative,
            impl_->cooperative->threads()), sparse, window};
        status = appendCUDADeferredKernelChain(native, control, std::size(controlArgs), chain);
    }
    else
    {
        void *controlArgs[]{&sparseHandle, &rawHandle, &rows};
        control.func = reinterpret_cast<void *>(selectPrefillWindowGrids);
        control.kernelParams = controlArgs;
        const std::array chain{sparse, window};
        status = appendCUDADeferredKernelChain(native, control, std::size(controlArgs), chain);
    }
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 prefill attention chain recording: ") + cudaGetErrorString(status));
#else
    (void)stream;
    (void)generation;
    throw std::runtime_error("DeepSeek-V4 native prefill attention requires CUDA 13 device-updated work nodes");
#endif
}
}
#include "CUDADeepSeekV4PreAttentionRowsFlow.inc"

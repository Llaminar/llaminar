/**
 * @file CUDADeepSeekV4NativeAttentionImage.h
 * @brief Shared cold-bound attention operand image and grid-sizing helpers for parallel DeepSeek-V4 CUDA TUs.
 */
#pragma once
#include "CUDADeepSeekV4NativeAttention.h"
#include "CUDADeepSeekV4DecodeOutputCommon.cuh"
#include "CUDADeepSeekV4DecodeIngressCommon.cuh"
#include "CUDADeepSeekV4PrefillIngressImage.h"
#include "CUDADeepSeekV4PrefillOutputTiles.cuh"
#include "CUDADeepSeekV4FusedWo.h"
#include "CUDADeepSeekV4CountedIndexer.cuh"
#include "CUDADeepSeekV4GridVisits.cuh"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include "kernels/common/OrderedVisibleTileWork.h"
#include "kernels/common/CountedIndexerPass.h"
#include "kernels/common/CountedIndexerOwnership.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include <optional>
#include <variant>

namespace llaminar2::deepseek4::cuda
{
    namespace backend = cuda_detail;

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

    struct PreSumArguments
    {
        DecodeIngressArgs ingress;
        DecodeOutputArgs output;
    };

    /** @brief Wo-B borrows its original K32 workspace only after the joined Wo-A wave. */
    struct GeneralPreSumArguments
    {
        DecodeIngressArgs ingress;
        GroupedProjectionArgs lowRank;
        IngressProjectionWave<1> output;
        std::int8_t *codes;
        float *scales;
        NativeAttentionDecodeMode mode;
        bool lookahead;
        PeerPushBinding sum; ///< Declared inline: this kernel pushes the finished partial, because the collective stage launches nothing.
        bool codebooks; ///< Some matrix is neither Q8_0 nor floating and needs the dispatch over all codebooks.
    };
    static_assert(sizeof(GeneralPreSumArguments) + sizeof(ResidentSparseDecode) + 16u < 32764u);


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

#endif

    /** @brief One positive grid bound for the original counted operators. Empty
     * chunks read neither positions nor sparse keys and enable no compute work. */
    __device__ __forceinline__ unsigned portablePreSumBlocks(const ingress::PrefillIngressArgs &a, const AttentionRows &s,
        const CompetitiveShortlist &index, const post_attention::PrefillProjectionTiles &wo, unsigned resident)
    {
        const unsigned rows = a.rows.activeRows();
        if (!rows) return 0;
        const auto start = checkedStart(s.positions, rows);
        unsigned peak = max(prefillIngressGrid<false>(a, rows, resident), rows * s.groups);
        peak = max(peak, post_attention::prefillProjectionWork(wo, rows));
        if (index.indexer.selected)
            peak = max(peak, countedScoreBlocks(index, start, rows, countedScorePass(index, start, rows), resident));
        return min(resident, peak);
    }
} // namespace llaminar2::deepseek4::cuda

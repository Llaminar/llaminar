/**
 * @file CUDADeepSeekV4PrefillIngressDevice.cuh
 * @brief Shared argument and original publication phases of counted and fixed ingress.
 */
#pragma once
#include "CUDADeepSeekV4PrefillIngress.h"
#include "CUDADeepSeekV4GridVisits.cuh"
#include "CUDADeepSeekV4IngressFFN.cuh"
#include "CUDADeepSeekV4DSparkHCTape.cuh"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "CUDADeepSeekV4PrefillQueryNormRope.cuh"
#include "CUDADeepSeekV4PrefillIndexQuery.cuh"
#include "CUDADeepSeekV4PrefillHCReadWarp.cuh"
#include "CUDADeepSeekV4PrefillRowFinish.cuh"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressWorkspace.h"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
#include <cooperative_groups.h>

namespace llaminar2::deepseek4::cuda::ingress
{
    namespace wave = ::llaminar2::cuda::resident_projection;
    static_assert(counted_index_query::kWarpsPerCTA == counted_query::kWarpsPerCTA);

    /** @brief Original fixed draft/verifier or original counted prefill query ownership. */
    enum class QueryFinishOwner : std::uint8_t { FixedCTA, CountedWarp };

    /** @brief Original insertion order of the normalized, FP32-accumulated projection wave. */
    enum class NormalizedRole : unsigned { QueryA, RawKV, CompressorKV, CompressorGate, IndexKV, IndexGate, IndexWeight };

    enum class IngressMember : std::uint8_t { Original, HopperBF16, HopperGeneral };

    /** @brief Complete device operand image. Count and positions remain original device storage. */
    struct PrefillIngressArgs
    {
        DeviceRowRange rows;
        wave::ResidentProjectionWave<1> mix;
        HCReadArgs read;
        wave::ResidentProjectionWave<7> normalized;
        HeadNormRopeArgs bottleneck, rawFinish;
        wave::ResidentProjectionWave<2> query;
        HeadNormRopeArgs queryFinish, indexFinish;
        QueryFinishOwner queryOwner = QueryFinishOwner::FixedCTA;
        IndexerArithmetic indexerArithmetic = IndexerArithmetic::Exact;
        unsigned stripeDegree=0, stripeRank=0;
        unsigned tailTile=0; ///< Queries only for the last rows from a multiple of this; 0 = every row. Keys and state keep all rows.
        bool fusedSparseQuery = false; ///< Publish the main query as BF16 for the fused sparse owner.
        bool bf16Trunk = false; ///< forward-wide BF16 residual trunk.
        wave::ResidentDenseK32Bank bank;
        IngressCompactStateBinding compressedAttention, compressedIndexer;
        IngressMember member = IngressMember::Original; ///< Exact cold-bound entry and selector geometry.
        IngressFFN priorFFN;
        DSparkHCTapeView priorTape{}; ///< Bound only for the tap layers of a sharded DSpark target.
        GridVisit visit{}; ///< Filled only when the parent seals the joined pre-sum.
    };

    /** @return Two warpgroup tile widths; partial rows use narrow tiles without changing the order. */
    __device__ __host__ constexpr unsigned hopperIngressWidth(unsigned rows, unsigned columns)
    {
        if (columns <= 64u) return 16u;
        if (columns <= 512u) return rows <= 512u ? 32u : 64u;
        if (columns <= 1024u && rows <= 512u) return 64u;
        return 256u;
    }

    /** @return CTA tasks for an admitted split-wave projection; the HC mixer is rounded separately. */
    __device__ __host__ inline std::uint64_t hopperIngressProjectionTasks(const wave::ResidentProjection &p,
        unsigned rows, bool mixer)
    {
        if (p.kind == wave::ResidentProjectionEncoding::Packed)
            return wave::residentProjectionTiles(p, rows);
        const bool roundedMixer = mixer && p.kind == wave::ResidentProjectionEncoding::F32;
        if (!roundedMixer && (p.kind == wave::ResidentProjectionEncoding::F32 || p.kind == wave::ResidentProjectionEncoding::F16))
            return std::uint64_t(ingressUnits(rows, wave::kResidentFloatingRows)) *
                ingressUnits(p.columns, wave::kResidentFloatingColumns);
        return std::uint64_t(ingressUnits(rows, kIngressTileRows)) *
            ingressUnits(p.columns, roundedMixer ? kIngressMixTileN : hopperIngressWidth(rows, p.columns));
    }

    /** @return Largest useful wave in the positive prefix, bounded by exact compiled residency. */
    template<bool MaySelectGeneral = true>
    __device__ __host__ inline unsigned prefillIngressGrid(const PrefillIngressArgs &a, unsigned rows, unsigned resident)
    {
        const auto queries = static_cast<unsigned>(a.queryFinish.heads) * rows;
        const auto indexHeads = static_cast<unsigned>(a.indexFinish.heads) * rows;
        const auto queryCTAs = (queries + counted_query::kWarpsPerCTA - 1) / counted_query::kWarpsPerCTA;
        const auto indexCTAs = counted_index_query::tiles(indexHeads);
        const auto headCTAs = a.queryOwner == QueryFinishOwner::CountedWarp
            ? (queryCTAs > indexCTAs ? queryCTAs : indexCTAs)
            : queries + indexHeads;
        auto peak = headCTAs > 2u * rows ? headCTAs : 2u * rows;
        if (a.member != IngressMember::Original)
        {
            // Live nonempty split work is at least one four-word vector per
            // thread. Other phases may need more CTAs than their MMA tiles.
            if (rows)
            {
                const auto largest = a.mix.reduction > a.normalized.reduction ? a.mix.reduction : a.normalized.reduction;
                auto k = largest > a.query.reduction ? largest : a.query.reduction;
                if constexpr (MaySelectGeneral)
                    if (a.member == IngressMember::HopperGeneral)
                    {
                        const auto roundedK=[](const auto &w, bool mixer) {
                            for (auto i=0u;i<w.count;++i)
                            {
                                const auto e=w.projections[i].kind;
                                if (e==wave::ResidentProjectionEncoding::BF16 ||
                                    (mixer && e==wave::ResidentProjectionEncoding::F32)) return w.reduction;
                            }
                            return 0u;
                        };
                        const auto first=roundedK(a.mix,true), norm=roundedK(a.normalized,false), query=roundedK(a.query,false);
                        k=first>norm ? first : norm;
                        if (query>k) k=query;
                    }
                const auto cells = std::uint64_t(rows) * k;
                const auto splitWork = (cells + 4u * cuda_detail::kThreads - 1u) / (4u * cuda_detail::kThreads);
                if (splitWork > peak) peak = splitWork > resident ? resident : static_cast<unsigned>(splitWork);
            }
            const auto peakWave = [&](const auto &w, bool mixer) {
                if constexpr (MaySelectGeneral)
                    if (a.member == IngressMember::HopperGeneral && w.packs)
                    {
                        const auto packCTAs = wave::bk::residentBK64Tiles(rows * (w.reduction / 32u),
                            wave::kResidentProjectionWarps);
                        if (packCTAs > peak) peak = packCTAs > resident ? resident : packCTAs;
                    }
                const auto rowTiles = ingressUnits(rows, kIngressTileRows);
                for (unsigned i = 0; i < w.count; ++i)
                {
                    const auto cols = w.projections[i].columns;
                    auto work = std::uint64_t(rowTiles) * ingressUnits(cols, mixer ? kIngressMixTileN : hopperIngressWidth(rows, cols));
                    if constexpr (MaySelectGeneral)
                        if (a.member == IngressMember::HopperGeneral)
                            work = hopperIngressProjectionTasks(w.projections[i], rows, mixer);
                    if (work > peak) peak = work > resident ? resident : static_cast<unsigned>(work);
                }
            };
            peakWave(a.mix, true);
            peakWave(a.normalized, false);
            peakWave(a.query, false);
        }
        else
        {
            const auto mix = wave::residentProjectionWavePeak(a.mix, rows), normalized = wave::residentProjectionWavePeak(a.normalized, rows);
            const auto query = wave::residentProjectionWavePeak(a.query, rows);
            if (mix > peak) peak = mix;
            if (normalized > peak) peak = normalized;
            if (query > peak) peak = query;
        }
        return peak < resident ? peak : resident;
    }

    /** @brief Interleave the two ordered per-thread channel chains of a fresh R128 record. */
    __device__ __forceinline__ void publishFreshR128Interval(const CompressorPoolArgs &a, int start,
        int block, cuda_detail::CompressorIntervalScratch &bank)
    {
        constexpr unsigned Ratio = 128, Width = 512;
        static_assert(cuda_detail::kThreads == Width / 2);
        const auto first = static_cast<std::size_t>(block * Ratio - start) * Width + threadIdx.x;
        const auto score = a.score + first;
        const auto kv = a.kv + first;
        const auto ape = a.ape + threadIdx.x;
        float m0 = -FLT_MAX, m1 = -FLT_MAX;
#pragma unroll 4
        for (unsigned e = 0; e < Ratio; ++e)
        {
            const unsigned i = e * Width;
            m0 = fmaxf(m0, score[i] + ape[i]);
            m1 = fmaxf(m1, score[i + Width / 2] + ape[i + Width / 2]);
        }
        float sum0 = 0.0f, sum1 = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 4
        for (unsigned e = 0; e < Ratio; ++e)
        {
            const unsigned i = e * Width;
            const float w0 = expf((score[i] + ape[i]) - m0);
            const float w1 = expf((score[i + Width / 2] + ape[i + Width / 2]) - m1);
            sum0 += w0;
            sum1 += w1;
            acc0 = fmaf(w0, kv[i], acc0);
            acc1 = fmaf(w1, kv[i + Width / 2], acc1);
        }
        const float v0 = acc0 / sum0, v1 = acc1 / sum1;
        bank.vec[threadIdx.x] = v0;
        bank.vec[threadIdx.x + Width / 2] = v1;
        const float sq = fmaf(v1, v1, fmaf(v0, v0, 0.0f));
        cuda_detail::finishCompletedCompressorInterval<true>(a, block, sq, bank);
    }

    /** @brief Publish completed intervals from old carry before any CTA overwrites a surviving slot. */
    template<bool Overlaid = false>
    __device__ __forceinline__ void commitPrefillCompactState(const IngressCompactStateBinding &state,
        unsigned rows, cooperative_groups::grid_group grid, cuda_detail::CompressorIntervalScratch *bank = nullptr)
    {
        const auto &a = state.pool;
        if (!a.pool) return; // Static role absence, uniform across the entire grid.
        const auto &g = a.geometry;
        const int start = a.positions[0];
        if (start < 0 || static_cast<unsigned>(start) > 0x7fffffffu - rows)
            cuda_detail::invalidDeviceState();
        const int end = start + static_cast<int>(rows); // exclusive absolute position
        const int first = start / g.ratio, after = end / g.ratio;
        if (after > g.poolRows) cuda_detail::invalidDeviceState();
        for (auto block = first + static_cast<int>(blockIdx.x); block < after; block += static_cast<int>(gridDim.x))
        {
            if constexpr (Overlaid)
            {
                // Only fresh non-overlapping records own all their source rows.
                if (g.ratio == 128 && g.headDim == 512 && g.stream == CompressedStream::Attention &&
                    block * 128 >= start)
                    publishFreshR128Interval(a, start, block, *bank);
                else
                    cuda_detail::publishCompletedCompressorInterval<true>(a, start, block, *bank);
            }
            else cuda_detail::publishCompletedCompressorInterval<true>(a, start, block);
            __syncthreads(); // All readers of this CTA's packed-entry scratch complete before it is reused.
        }
        // No carry slot is reused until every completed interval's final old-state read.
        // If no interval completed, there is no corresponding producer/consumer edge.
        if (after != first) grid.sync();
        const int keep = min(static_cast<int>(rows), g.stateRows());
        const auto width = static_cast<unsigned>(g.projectionWidth());
        const auto home = a.paged.skip(static_cast<std::size_t>(g.stateRows()) * width);
        for (auto cell = blockIdx.x * blockDim.x + threadIdx.x; cell < static_cast<unsigned>(keep) * width;
             cell += gridDim.x * blockDim.x)
        {
            const unsigned col = cell % width;
            const int pos = end - keep + static_cast<int>(cell / width);
            const auto from = static_cast<std::size_t>(pos - start) * width + col;
            const auto into = home + static_cast<std::size_t>(pos % g.stateRows()) * width + col;
            state.stateKV[into] = a.kv[from];
            state.stateScore[into] = a.score[from] + a.ape[static_cast<std::size_t>(pos % g.ratio) * width + col];
        }
    }

    /** @brief Completed intervals of a chunk: [first, blockwise) take a whole block each, [blockwise, after) one warp each. */
    struct CompactIntervals { int start, first, blockwise, after; };

    template<unsigned Width>
    __device__ __forceinline__ CompactIntervals compactIntervals(const CompressorPoolArgs &a, unsigned rows)
    {
        const auto &g = a.geometry;
        const int start = a.positions[0];
        if (start < 0 || static_cast<unsigned>(start) > 0x7fffffffu - rows) cuda_detail::invalidDeviceState();
        const int first = start / g.ratio, after = (start + static_cast<int>(rows)) / g.ratio;
        if (after > g.poolRows) cuda_detail::invalidDeviceState();
        // Only the first interval can need carried rows.
        return {start, first, warp_rows::admitsInterval<Width>(a) ? min(after, max(first, (start + 7) / 4)) : after, after};
    }

    /**
     * @brief commitPrefillCompactState with one warp per interval, for the packed-query entries.
     * @tparam Width Channels of the stream: 512 for attention keys, 128 for index keys. Each role compiles only its own form.
     * @details Every interval writes its own record and reads carry that nobody replaces before the grid join, so their order is free.
     * Each pass derives its bounds again: a bound kept across the block-wide form does not fit into its registers.
     */
    template<unsigned Width>
    __device__ __forceinline__ void commitPrefillCompactRows(const IngressCompactStateBinding &state, unsigned rows,
        cooperative_groups::grid_group grid, void *storage)
    {
        const auto &a = state.pool;
        if (!a.pool) return; // Static role absence, uniform across the entire grid.
        const auto &g = a.geometry;
        {
            const auto range = compactIntervals<Width>(a, rows);
            if (range.after != range.blockwise)
            {
                auto &bank = *static_cast<warp_rows::IntervalBank *>(storage);
                warp_rows::stageBiases<Width>(a, bank);
                __syncthreads();
                warp_rows::eachWarp(static_cast<unsigned>(range.after - range.blockwise), [&](unsigned i) {
                    warp_rows::publishFreshR4Interval<Width>(a, range.start, range.blockwise + static_cast<int>(i), bank); });
            }
        }
        __syncthreads();
        {
            const auto range = compactIntervals<Width>(a, rows);
            auto &bank = *static_cast<cuda_detail::CompressorIntervalScratch *>(storage);
            for (auto block = range.first + static_cast<int>(blockIdx.x); block < range.blockwise;
                 block += static_cast<int>(gridDim.x))
            {
                bool published = false;
                if constexpr (Width == 512u)
                    if (g.ratio == 128 && g.headDim == 512 && g.stream == CompressedStream::Attention &&
                        block * 128 >= range.start)
                    {
                        publishFreshR128Interval(a, range.start, block, bank);
                        published = true;
                    }
                if (!published)
                {
                    if constexpr (Width == 128u) warp_rows::publishCarriedR4Interval(a, range.start, block, bank);
                    else cuda_detail::publishCompletedCompressorInterval<true>(a, range.start, block, bank);
                }
                __syncthreads();
            }
        }
        const auto range = compactIntervals<Width>(a, rows);
        // No carry slot is reused until every interval has read it.
        if (range.after != range.first) grid.sync();
        const int keep = min(static_cast<int>(rows), g.stateRows()), end = range.start + static_cast<int>(rows);
        const auto width = static_cast<unsigned>(g.projectionWidth());
        const auto home = a.paged.skip(static_cast<std::size_t>(g.stateRows()) * width);
        for (auto cell = blockIdx.x * blockDim.x + threadIdx.x; cell < static_cast<unsigned>(keep) * width;
             cell += gridDim.x * blockDim.x)
        {
            const unsigned col = cell % width;
            const int pos = end - keep + static_cast<int>(cell / width);
            const auto from = static_cast<std::size_t>(pos - range.start) * width + col;
            const auto into = home + static_cast<std::size_t>(pos % g.stateRows()) * width + col;
            state.stateKV[into] = a.kv[from];
            state.stateScore[into] = a.score[from] + a.ape[static_cast<std::size_t>(pos % g.ratio) * width + col];
        }
        __syncthreads(); // The next stream reuses the bank.
    }

    /** @brief finishIngressBottleneckAndRaw with one warp per row. @return False if a shape needs the block-wide form. */
    __device__ __forceinline__ bool finishBottleneckAndRawRows(const HeadNormRopeArgs &bottleneck,
        const HeadNormRopeArgs &raw, unsigned rows)
    {
        if (!warp_rows::admitsBottleneck(bottleneck) || !warp_rows::admitsRaw(raw)) return false;
        warp_rows::eachWarp(2u * rows, [&](unsigned task) {
            if (task < rows) warp_rows::finishRow<1024, false>(bottleneck, task);
            else warp_rows::finishRow<512, true>(raw, task - rows);
        });
        return true;
    }

    /** @brief Complete both original pre-query head transforms before consuming the bottleneck. */
    __device__ __forceinline__ void finishIngressBottleneckAndRaw(const PrefillIngressArgs &a, unsigned rows,
        cuda_detail::HeadNormRopeTileScratch &head)
    {
        for (auto task = blockIdx.x; task < 2u * rows; task += gridDim.x)
        {
            const bool raw = task >= rows;
            cuda_detail::executeHeadNormRopeTile(raw ? a.rawFinish : a.bottleneck,
                static_cast<int>(raw ? task - rows : task), head);
            __syncthreads();
        }
    }

    /** @brief Complete the original main query and optional indexer head transforms. */
    __device__ __forceinline__ void finishIngressQueryHeads(const PrefillIngressArgs &a, unsigned rows,
        cuda_detail::HeadNormRopeTileScratch &head)
    {
        const auto primary = rows * static_cast<unsigned>(a.queryFinish.heads);
        const auto indexHeads = rows * static_cast<unsigned>(a.indexFinish.heads);
        if (a.queryOwner == QueryFinishOwner::CountedWarp)
        {
            const auto first = blockIdx.x * counted_query::kWarpsPerCTA + threadIdx.x / 32u;
            for (auto task = first; task < primary; task += gridDim.x * counted_query::kWarpsPerCTA)
                counted_query::publishHead(a.queryFinish, task);
            // Index QAT owns disjoint heads; no scratch reuse edge from the
            // primary query warps, and compact state reads other projections.
            counted_index_query::publish(a.indexFinish, indexHeads, a.indexerArithmetic);
        }
        else
        {
            for (auto task = blockIdx.x; task < primary + indexHeads; task += gridDim.x)
            {
                const bool index = task >= primary;
                cuda_detail::executeHeadNormRopeTile(index ? a.indexFinish : a.queryFinish,
                    static_cast<int>(index ? task - primary : task), head);
                __syncthreads();
            }
        }
    }

    /**
     * @brief Publish and join the previous block's in-place HC write before reading trunk rows.
     * @tparam Tape Whether this entry can serve a tap layer of a sharded DSpark target.
     */
    template <bool Tape = true>
    __device__ __forceinline__ void publishPriorFFN(const PrefillIngressArgs &a, unsigned rows,
        cooperative_groups::grid_group grid)
    {
        if (a.priorFFN.write.output)
        {
            // Every HC output column is independent, including in-place trunk.
            const auto width = static_cast<unsigned>(a.priorFFN.write.hidden);
            // Keep the same work mapping and arithmetic. Expose shift/mask
            // indexing for the checkpoint's 4096 columns.
            const auto writeColumns = [&](unsigned columns) {
                visitFFNColumns(a.priorFFN, rows, columns, [&](unsigned i, float value) {
                    cuda_detail::publishHCColumn(a.priorFFN.write, i / columns, static_cast<int>(i % columns), value);
                });
            };
            if (width == 4096u) writeColumns(4096u);
            else writeColumns(width);
            grid.sync();
            if constexpr (Tape) if (a.priorTape.bank)
            {
                // Tap layers only: fold the lanes just stored, in the order the inline publishers use. A second copy
                // of the column writer would double its code in every kernel that contains this ingress.
                const auto &write = a.priorFFN.write;
                const auto &tape = a.priorTape;
                const auto kept = static_cast<unsigned>(tape.retainedRows);
                const auto skip = rows > kept ? rows - kept : 0u;
                const auto columns = static_cast<std::size_t>(rows - skip) * width;
                const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
                for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < columns; i += stride)
                {
                    const auto row = i / width, column = i % width;
                    const float *lanes = write.output + (skip + row) * write.hc * width + column;
                    DSparkHCLaneMean mean{.retained = true};
                    for (int lane = 0; lane < write.hc; ++lane) mean(lane, lanes[static_cast<std::size_t>(lane) * width]);
                    tape.bank[(row * tape.layers + tape.ordinal) * width + column] =
                        __fdiv_rn(mean.value, static_cast<float>(write.hc));
                }
                grid.sync();
            }
        }
    }

    /** @brief Every CTA reuses its native scratch only after all previous byte readers have joined. */
    union PrefillIngressScratch
    {
        wave::ResidentProjectionScratch projection;
        cuda_detail::HCReadScratch hc;
        hc_warp::Scratch hcWarp;
        cuda_detail::HeadNormRopeTileScratch head;
        float grouped[16][256]; ///< Matches kProjectionRowTile x kProjectionColumns.
    };

    /** @brief Admit only the original normalized BF16 roles to row-vector staging.
     * @details Exact verifier ingress retains its leading q_a ownership. Counted
     * prefill also stages raw KV and the roles of admitted compact owners: ratio
     * 4 or 128 main compressor and ratio 4 indexer. Binding validated those
     * geometries against the corresponding projection widths and destinations.
     * Neither a particular SM nor an aligned/full global tile is required.
     * Other encodings and the separate query (including counted FP64) are not
     * selected by this slot mask.
     */
    __device__ __forceinline__ wave::ResidentRowVectorSlots normalizedVectorSlots(const PrefillIngressArgs &a)
    {
        const auto bit = [](NormalizedRole role) { return 1u << static_cast<unsigned>(role); };
        auto mask = bit(NormalizedRole::QueryA);
        if (a.queryOwner == QueryFinishOwner::CountedWarp)
        {
            mask |= bit(NormalizedRole::RawKV);
            if (a.compressedAttention.pool.pool)
                mask |= bit(NormalizedRole::CompressorKV) | bit(NormalizedRole::CompressorGate);
            if (a.compressedIndexer.pool.pool)
                mask |= bit(NormalizedRole::IndexKV) | bit(NormalizedRole::IndexGate) | bit(NormalizedRole::IndexWeight);
        }
        return {mask};
    }

    /** @brief Non-owning view of a grid-constant projection roster. */
    struct PortableWave
    {
        static constexpr unsigned capacity = 7;
        const wave::ResidentProjection *projections;
        const float *input;
        unsigned count, reduction;
        bool packs;
        static constexpr bool fixedKDouble = false;

        template<unsigned N>
        __device__ __forceinline__ explicit PortableWave(const wave::ResidentProjectionWave<N> &w)
            : projections(w.projections), input(w.input), count(w.count), reduction(w.reduction), packs(w.packs)
        {
            static_assert(N <= capacity);
        }
    };

} // namespace llaminar2::deepseek4::cuda::ingress

/** @file DeepSeekV4RowsFlow.h
 * @brief Block schedule of the decode dataflows that carry the rows of one grouped target forward.
 *
 * A speculative transaction verifies the anchor and its proposals in one forward of two to six rows. Every row is an ordinary decode
 * row: same operands, same chains and folds. The grouped kernels therefore run the jobs of the one-row dataflow
 * (DeepSeekV4DecodeFlow.h) for all rows at once and differ only in who does what:
 *
 *   - weights that do not depend on the row (router rows, shared expert) are held once and applied to every row;
 *   - jobs that exist once per row (stream update, ranking, packing) get one set of blocks per row;
 *   - routed half tiles become a list of (row, route, tile) jobs that the blocks deal out among themselves.
 *
 * Each row owns one bank and one argument image, so the device functions of the one-row program are used unchanged.
 * Host admission, device code and device-free tests share this file.
 */
#pragma once
#include "DeepSeekV4DecodeFlow.h"

#if defined(__CUDACC__)
#define DSV4_ROWS_HD __host__ __device__ __forceinline__ constexpr
#else
#define DSV4_ROWS_HD constexpr
#endif

namespace llaminar2::deepseek4::decode_flow
{
    /**
     * @brief Scratch of one post-attention row, in this order: codes of the hidden row and of the routed middle rows (bytes), then FP32 words:
     *        their block scales and the gate and up rows of the shared expert.
     */
    inline constexpr unsigned kMaxWideBodyRows = 64u;
    inline constexpr unsigned kGroupedPostSharedBytes = 55296u; ///< 54 KB dynamic SMEM: 4 * 54 KB = 216 KB <= 227 KB (4 CTAs/SM on H100).
    inline constexpr std::size_t kPostRowHidden = 4096, kPostRowMiddle = 6u * 1024u, kPostRowShared = 1024;
    inline constexpr std::size_t kPostRowScratchBytes = kPostRowHidden + kPostRowMiddle +
        (kPostRowHidden / 32u + kPostRowMiddle / 32u + 2u * kPostRowShared) * sizeof(float);
    static_assert(kPostRowScratchBytes % 32u == 0u && (kPostRowHidden + kPostRowMiddle) % sizeof(float) == 0u);

    /**
     * @brief Blocks of the post-attention dataflow for several rows, on the grid of the one-row program.
     *
     *   block 0                 idle
     *   stripes     1 .. 256    sixteen output columns each. The first 32 per row update that row's streams before anything else
     *   routers   257 .. 342    hold the router rows and score every row
     *   singles   343 .. 390    per row: ranker, four packers, SwiGLU packer, coefficients, clerk
     *
     * Stripes and routers are the workers of the routed half tiles. Worker j begins with job j and takes the others from a counter.
     * Then they compute routed Down, which a second counter deals out.
     */
    struct PostAttentionRowsSchedule
    {
        static constexpr unsigned kMaxRows = 8;
        static constexpr unsigned kGrid = PostAttentionSchedule::kGrid, kStripes = PostAttentionSchedule::kStripes;
        static constexpr unsigned kRouters = PostAttentionSchedule::kRouters, kRowsPerRouter = PostAttentionSchedule::kRowsPerRouter;
        static constexpr unsigned kPackers = PostAttentionSchedule::kPackers, kTiles = PostAttentionSchedule::kTiles;
        static constexpr unsigned kFirstStripe = 1, kFirstRouter = kFirstStripe + kStripes, kFirstSingle = kFirstRouter + kRouters;
        static constexpr unsigned kWorkers = kStripes + kRouters;
        /**
         * Kinds of single jobs. Block kFirstSingle + kind * kMaxRows + row does job `kind` of `row`.
         * To fit 8 rows in the 396-block H100 grid (53 single blocks left), kClerk runs on the kRanker block after
         * Ranked, and kSwiGLU runs on the first kPacker block after Packed.
         */
        static constexpr unsigned kRanker = 0, kFirstPacker = 1, kSwiGLU = kFirstPacker, kClerk = kRanker,
            kCoefficients = kFirstPacker + kPackers, kKinds = kCoefficients + 1;
        static constexpr unsigned kJobsPerRow = 2u * kTiles; ///< Gate and Up half of every tile.
        static_assert(kResidualWorkers * kMaxRows <= kStripes && kFirstSingle + kKinds * kMaxRows <= kGrid);
        static_assert(kWorkers <= kJobsPerRow); // The first half tile of every worker exists with one row already.
        /**
         * Routed Down is dealt out as well, sixteen columns of one row at a time and in ascending order of the rows. Its time varies with the memory traffic of all
         * blocks: with columns of its own for every stripe the grid ended with the slowest one, and routers had nothing to do.
         */
        static constexpr unsigned kDownJobsPerRow = kStripes;
        DSV4_ROWS_HD static unsigned downRow(unsigned job) noexcept { return job / kDownJobsPerRow; }
        DSV4_ROWS_HD static unsigned downColumn(unsigned job) noexcept { return job % kDownJobsPerRow * 16u; }

        /** @return Whether a device that keeps @p blocks blocks resident can run @p rows rows. */
        DSV4_ROWS_HD static bool admits(unsigned blocks, unsigned rows) noexcept { return blocks >= kGrid && rows >= 1u && rows <= kMaxRows; }
    };

    /** @brief The pre-attention dataflow for several rows uses the grid and the block ranges of PreAttentionSchedule, see CUDADeepSeekV4PreAttentionRowsFlow.cuh. */
    struct PreAttentionRowsSchedule
    {
        static constexpr unsigned kMaxRows = PostAttentionRowsSchedule::kMaxRows;
        static constexpr unsigned kHolders = 8; ///< Panels of sixteen columns under one row of weight factors. Each of their holders rounds another row.
        static_assert(kMaxRows <= kHolders);

        /** @return Which row the block with output columns PreAttentionSchedule::outputColumns(b) rounds for all holders under the same factors. kHolders or more: none. */
        DSV4_ROWS_HD static unsigned outputProducer(const PreAttentionSchedule &s, unsigned b) noexcept
        {
            const unsigned first = s.outputColumns(b).first, block = first & ~127u, halves = 16u * s.attention; // Holders of half panels begin at this column.
            if (b < s.attention) return (first - block) / 16u;
            const unsigned from = halves > block ? halves : block;
            return (from - block) / 16u + (first - from) / 8u;
        }

        /**
         * @return Row whose raw entry block @p b writes into the ring once all rows are merged; the number of rows or more: none. An entry replaces one that the rows
         * before it still read. The last blocks of the grid have no output columns if it is large enough, so they do this while the others project the output.
         */
        DSV4_ROWS_HD static unsigned ringRow(const PreAttentionSchedule &s, unsigned b) noexcept { return s.grid - 1u - b; }
        /**
         * @return Whether the state of the index is committed by the blocks of lateIndexJob(). The scores read it, so a forward that scores needs it early. Without scores one
         * block could still commit it before its low-rank panel. From four rows on this panel would be the last one, and the output projection would wait for it. With fewer
         * rows it is in time, and the late blocks would be the last ones of the grid (measured on an H100 with real weights: 1.5 us slower at two and three rows, 6 us
         * faster at four).
         */
        DSV4_ROWS_HD static bool sharesLateIndex(unsigned rows, bool scoring) noexcept { return !scoring && rows >= 4u; }
        /**
         * @return Share of block @p b in the state of the index if sharesLateIndex(). 0: the pool entries. 1 + r: the carried state of row r. More: none. The blocks
         * next to those of ringRow() do this behind their low-rank panels.
         */
        DSV4_ROWS_HD static unsigned lateIndexJob(const PreAttentionSchedule &s, unsigned b) noexcept { return ringRow(s, b) - kMaxRows; }

        // Attention. Keys and values go to the workers, merges to the attention blocks: a block can own merges without being a worker.
        static constexpr unsigned kReservedJobs = 2u + 2u * kMaxRows; ///< Output blocks from PreAttentionSchedule::firstJob() on whose single jobs others wait for.
        static constexpr unsigned kNone = ~0u;
        /**
         * @return Early blocks, from block one on, that hold a panel of query B in a forward that scores nothing. The index heads take so many blocks that not every
         * panel has a holder of its own, and all heads would wait for a second round of these few. Without scores there are no index heads to compute.
         */
        DSV4_ROWS_HD static unsigned lentBlocks(const PreAttentionSchedule &s, bool scoring) noexcept
        {
            constexpr unsigned panels = PreAttentionSchedule::kQueryPanels;
            const unsigned missing = panels > s.query ? panels - s.query : 0u, most = (s.early - 1u) / 2u; // The others project states and finish the raw rows.
            return !s.shortlist || scoring ? 0u : missing < most ? missing : most;
        }
        /**
         * @param before Panel that block @p b had before, or kNone for its first one.
         * @return Next panel of query B or the index query that block @p b holds, or kNone. Holders pass over the panels of lentBlocks(). Only the scores read the index
         * query, so a forward without them does not compute it: its holders are the blocks that finish the query heads and stage the values.
         */
        DSV4_ROWS_HD static unsigned queryPanel(const PreAttentionSchedule &s, bool scoring, unsigned b, unsigned before) noexcept
        {
            constexpr unsigned panels = PreAttentionSchedule::kQueryPanels;
            const unsigned lent = lentBlocks(s, scoring);
            if (b - 1u < lent) return before == kNone ? s.query + b - 1u : kNone;
            if (b < s.early + PreAttentionSchedule::kRowBlocks) return kNone;
            unsigned n = before == kNone ? s.holder(b) : before + s.query;
            if (n - s.query < lent) n += s.query;
            return n < (scoring ? s.panels() : panels) ? n : kNone;
        }
        /**
         * @param scoring Whether a row scores its pool.
         * @return Blocks that project the states of the compressors. The row blocks always do. The early blocks have the index heads and the scores of a shortlist to
         * compute; if no row is scored, nobody waits for those, and they project states first.
         */
        DSV4_ROWS_HD static ColumnRange stateBlocks(const PreAttentionSchedule &s, bool scoring) noexcept
        {
            const unsigned first = scoring ? s.early : 1u + lentBlocks(s, false);
            return {first, s.early + PreAttentionSchedule::kRowBlocks - first};
        }
        /** @return Number of block @p b among stateBlocks(), or kNone. The row blocks come first: they have the inputs at once. */
        DSV4_ROWS_HD static unsigned stateUnit(const PreAttentionSchedule &s, bool scoring, unsigned b) noexcept
        {
            constexpr unsigned rowBlocks = PreAttentionSchedule::kRowBlocks;
            if (b - s.early < rowBlocks) return b - s.early; // Huge for blocks in front of the range.
            const unsigned first = 1u + lentBlocks(s, scoring);
            return !scoring && b >= first && b < s.early ? rowBlocks + b - first : kNone;
        }
        /**
         * @param states Whether the layer has compressors.
         * @return Blocks that take no key and value tasks: every row would wait for them until their states are done. With scores the tasks wait for those longer than
         * for the states, and leaving blocks out would only make the others slower.
         */
        DSV4_ROWS_HD static ColumnRange busyBlocks(const PreAttentionSchedule &s, bool states, bool scoring) noexcept
        {
            return states && !scoring ? stateBlocks(s, false) : ColumnRange{s.early, 0u};
        }
        /** @return Number of block @p b among workers(), or kNone. */
        DSV4_ROWS_HD static unsigned worker(const PreAttentionSchedule &s, ColumnRange busy, unsigned b) noexcept
        {
            const unsigned first = s.firstJob();
            if (b - busy.first < busy.count || b - first < kReservedJobs) return kNone; // Differences are huge for blocks in front of the range.
            return b - (b < busy.first ? 0u : busy.count) - (b < first ? 0u : kReservedJobs);
        }
        DSV4_ROWS_HD static unsigned workers(const PreAttentionSchedule &s, ColumnRange busy) noexcept { return s.grid - kReservedJobs - busy.count; }
        /** @return Half head of @p row that attention block @p b merges; there is none from @p halves on. The rows follow each other without a gap. */
        DSV4_ROWS_HD static unsigned mergeTask(const PreAttentionSchedule &s, unsigned b, unsigned row, unsigned halves) noexcept
        {
            return (b + s.attention - row * halves % s.attention) % s.attention;
        }
    };

    /**
     * @brief The K = 4096 inputs of one row, rounded once for all blocks that multiply them.
     *
     * A row meets the weights as two E4M3 limbs times one power of two (CUDADeepSeekV4FlowPanel.cuh). They depend on the row and on the weight factors, which
     * 128 neighbouring output columns share. One block writes them, and all holders of these columns read 8 KB instead of loading, scaling and rounding 16 KB
     * each. The arrival carries the launch number, so PreAttentionRowArrivals must be zero before the first launch, like a bank. The rounded
     * inputs themselves are in PreAttentionRowScratch.
     */
    struct PreAttentionRowInputs
    {
        static constexpr unsigned kQueryA = 0, kRawKV = 8, kOutputA = 12, kOutputB = 44, kBlocks = 76; ///< First block of 128 columns of every matrix.
        static constexpr unsigned kBytes = 8192;
        struct alignas(128) Arrival
        {
            Packet scale;  ///< Power of two of the products. Published last.
            float inverse; ///< Factor that normalized the hidden row.
        };
    };
    struct PreAttentionRowArrivals
    {
        PreAttentionRowInputs::Arrival arrival[PreAttentionRowInputs::kBlocks];
        PreAttentionRowInputs::Arrival preSplitState; ///< Dedicated readiness packet for hidden2Limb (disjoint from OutputB).
    };
    struct PreAttentionRowScratch
    {
        alignas(128) std::uint8_t limbs[PreAttentionRowInputs::kBlocks][PreAttentionRowInputs::kBytes]; ///< In the order of rows_panel::storeWide().
        alignas(128) std::uint8_t hidden2Limb[2u * PreAttentionRowInputs::kBytes];                        ///< Pre-split 2-limb BF16 normalized hidden row for state matrices (disjoint from limbs).
        alignas(128) float query[1024];                                                                   ///< Query A, normalized for the readers of query B.
        alignas(128) float extraKept[64][6u * decode_flow::kThreads]; ///< Overflow KeptValues slot for a block's 4th value job when kMaxRows > 6.
    };
    /** @brief Memory in which the rows of a launch exchange their rounded inputs, one element of each array per row. A launch needs both arrays. */
    struct PreAttentionRowMemory
    {
        PreAttentionRowArrivals *arrivals; ///< Cleared together with the banks.
        PreAttentionRowScratch *scratch;   ///< Needs no initial value.
        /** @return Whether both arrays exist and are aligned. */
        [[nodiscard]] bool valid() const noexcept
        {
            const auto aligned = [](const auto *p) { return p && reinterpret_cast<std::uintptr_t>(p) % alignof(decltype(*p)) == 0u; };
            return aligned(arrivals) && aligned(scratch);
        }
    };
    /** @brief Memory of one row in an allocation that PreAttentionRowStorage lays out. */
    inline constexpr std::size_t kPreRowBytes = sizeof(PreAttentionBank) + sizeof(PreAttentionRowArrivals) + sizeof(PreAttentionRowScratch);
    /** @brief One allocation for R rows: R banks, then R arrivals, then R scratch areas. Narrower launches use the same places. */
    struct PreAttentionRowStorage
    {
        PreAttentionBank *banks;
        PreAttentionRowMemory rows;
        /** @param base At least @p capacity * kPreRowBytes bytes with the alignment of a bank. @param capacity R, for a launch of any width. */
        [[nodiscard]] static PreAttentionRowStorage at(void *base, std::size_t capacity) noexcept
        {
            auto *const banks = static_cast<PreAttentionBank *>(base);
            auto *const arrivals = reinterpret_cast<PreAttentionRowArrivals *>(banks + capacity);
            return {banks, {arrivals, reinterpret_cast<PreAttentionRowScratch *>(arrivals + capacity)}};
        }
    };
    static_assert(sizeof(PreAttentionBank) % 128u == 0u);
    static_assert(sizeof(PreAttentionRowArrivals) % 128u == 0u);
    static_assert(sizeof(PreAttentionRowScratch) % 128u == 0u);
}
#undef DSV4_ROWS_HD

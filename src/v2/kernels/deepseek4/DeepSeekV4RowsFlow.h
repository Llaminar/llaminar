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
    /** @brief Bytes reserved for the sealed argument image of one post-attention row. The device code asserts that its image fits. */
    inline constexpr std::size_t kPostRowArgumentBytes = 2048;
    /**
     * @brief Scratch of one post-attention row, in this order: codes of the hidden row and of the routed middle rows (bytes), then FP32 words:
     *        their block scales and the gate and up rows of the shared expert.
     */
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
     */
    struct PostAttentionRowsSchedule
    {
        static constexpr unsigned kMaxRows = 6;
        static constexpr unsigned kGrid = PostAttentionSchedule::kGrid, kStripes = PostAttentionSchedule::kStripes;
        static constexpr unsigned kRouters = PostAttentionSchedule::kRouters, kRowsPerRouter = PostAttentionSchedule::kRowsPerRouter;
        static constexpr unsigned kPackers = PostAttentionSchedule::kPackers, kTiles = PostAttentionSchedule::kTiles;
        static constexpr unsigned kFirstStripe = 1, kFirstRouter = kFirstStripe + kStripes, kFirstSingle = kFirstRouter + kRouters;
        static constexpr unsigned kWorkers = kStripes + kRouters;
        /** Kinds of single jobs. Block kFirstSingle + kind * kMaxRows + row does job `kind` of `row`. */
        static constexpr unsigned kRanker = 0, kFirstPacker = 1, kSwiGLU = kFirstPacker + kPackers, kCoefficients = kSwiGLU + 1, kClerk = kCoefficients + 1, kKinds = kClerk + 1;
        static constexpr unsigned kJobsPerRow = 2u * kTiles; ///< Gate and Up half of every tile.
        static_assert(kResidualWorkers * kMaxRows <= kStripes && kFirstSingle + kKinds * kMaxRows <= kGrid);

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

        // Attention. Keys and values go to the workers, merges to the attention blocks: a block can own merges without being a worker.
        static constexpr unsigned kReservedJobs = 3u + 2u * kMaxRows; ///< Output blocks from PreAttentionSchedule::firstJob() on whose single jobs others wait for.
        static constexpr unsigned kNone = ~0u;
        /**
         * @param scoring Whether a row scores its pool.
         * @return Early blocks that hold a panel of query B first. A shortlist takes so many early blocks that the others would need a second turn for the last
         * panels, and every query head waits for query B. The early blocks are free for it unless they have scores to compute. They are the last early blocks,
         * because the first ones finish the raw rows.
         */
        DSV4_ROWS_HD static unsigned extraHolders(const PreAttentionSchedule &s, bool scoring) noexcept
        {
            constexpr unsigned panels = PreAttentionSchedule::kQueryPanels, busy = 1u + kMaxRows;
            if (!s.shortlist || scoring || s.query >= panels || s.early <= busy) return 0u;
            return panels - s.query < s.early - busy ? panels - s.query : s.early - busy;
        }
        /** @return Holders of query panels. Holder h has the panels h, h + holders, and so on. */
        DSV4_ROWS_HD static unsigned panelHolders(const PreAttentionSchedule &s, bool scoring) noexcept { return s.query + extraHolders(s, scoring); }
        /** @return Number of block @p b among panelHolders(), or kNone. */
        DSV4_ROWS_HD static unsigned panelHolder(const PreAttentionSchedule &s, bool scoring, unsigned b) noexcept
        {
            const unsigned extra = extraHolders(s, scoring);
            if (b >= s.early + PreAttentionSchedule::kRowBlocks) return s.holder(b);
            return b < s.early && b + extra >= s.early ? s.query + (b + extra - s.early) : kNone;
        }
        /**
         * @return Number of blocks that project the states of the compressors. The row blocks always do. The early blocks have the index heads and the scores of a
         * shortlist to compute; if no row is scored, nobody waits for those, and all of them but extraHolders() project states first.
         */
        DSV4_ROWS_HD static unsigned stateBlocks(const PreAttentionSchedule &s, bool scoring) noexcept
        {
            return PreAttentionSchedule::kRowBlocks + (scoring ? 0u : s.early - 1u - extraHolders(s, scoring));
        }
        /** @return Number of block @p b among stateBlocks(), or kNone. The row blocks come first: they have the inputs at once. */
        DSV4_ROWS_HD static unsigned stateUnit(const PreAttentionSchedule &s, bool scoring, unsigned b) noexcept
        {
            constexpr unsigned rowBlocks = PreAttentionSchedule::kRowBlocks;
            if (b - s.early < rowBlocks) return b - s.early; // Huge for blocks in front of the range.
            return !scoring && b && b + extraHolders(s, scoring) < s.early ? rowBlocks + b - 1u : kNone;
        }
        /**
         * @param states Whether the layer has compressors.
         * @return Blocks that take no key and value tasks: every row would wait for them until their states are done. With scores the tasks wait for those longer than
         * for the states, and leaving blocks out would only make the others slower.
         */
        DSV4_ROWS_HD static ColumnRange busyBlocks(const PreAttentionSchedule &s, bool states, bool scoring) noexcept
        {
            return states && !scoring ? ColumnRange{1u, s.early + PreAttentionSchedule::kRowBlocks - 1u} : ColumnRange{s.early, 0u};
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
     * each. The arrival carries the launch number, so the memory must be zero before the first launch, like a bank.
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
        Arrival arrival[kBlocks];
        alignas(128) std::uint8_t limbs[kBlocks][kBytes]; ///< In the order of rows_panel::storeWide().
        alignas(128) float query[1024];                   ///< Query A, normalized for the readers of query B.
    };
    /** @brief Memory of one row. An allocation for R rows has R banks and then the inputs of R rows; narrower launches use the same places. */
    inline constexpr std::size_t kPreRowBytes = sizeof(PreAttentionBank) + sizeof(PreAttentionRowInputs);
    static_assert(sizeof(PreAttentionBank) % 128u == 0u);
}
#undef DSV4_ROWS_HD

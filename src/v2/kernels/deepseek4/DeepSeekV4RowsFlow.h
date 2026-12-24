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
     * Stripes and routers are the workers of the routed half tiles: job j belongs to worker j % kWorkers.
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
        /** @return Half-tile jobs of worker @p worker for @p rows rows. Its jobs are worker, worker + kWorkers, ... */
        DSV4_ROWS_HD static unsigned jobsOf(unsigned worker, unsigned rows) noexcept
        {
            const unsigned jobs = rows * kJobsPerRow;
            return worker < jobs ? (jobs - worker + kWorkers - 1u) / kWorkers : 0u;
        }
    };

    /** @brief The pre-attention dataflow for several rows uses the grid and the block ranges of PreAttentionSchedule, see CUDADeepSeekV4PreAttentionRowsFlow.cuh. */
    struct PreAttentionRowsSchedule
    {
        static constexpr unsigned kMaxRows = PostAttentionRowsSchedule::kMaxRows;
    };
}
#undef DSV4_ROWS_HD

/** @file DeepSeekV4DecodeFlow.h
 * @brief Memory and block schedule of the decode megakernels that run as a dataflow.
 *
 * With a grid barrier every block waits for the slowest one, whatever that block is doing. The flow kernels have no such barrier.
 * Every block has a fixed list of jobs, reports what it has finished to named events and waits only for the events that it needs.
 *
 * Host admission, device code and device-free tests share this description of what such a kernel needs besides its operands:
 *
 *   - a bank of device memory that outlives the launch. It carries the launch number, the event counters and the packets on the
 *     critical path. One participant owns one bank per kernel. Its launches never overlap, so all layers and graphs use the same one.
 *   - the division of the grid into jobs, a pure function of the grid and of the layer geometry.
 *
 * A grid that is too small for a schedule is not an error: admission then selects the program for general shapes.
 */
#pragma once
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define DSV4_FLOW_HD __host__ __device__ __forceinline__ constexpr
#else
#define DSV4_FLOW_HD constexpr
#endif

namespace llaminar2::deepseek4::decode_flow
{
    inline constexpr unsigned kThreads = 256;
    inline constexpr unsigned kResidents = 3;       ///< Blocks per SM. Shared memory and registers of both kernels are sized for it.
    inline constexpr unsigned kSharedBytes = 75264; ///< Shared memory of one block.
    inline constexpr unsigned kResidualWorkers = 32; ///< Blocks that carry the residual streams, 128 columns each.

    // ---------------------------------------------------------------------------------------------- memory
    /** @brief One counter per 128 bytes, so that no two events share a line of the L2. */
    struct alignas(128) Counter
    {
        std::uint32_t value;
    };
    /**
     * @brief Event counters and launch number of one kernel.
     * Two banks of counters alternate from launch to launch, the parity of the launch number selects one. A launch clears the bank of its successor when nobody needs it any more, so
     * every event starts at zero without a reset on the critical path.
     */
    struct Signals
    {
        static constexpr unsigned kEvents = 24;
        Counter arrivals[2][kEvents];
        Counter launches; ///< Number that tagOf() turns into the tag of the next launch. Cleared only together with everything else.
    };
    /** @brief A value that carries its own arrival: [tag of the launch | 32 bits]. A reader polls the value itself, which saves one trip. */
    using Packet = std::uint64_t;

    /** @return Nonzero tag of the launch that starts when @p finished launches are recorded. Its parity selects the bank of counters. */
    DSV4_FLOW_HD std::uint32_t tagOf(std::uint32_t finished) noexcept { return finished + 1u; }
    /**
     * @return The number to record when the launch with tag @p tag closes. Tags count up, and at one token per 5 ms they wrap after a few days.
     *         Zero is skipped, because it marks a packet that was never written; the parity still alternates.
     */
    DSV4_FLOW_HD std::uint32_t finishedAfter(std::uint32_t tag) noexcept { return tag == ~std::uint32_t{0} ? 1u : tag; }

    /** @brief Partial sums of the hyper-connection cut, see CUDADeepSeekV4FlowResidual.cuh. */
    struct ResidualPackets
    {
        static constexpr unsigned kMixers = 24;
        Packet partial[kMixers + 1][kThreads]; ///< Chains of every mixer, then those of the RMS of all streams.
        float collapsed[4096];                 ///< Hidden row before its normalization. Every reader normalizes it itself.
    };
    /** @brief Persistent memory of the pre-attention flow. */
    struct PreAttentionBank
    {
        static constexpr unsigned kShortlist = 1024, kFoldChannels = 512;
        Signals signals;
        ResidualPackets residual;
        Packet shortlist[kShortlist];         ///< Selected identifiers in ascending order.
        float folded[kFoldChannels];          ///< Fold of an interval of 128 positions, before its normalization.
        std::uint64_t discarded[kThreads];    ///< Results of rehearsals. Written by any block, read by none.
    };
    /** @brief Persistent memory of the post-attention flow. */
    struct PostAttentionBank
    {
        static constexpr unsigned kExperts = 256, kRoutes = 6, kTiles = kRoutes * 32, kTileColumns = 32;
        Signals signals;
        ResidualPackets residual;
        Packet logit[kExperts];
        Packet where[kRoutes][3][4];          ///< Addresses of Gate, Up and Down of the chosen experts.
        Packet order[2 * kRoutes];            ///< Per rank: place of its expert in the order they were found, and its weight.
        Packet gate[kTiles][kTileColumns];
        /** Hidden row as E4M3 codes for the shared expert. The program with phases borrows the activation bank of the routed experts for it. Here a routed
         *  expert may finish while a late block still reads the hidden row. */
        alignas(16) std::uint8_t hiddenCodes[4096];
        float hiddenFactors[32]; ///< Power of two of each 128 codes.
    };
    static_assert(sizeof(Signals) == 128 * (2 * Signals::kEvents + 1));

    // ---------------------------------------------------------------------------------------------- weights
    /**
     * @brief A matrix of exact FP8 weights: E4M3 codes [N][K] and the biased exponent of the factor of every block [N/128][K/128].
     * The checkpoint stores its attention projections like this. A BF16 file repeats every weight with twice the bytes. Products are formed in
     * FP32 from the exact value, so both sources give the same bits.
     */
    struct ExactMatrix
    {
        static constexpr unsigned kBlock = 128;
        const std::uint8_t *codes = nullptr, *exponents = nullptr;
    };
    /** @brief FP8 operands of the pre-attention flow. The compressors and the smaller index projections are BF16 in the checkpoint, too. */
    struct PreAttentionWeights
    {
        ExactMatrix queryA, rawKV, queryB, indexQuery, outputA, outputB;
    };

    /** @brief Neighbouring output columns. */
    struct ColumnRange
    {
        unsigned first = 0, count = 0;
    };
    /**
     * @return Columns of owner @p owner of @p owners. Shares differ by one column at most. Neighbours lie in the same blocks of FP8 weights, so an
     *         owner applies the factors of a block to its input once instead of once per column.
     */
    DSV4_FLOW_HD ColumnRange ownColumns(unsigned owner, unsigned owners, unsigned columns) noexcept
    {
        const unsigned first = owner * columns / owners;
        return {first, (owner + 1u) * columns / owners - first};
    }

    /**
     * @brief What one team of 128 threads projects, one entry per thread.
     * Weights travel in units of 4 KB: one column of 4096 FP8 weights, or half a column of BF16 weights.
     */
    struct TeamEntry
    {
        static constexpr unsigned kNone = ~0u;
        static constexpr unsigned kMaxUnits = 28, kMaxColumns = 20, kGroups = 4;
        unsigned column = kNone; ///< Column number @p at of the team: matrix | first unit << 4 | number in the matrix << 16.
        unsigned unit = kNone;   ///< Unit number @p at of the team: matrix | half << 4 | number in the matrix << 8.
        unsigned end = 0;        ///< Columns of the team up to and including group @p at.
        bool fits = false;       ///< The whole list keeps the limits above.

        /**
         * @param matrices Has count(), columns(m), isExact(m) and group(m). Matrices come in the order in which somebody waits for them. A group is
         *        reported as soon as its last column is done.
         */
        template <class Matrices>
        DSV4_FLOW_HD static TeamEntry of(const Matrices &matrices, unsigned owner, unsigned owners, unsigned at) noexcept
        {
            TeamEntry e;
            unsigned columns = 0, units = 0;
#if defined(__CUDACC__)
#pragma unroll 1 // It runs while the block waits anyway. Copies would only take room in the first 64 KB of the kernel, see CUDADeepSeekV4PreAttentionFlow.cuh.
#endif
            for (unsigned m = 0; m < matrices.count(); ++m)
            {
                const unsigned half = matrices.isExact(m) ? 0u : 1u; // one more bit of the unit number
                const ColumnRange own = ownColumns(owner, owners, matrices.columns(m));
                const unsigned c = at - columns, u = at - units; // huge when at lies before this matrix
                if (c < own.count) e.column = m | (units + (c << half)) << 4 | (own.first + c) << 16;
                if (u < own.count << half) e.unit = m | (u & half) << 4 | (own.first + (u >> half)) << 8;
                columns += own.count;
                units += own.count << half;
                if (matrices.group(m) <= at) e.end = columns;
            }
            e.fits = columns <= kMaxColumns && units <= kMaxUnits;
            return e;
        }
    };

    // ---------------------------------------------------------------------------------------------- blocks
    /**
     * @brief Number of a block in an order that goes round all SMs.
     * A cooperative launch deals its first blocks to eight SMs until these are full, and the rest round the others. Jobs of the same kind
     * have neighbouring numbers and should run on different SMs. This only decides who shares an SM, never a result.
     * @return A permutation of 0..grid-1 that keeps block zero.
     */
    DSV4_FLOW_HD unsigned logicalBlock(unsigned block, unsigned grid) noexcept
    {
        constexpr unsigned dense = 8u;
        const unsigned sms = grid / kResidents, packed = dense * kResidents;
        if (grid % kResidents || sms <= dense) return block;
        if (block < packed) return block / dense * sms + block % dense;
        return (block - packed) / (sms - dense) * sms + dense + (block - packed) % (sms - dense);
    }

    /**
     * @brief Block ranges of the pre-attention flow: early blocks, row stream, query stream, and one block for results of later kernels.
     * When they are done, the first blocks compute the attention and the last kOutputBlocks the low-rank output projection.
     */
    struct PreAttentionSchedule
    {
        static constexpr unsigned kOutputBlocks = 256; ///< Hold the first weights of the output projection while the attention runs.
        static constexpr unsigned kValueBlocks = 64;   ///< One per partition and slice of the values.
        static constexpr unsigned kRawBlocks = 16;     ///< Key blocks that begin with rows which need no shortlist.
        static constexpr unsigned kMinimumGrid = kOutputBlocks + 2u * kValueBlocks;
        static constexpr unsigned kRowColumns = 8;     ///< Normalized-row columns that one block holds before its input exists.
        static constexpr unsigned kGroups = 4;         ///< Output groups of one participant: half of the model.

        unsigned grid = 0, early = 0, row = 0, query = 0, attention = 0;
        bool shortlist = false;

        /** @param indexHeads Heads of the shortlist, zero without one. @param queryAColumns Rank of the query bottleneck. */
        DSV4_FLOW_HD static PreAttentionSchedule of(unsigned grid, unsigned indexHeads, unsigned queryAColumns) noexcept
        {
            PreAttentionSchedule s;
            s.grid = grid;
            s.shortlist = indexHeads != 0u;
            s.early = 1u + indexHeads > kResidualWorkers ? 1u + indexHeads : kResidualWorkers; // one index head per block beside block zero
            s.row = (queryAColumns + kRowColumns - 1u) / kRowColumns; // query A is held completely: no load is left when its input arrives
            const unsigned others = 1u + s.early + s.row;
            s.query = grid > others ? grid - others : 0u;
            s.attention = grid > kOutputBlocks ? grid - kOutputBlocks : 0u;
            return s;
        }
        /** @return Whether every job has a block of its own. @param queryHeads Local heads; each one is merged by two key blocks. */
        DSV4_FLOW_HD bool admits(unsigned queryHeads) const noexcept
        {
            return grid >= kMinimumGrid && query > kValueBlocks / 2u && queryHeads != 0u && 2u * queryHeads < keyBlocks();
        }
        /** @return Blocks of the attention that do not own a value partition. */
        DSV4_FLOW_HD unsigned keyBlocks() const noexcept { return attention - kValueBlocks; }
        /**
         * @return Blocks that hold query columns. The query stream refills its rings. Without a shortlist the early blocks hold one filling each,
         * except the one that finishes the raw row. With a shortlist they hold index keys instead: half of them update the residual streams
         * first, and columns that they load only afterwards would keep everybody waiting for the index query.
         */
        DSV4_FLOW_HD unsigned holders() const noexcept { return query + (shortlist ? 0u : early - 1u); }
        /** @return Number of early block @p b among the holders. Without a shortlist block one finishes the raw row and is missing there. */
        DSV4_FLOW_HD unsigned holder(unsigned b) const noexcept { return query + (b ? b - 1u : 0u); }
    };

    /** @return Whether a CUDA device can run the pre-attention flow with and without a shortlist. Layout, loader and admission ask the same question. */
    DSV4_FLOW_HD bool admitsDevice(int major, int minor, int multiprocessors) noexcept
    {
        const unsigned grid = multiprocessors > 0 ? kResidents * static_cast<unsigned>(multiprocessors) : 0u;
        return major == 9 && minor == 0 && PreAttentionSchedule::of(grid, 0u, 1024u).admits(32u) && PreAttentionSchedule::of(grid, 64u, 1024u).admits(32u);
    }

    /**
     * @brief Fixed blocks of the post-attention flow for 256 experts and six routes.
     * The first blocks have no half tile of the routed experts. Every other block computes Gate or Up of 32 columns of one expert.
     */
    struct PostAttentionSchedule
    {
        static constexpr unsigned kExperts = PostAttentionBank::kExperts, kRoutes = PostAttentionBank::kRoutes, kTiles = PostAttentionBank::kTiles;
        static constexpr unsigned kStripes = 256;    ///< Blocks that own sixteen output columns each.
        static constexpr unsigned kRowsPerRouter = 3, kRouters = (kExperts + kRowsPerRouter - 1u) / kRowsPerRouter;
        static constexpr unsigned kPackers = 4;
        // Single jobs. The first block only ranks: it looks all experts up while the residual streams are updated, and has every score in a
        // register as soon as it is sent. The others are residual workers first.
        static constexpr unsigned kRanker = 0, kSwiGLU = 1, kClerk = 2, kCoefficients = 3, kFirstPacker = 4;
        static constexpr unsigned kFirstWorker = 1, kFirstRouter = kFirstWorker + kResidualWorkers;
        static constexpr unsigned kFirstHalf = 12, kGrid = kFirstHalf + 2u * kTiles, kFirstStripe = kGrid - kStripes;
        static_assert(kFirstPacker + kPackers <= kFirstHalf && kFirstHalf <= kFirstRouter && kRanker < kFirstWorker);
        static_assert(kFirstRouter + kRouters <= kFirstStripe);

        /** @return Whether a device that keeps @p blocks blocks resident can run the flow. It never uses more than kGrid. */
        DSV4_FLOW_HD static bool admits(unsigned blocks) noexcept { return blocks >= kGrid; }
    };
}
#undef DSV4_FLOW_HD

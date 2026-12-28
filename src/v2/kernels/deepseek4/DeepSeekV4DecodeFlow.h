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
        float square[kThreads];                ///< Chains of the RMS of that row.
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
        float extraKept[64][6u * kThreads];   ///< Overflow KeptValues slot for a block's 4th value job when kMaxRows > 6.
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
     * The checkpoint stores its attention projections like this. A BF16 file repeats every weight with twice the bytes.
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

    /** Neighbouring FP8 weights that one block holds while their input row is still being computed: 16 columns with K = 4096, 64 with K = 1024. */
    inline constexpr unsigned kPanelBytes = 65536;

    /** @brief Neighbouring output columns. */
    struct ColumnRange
    {
        unsigned first = 0, count = 0;
    };
    /**
     * @return Columns of owner @p owner of @p owners. Shares differ by one column at most.
     */
    DSV4_FLOW_HD ColumnRange ownColumns(unsigned owner, unsigned owners, unsigned columns) noexcept
    {
        const unsigned first = owner * columns / owners;
        return {first, (owner + 1u) * columns / owners - first};
    }

    /**
     * @brief What one team of 128 threads projects of the matrices that exist as BF16 only, one entry per thread.
     * Weights travel in units of 4 KB, half a column of 4096.
     */
    struct TeamEntry
    {
        static constexpr unsigned kNone = ~0u;
        static constexpr unsigned kMaxUnits = 36, kMaxColumns = 18, kGroups = 3;
        unsigned column = kNone; ///< Column number @p at of the team: matrix | number in the matrix << 16. Its units are 2 at and 2 at + 1.
        unsigned unit = kNone;   ///< Unit number @p at of the team: matrix | half << 4 | number in the matrix << 8.
        unsigned end = 0;        ///< Columns of the team up to and including group @p at.
        bool fits = false;       ///< The whole list keeps the limits above.

        /**
         * @param matrices Has count(), columns(m) and group(m). Matrices come in the order in which somebody waits for them. A group is
         *        reported as soon as its last column is done.
         */
        template <class Matrices>
        DSV4_FLOW_HD static TeamEntry of(const Matrices &matrices, unsigned owner, unsigned owners, unsigned at) noexcept
        {
            TeamEntry e;
            unsigned columns = 0;
#if defined(__CUDACC__)
#pragma unroll 1 // It runs while the block waits anyway. Copies would only take room in the first 64 KB of the kernel, see CUDADeepSeekV4PreAttentionFlow.cuh.
#endif
            for (unsigned m = 0; m < matrices.count(); ++m)
            {
                const ColumnRange own = ownColumns(owner, owners, matrices.columns(m));
                const unsigned c = at - columns, u = at - 2u * columns; // huge when at lies before this matrix
                if (c < own.count) e.column = m | (own.first + c) << 16;
                if (u < 2u * own.count) e.unit = m | (u & 1u) << 4 | (own.first + (u >> 1)) << 8;
                columns += own.count;
                if (matrices.group(m) <= at) e.end = columns;
            }
            e.fits = columns <= kMaxColumns && 2u * columns <= kMaxUnits;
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
     * @brief Block ranges of the pre-attention flow: early blocks, one block for each panel of query A and of the raw row, and the holders of the query panels.
     * When they are done, the first blocks compute the attention and the last kOutputBlocks the low-rank output projection.
     */
    struct PreAttentionSchedule
    {
        static constexpr unsigned kOutputBlocks = 256; ///< One panel of the low-rank output projection each.
        static constexpr unsigned kValueBlocks = 64;   ///< One per partition and slice of the values.
        static constexpr unsigned kRawBlocks = 16;     ///< Key blocks that begin with rows which need no shortlist.
        static constexpr unsigned kMinimumGrid = kOutputBlocks + 2u * kValueBlocks;
        static constexpr unsigned kGroups = 4;         ///< Output groups of one participant: half of the model.
        // Panels: 1024 x 4096, 512 x 4096, 16384 x 1024, 8192 x 1024 and twice 4096 x 4096 FP8 weights.
        static constexpr unsigned kQueryAPanels = 64, kRawPanels = 32, kQueryPanels = 256, kIndexPanels = 128;
        static constexpr unsigned kRowBlocks = kQueryAPanels + kRawPanels;
        static_assert(kQueryPanels * kPanelBytes == 16384u * 1024u && kOutputBlocks * kPanelBytes == 4096u * 4096u);

        unsigned grid = 0, early = 0, query = 0, attention = 0;
        bool shortlist = false;

        /** @param indexHeads Heads of the shortlist, zero without one. */
        DSV4_FLOW_HD static PreAttentionSchedule of(unsigned grid, unsigned indexHeads) noexcept
        {
            PreAttentionSchedule s;
            s.grid = grid;
            s.shortlist = indexHeads != 0u;
            s.early = 1u + indexHeads > kResidualWorkers ? 1u + indexHeads : kResidualWorkers; // one index head per block beside block zero
            s.query = grid > s.early + kRowBlocks ? grid - s.early - kRowBlocks : 0u;
            s.attention = grid > kOutputBlocks ? grid - kOutputBlocks : 0u;
            return s;
        }
        /** @return Whether every job has a block of its own. @param queryHeads Local heads; each one is merged by two key blocks. */
        DSV4_FLOW_HD bool admits(unsigned queryHeads) const noexcept
        {
            return grid >= kMinimumGrid && query >= kIndexPanels && queryHeads != 0u && queryHeads <= kIndexPanels && 2u * queryHeads < keyBlocks() &&
                   firstJob() + kJobs <= grid - queryHeads;
        }
        /** @return Blocks of the attention that do not own a value partition. */
        DSV4_FLOW_HD unsigned keyBlocks() const noexcept { return attention - kValueBlocks; }
        /**
         * @brief Number of block @p b in the attention with a shortlist.
         * All key blocks with selected rows wait for block zero, which selects them. By its number, a value block shares the SM with it and rehearses its
         * products in just that time, which made the selection take twice as long. It changes places with the last key block, which has nothing to do then.
         * @return A permutation of the attention blocks that keeps block zero. Other blocks keep their numbers. See logicalBlock().
         */
        DSV4_FLOW_HD unsigned attentionBlock(unsigned b) const noexcept
        {
            const unsigned beside = grid / kResidents, idle = keyBlocks() - 1u;
            if (!shortlist || beside <= idle || beside >= attention) return b;
            return b == beside ? idle : b == idle ? beside : b;
        }
        /** @return Number of query panels: those of the index query first, then those of query B. */
        DSV4_FLOW_HD unsigned panels() const noexcept { return kQueryPanels + (shortlist ? kIndexPanels : 0u); }
        /**
         * @return Number of block @p b among the holders of query panels, counted from the end of the grid: output blocks have nothing else to do then, and
         * without a shortlist the attention blocks get no panel at all. Holder h owns the panels h, h + query, and so on.
         */
        DSV4_FLOW_HD unsigned holder(unsigned b) const noexcept { return grid - 1u - b; }
        /** @return First of the output blocks that do a single job beside the critical path. None of them finishes a query head. */
        DSV4_FLOW_HD unsigned firstJob() const noexcept { return attention > early + kRowBlocks ? attention : early + kRowBlocks; }
        static constexpr unsigned kFoldBlocks = 128, kJobs = 5u + kFoldBlocks;
        /**
         * Output blocks behind the single jobs. Without a shortlist nothing on the critical path reads the state of the compressors. These blocks project it
         * after query B, while they would wait for the merged heads. With a shortlist the row blocks do it at once, because the scores need the head weights.
         */
        static constexpr unsigned kStateBlocks = kOutputBlocks - kJobs;
        static_assert(kStateBlocks >= kRowBlocks); // The rings are sized for this many.
        /**
         * @return Row block that publishes the results for later kernels. Only meaningful without a shortlist. It is idle from query A on: only long contexts give the
         * last key blocks a tile. An output block would do this before its share of the low-rank row, and the whole grid would wait for that one block.
         */
        DSV4_FLOW_HD unsigned lateBlock() const noexcept { return (keyBlocks() < early + kRowBlocks ? keyBlocks() : early + kRowBlocks) - 1u; }
        /**
         * @return Columns of the output projection for block @p b. The attention blocks are idle while the low-rank row is formed and load a whole panel in that
         * time. The output blocks can only start to load when their share of that row is done, so they get half a panel or nothing.
         */
        DSV4_FLOW_HD ColumnRange outputColumns(unsigned b) const noexcept
        {
            constexpr unsigned columns = 4096, whole = 16, half = 8;
            const unsigned first = b < attention ? whole * b : whole * attention + half * (b - attention);
            return first < columns ? ColumnRange{first, b < attention ? whole : half} : ColumnRange{columns, 0u};
        }
    };

    /** @return Whether a CUDA device can run the pre-attention flow with and without a shortlist. Layout, loader and admission ask the same question. */
    DSV4_FLOW_HD bool admitsDevice(int major, int minor, int multiprocessors) noexcept
    {
        const unsigned grid = multiprocessors > 0 ? kResidents * static_cast<unsigned>(multiprocessors) : 0u;
        return major == 9 && minor == 0 && PreAttentionSchedule::of(grid, 0u).admits(32u) && PreAttentionSchedule::of(grid, 64u).admits(32u);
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

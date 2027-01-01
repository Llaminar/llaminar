/** @file CUDADeepSeekV4PreAttentionRowsFlow.cuh
 * @brief The pre-attention dataflow for the one to six rows of one grouped target forward, in one launch.
 *
 * A verifier row is an ordinary decode row at the next position. This kernel runs the jobs of CUDADeepSeekV4PreAttentionFlow.cuh for all rows
 * and keeps their products, chains and folds, so every row gets the bits of serial decode. The rows share the memory traffic: a block holds one
 * panel of weights and applies it to all rows before it loads the next one.
 *
 *   early blocks   raw rows, index heads and scores
 *   row blocks     one panel of query A or of the raw row each, then the matrices that exist as BF16 only
 *   holders        counted from the end of the grid: residual streams (32 blocks per row), panels of query B, query heads of one row
 *   attention      key and value blocks, row after row
 *   output         low-rank projection, then the output projection on every block
 *
 * Up to four rows share a product (CUDADeepSeekV4RowsPanel.cuh). With K = 4096 their rounded inputs are the same for 128 columns, so one block rounds them for
 * all holders of these columns (PreAttentionRowInputs). Every holder rounds another row at the same time and then multiplies all of them.
 *
 * Rows of one forward see each other. A row reads the raw keys of the rows before it from their projections, by the rule that serial decode has
 * for its own raw row, and the ring is written after the last reader of the launch. Compressor state is written by one block in row order.
 * Each row has a bank with counters, packets and a launch number of its own: launches of different width share the banks.
 *
 * The rows of a DSpark draft block are such a forward, too, with one difference: nothing is committed. Every row reads the whole committed
 * context in slot order and then all rows of the block (DeepSeekV4DSparkBlockAttention.h), and the ring stays as it is. See `Block`.
 *
 * The rows of a serving body belong to different requests. Each has its own position, and its state is that of its seat: raw window and carry in
 * a bank with a place for each seat, pool entries and index keys in the pages of the session. With drafts a request has several consecutive rows,
 * and as many as every other one: they see each other like the rows of one forward. No row sees those of another request. See `Seats`.
 * Included after CUDADeepSeekV4PreAttentionFlow.cuh.
 */
#pragma once
#include "CUDADeepSeekV4PreAttentionFlow.cuh"
#include "CUDADeepSeekV4RowsPanel.cuh"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"

namespace llaminar2::deepseek4::cuda
{
    /** @brief Addresses in which the rows of a forward differ. Everything else comes from the arguments of the first row. */
    struct PreAttentionRow
    {
        const float *prior, *routed; ///< Output of the preceding FFN and its second addend. Without a preceding block both are null.
        float *streams, *mixes, *normalized, *post, *comb;
        const std::int32_t *position;
        float *normal[7];            ///< Projections of the normalized row, in the order of DecodeIngressArgs::normalized.
        float *query, *indexQuery;   ///< Projections of query A.
        const float *compressorKV, *compressorScore, *indexerKV, *indexerScore, *indexWeights;
        float *partial, *attention, *low, *output, *scores;
        std::int32_t *selected;
        PeerPushBinding priorSum, outputSum;
    };
    struct PreAttentionRowTable
    {
        PreAttentionRow row[decode_flow::PreAttentionRowsSchedule::kMaxRows];
        decode_flow::PreAttentionRowArrivals *inputs; ///< One per row (9.7 KB/row, SerialGraphFamily).
        decode_flow::PreAttentionRowScratch *scratch; ///< One per row (~1.02 MB/row incl. extraKept, ParticipantExecution).
        PreAttentionSeats seats;                      ///< Of a serving body only.
        unsigned width = 1;                           ///< Of a serving body: rows of each request, one behind the other.
    };
    /** @brief Pointer-backed row table for 9..40 wide decode / batched draft rows. */
    struct PreAttentionWideRowTable
    {
        const PreAttentionRow *row;                   ///< Device array of `rows` entries (up to 40).
        decode_flow::PreAttentionRowArrivals *inputs; ///< One per row (9.7 KB/row, SerialGraphFamily).
        decode_flow::PreAttentionRowScratch *scratch; ///< One per row (~1.02 MB/row incl. extraKept, ParticipantExecution).
        PreAttentionSeats seats;                      ///< Of a serving body or batched draft block.
        unsigned width = 1;                           ///< Rows of each request when reqFirst/reqWidth are null.
        const std::uint8_t *reqFirst = nullptr;       ///< Optional per-row first index of its request (null = uniform width).
        const std::uint8_t *reqWidth = nullptr;       ///< Optional per-row width of its request (null = uniform width).
    };
    inline constexpr unsigned kPreAttentionWideMaxRows = decode_flow::kMaxDraftBodyRows;
    namespace pre_attention_flow
    {
        /** @return Whether a grid with the schedule @p roles computes @p rows rows with these operands. See admitsOperands() for who tests it. */
        template <bool Selected, bool Wide = false>
        __host__ __device__ __forceinline__ bool admitsRows(const DecodeIngressArgs &args, const ResidentSparseDecode &sparse, const DecodeOutputArgs &after,
                                                            const decode_flow::PreAttentionSchedule &roles, unsigned rows)
        {
            using Schedule = decode_flow::PreAttentionSchedule;
            constexpr unsigned limit = Wide ? kPreAttentionWideMaxRows : decode_flow::PreAttentionRowsSchedule::kMaxRows;
            const unsigned heads = unsigned(sparse.attention.heads), largest = heads > decode_flow::kResidualWorkers ? heads : decode_flow::kResidualWorkers;
            return !(!rows || rows > limit || !roles.admits(heads) || roles.query < largest ||
                after.a.groups != int(Schedule::kGroups) || after.a.rank != 1024 || after.columns != 4096 ||
                args.normalized.projections[0].columns != 1024 || args.normalized.projections[1].columns != 512 || args.bottleneck.count != (Selected ? 2u : 1u) ||
                args.bottleneck.projections[0].columns != 16384 || (Selected && args.bottleneck.projections[1].columns != 8192));
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
namespace llaminar2::deepseek4::cuda::pre_attention_rows
{
    using namespace pre_attention_flow;
    using RowInputs = decode_flow::PreAttentionRowInputs;
    using RowArrivals = decode_flow::PreAttentionRowArrivals;
    using RowScratch = decode_flow::PreAttentionRowScratch;
    constexpr unsigned kMaxRows = decode_flow::PreAttentionRowsSchedule::kMaxRows;
    constexpr unsigned kWideMaxRows = kPreAttentionWideMaxRows;
    constexpr unsigned Carry = EventCount, Opened = EventCount + 1u, Normalized = EventCount + 2u;
    static_assert(Normalized < flow::Signals::kEvents);

    /**
     * @brief Numbers that every thread of a block needs again and again, behind the slab of the block. The attention needs every register for
     * itself, so nothing here is kept in one: parked() loads a word anew at every use.
     */
    template <bool Wide = false>
    struct Frame
    {
        static constexpr unsigned kCap = Wide ? kWideMaxRows : kMaxRows;
        unsigned tags[kCap]; ///< Launch number of every bank.
        float inverse[kCap]; ///< Row blocks: factors that normalize the hidden rows.
        unsigned block, start;   ///< Number of this block; position of the first row.
        unsigned scoring;        ///< Whether any row scores its pool.
        unsigned grid;           ///< Number of blocks. Every block range is computed from it.
        unsigned row;            ///< Row that the attention works on.
        unsigned wave, waves;    ///< Wave of ten key tiles per partition, and their number.
        unsigned dealt;          ///< Number of the next key job, modulo the attention blocks. They go round without a gap between rows.
        unsigned values;         ///< Number of the first value job, counted alike.
        unsigned kept;           ///< Value jobs of this block before the current one.
        unsigned seat[kCap], position[kCap]; ///< Of every row of a serving body.
        std::uint8_t reqFirst[kCap], reqWidth[kCap]; ///< Per-row request span when Wide uses heterogeneous widths.
    };
    __device__ __forceinline__ unsigned parked(const unsigned &word)
    {
        unsigned v;
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&word))) : "memory");
        return v;
    }
    __device__ __forceinline__ std::uint64_t preNowNs()
    {
        std::uint64_t t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        return t;
    }

    /** @brief What a value task carries from wave to wave. A block has at most three of them, so they wait in shared memory. */
    struct KeptValues
    {
        float value[6][256];
        __device__ __forceinline__ void load(float &m, float &l, float (&o)[4]) const
        {
            m = value[0][threadIdx.x];
            l = value[1][threadIdx.x];
#pragma unroll
            for (int k = 0; k < 4; ++k) o[k] = value[2 + k][threadIdx.x];
        }
        __device__ __forceinline__ void store(float m, float l, const float (&o)[4])
        {
            value[0][threadIdx.x] = m;
            value[1][threadIdx.x] = l;
#pragma unroll
            for (int k = 0; k < 4; ++k) value[2 + k][threadIdx.x] = o[k];
        }
    };
    constexpr unsigned kKept = 3, kKeptAt = sizeof(ValueBank);
    static_assert(kKeptAt + kKept * sizeof(KeptValues) + 64u <= decode_flow::kSharedBytes); // The last 64 bytes hold the slots of a key tile.
    static_assert(kMaxRows * kValueBlocks <= (kKept + 1u) * (Schedule::kMinimumGrid - kOutputBlocks)); // A block's 4th value job spills to RowScratch::extraKept.
    static_assert(sizeof(KeptValues) == sizeof(decode_flow::PreAttentionRowScratch::extraKept[0]) && kValueBlocks == 64u);

    /** @brief The rows of this launch, their banks and their launch numbers. */
    template <bool Wide = false>
    struct Forward
    {
        static constexpr unsigned kCap = Wide ? kWideMaxRows : kMaxRows;
        using Table = std::conditional_t<Wide, PreAttentionWideRowTable, PreAttentionRowTable>;
        const Table &table;
        Bank *banks;
        const Frame<Wide> &frame;
        unsigned rows;
        __device__ __forceinline__ const PreAttentionRow &operator[](unsigned r) const { return table.row[r]; }
        __device__ __forceinline__ unsigned tag(unsigned r) const { return parked(frame.tags[r]); }
        __device__ __forceinline__ flow::Phase phase(unsigned r) const { return {banks[r].signals, tag(r)}; }
        /** @brief Events that a block reports once for all rows: QueryA, RawState, QueryB, IndexQuery and LowRank. */
        __device__ __forceinline__ flow::Phase common() const { return phase(0); }
    };

    /** @return Raw window of the request of row @p r. */
    template <bool Wide>
    __device__ __forceinline__ std::uint8_t *ringOf(const Forward<Wide> &all, int window, unsigned r)
    {
        return all.table.seats.ring + std::size_t(parked(all.frame.seat[r])) * unsigned(window) * 584u;
    }

    // ---------------------------------------------------------------------------------------------- arguments of one row
    __device__ __forceinline__ HCWriteArgs writeOf(const DecodeIngressArgs &a, const PreAttentionRow &r)
    {
        HCWriteArgs w = a.priorFFN.write;
        w.block = r.prior;
        w.post = r.post;
        w.comb = r.comb;
        w.trunk = w.output = r.streams;
        return w;
    }
    __device__ __forceinline__ HCReadArgs readOf(const DecodeIngressArgs &a, const PreAttentionRow &r)
    {
        HCReadArgs h = a.read;
        h.trunk = r.streams;
        h.mixes = r.mixes;
        h.output = r.normalized;
        h.post = r.post;
        h.comb = r.comb;
        return h;
    }
    __device__ __forceinline__ HeadNormRopeArgs headOf(const HeadNormRopeArgs &a, const PreAttentionRow &r, float *data)
    {
        HeadNormRopeArgs h = a;
        h.positions = r.position;
        h.data = data;
        return h;
    }
    __device__ __forceinline__ SparseAttentionArgs attentionOf(const SparseAttentionArgs &a, const PreAttentionRow &r)
    {
        SparseAttentionArgs s = a;
        s.positions = r.position;
        s.query = r.query;
        s.chunkKV = r.normal[1];
        s.selected = r.selected;
        s.output = r.attention;
        s.partial = r.partial;
        return s;
    }
    __device__ __forceinline__ IndexerTopKArgs indexerOf(const IndexerTopKArgs &a, const PreAttentionRow &r)
    {
        IndexerTopKArgs i = a;
        i.positions = r.position;
        i.query = r.indexQuery;
        i.weights = r.indexWeights;
        i.scores = r.scores;
        i.selected = r.selected;
        return i;
    }
    __device__ __forceinline__ IngressCompactStateBinding stateOf(const IngressCompactStateBinding &a, const PreAttentionRow &r, const float *kv, const float *score)
    {
        IngressCompactStateBinding s = a;
        s.pool.positions = r.position;
        s.pool.kv = kv;
        s.pool.score = score;
        return s;
    }

    /**
     * @brief stateOf() for a row of a serving body: the carry of its seat, and the page of the entry to which its position belongs.
     * @details The functions that publish an entry add its number to the pool. So the pool begins that many entries in front of the place in the page.
     */
    __device__ __forceinline__ IngressCompactStateBinding seatStateOf(const IngressCompactStateBinding &a, const PreAttentionRow &r, const float *kv, const float *score,
                                                                      const PreAttentionSeats::Compressor &from, unsigned seat, unsigned position)
    {
        IngressCompactStateBinding s = stateOf(a, r, kv, score);
        const std::size_t cells = std::size_t(seat) * unsigned(a.pool.geometry.stateRows()) * unsigned(a.pool.geometry.projectionWidth());
        const unsigned entry = position / unsigned(a.pool.geometry.ratio);
        s.stateKV = from.kv + cells;
        s.stateScore = from.score + cells;
        s.pool.stateKV = s.stateKV;
        s.pool.stateScore = s.stateScore;
        if (!from.entries.readable(seat, entry)) cuda_detail::invalidDeviceState();
        s.pool.pool = from.entries.at(seat, entry) - std::size_t(entry) * from.entries.entry_bytes;
        return s;
    }

    /** @brief Where a fold finds the carry and leaves its entry, if all rows share one state: exactly where the binding says. */
    struct SharedHome
    {
        __device__ __forceinline__ unsigned skip(const CompressorGeometry &) const { return 0u; }
        __device__ __forceinline__ std::uint8_t *pool(std::uint8_t *shared, unsigned) const { return shared; }
    };
    /**
     * @brief The same for the request of one row. The binding then names the banks of all seats.
     * @details The fold has no register free for addresses of its own. So the bases stay launch constants, and the seat is loaded anew at every use.
     */
    template <bool Wide>
    struct SeatHome
    {
        const Forward<Wide> &all;
        const PreAttentionSeats::Compressor &from;
        unsigned row;
        __device__ __forceinline__ unsigned skip(const CompressorGeometry &g) const
        {
            return parked(all.frame.seat[row]) * unsigned(g.stateRows()) * unsigned(g.projectionWidth());
        }
        __device__ __forceinline__ std::uint8_t *pool(std::uint8_t *, unsigned entry) const
        {
            const unsigned seat = parked(all.frame.seat[row]);
            if (!from.entries.readable(seat, entry)) cuda_detail::invalidDeviceState();
            return from.entries.at(seat, entry) - std::size_t(entry) * from.entries.entry_bytes; // The entry number is added again.
        }
    };
    /** @brief stateOf() with the banks of all seats, for SeatHome. */
    __device__ __forceinline__ IngressCompactStateBinding seatBanksOf(const IngressCompactStateBinding &a, const PreAttentionRow &r, const float *kv, const float *score,
                                                                      const PreAttentionSeats::Compressor &from)
    {
        IngressCompactStateBinding s = stateOf(a, r, kv, score);
        s.pool.stateKV = s.stateKV = from.kv;
        s.pool.stateScore = s.stateScore = from.score;
        return s;
    }

    /**
     * @brief Publish the ratio-4 pool entries that the rows of this forward complete.
     * @details The rows from a completed entry on wait for it. Its fold therefore takes the rows of this forward from their projections and only older ones from
     * the carried state, which carryRow() replaces after the last fold.
     * @param of State binding of a row. @param await Waits for the projections of a row. @param ready Reports the entry that a row has completed.
     * @param rehearse Run one fold without a result until the projections are there, so that the code is loaded when the rows begin to wait.
     * @param elsewhere Place for the entry of the rehearsal. @param home See SharedHome.
     */
    template <int Dim, CompressedStream Kind, IndexerStorage Storage, class Of, class Completes, class Await, class Ready, class Home = SharedHome>
    __device__ __forceinline__ void foldRows(unsigned rows, int start, const Of &of, const Completes &completes, const Await &await, const Ready &ready,
                                             bool rehearse, void *elsewhere, cuda_detail::CompressorIntervalScratch &bank, const Home &home = {})
    {
        bool rehearsal = flow::again(rehearse) != 0u;
#pragma unroll 1
        for (unsigned r = 0; r < rows;)
        {
            if (!completes(r)) { ++r; continue; }
            if (!rehearsal)
#pragma unroll 1
                for (unsigned j = 0; j <= r; ++j) await(j);
            const int position = start + int(r);
            auto a = fixedState<4, Dim, Kind, Storage>(of(r)).pool;
            const int d = a.geometry.headDim, width = a.geometry.projectionWidth();
            if (position / 4 >= a.geometry.poolRows) cuda_detail::invalidDeviceState();
            __syncthreads();
            const float sq = foldHistory(position, d, [&](int p, int channel, float &score, float &kv) {
                if (p >= start)
                {
                    const auto from = of(unsigned(p - start)).pool;
                    score = from.score[channel] + a.ape[std::size_t(p % 4) * width + channel];
                    kv = from.kv[channel];
                }
                else
                {
                    const std::size_t at = home.skip(a.geometry) + std::size_t(p < 0 ? 0 : p % 8) * width + channel;
                    score = a.stateScore[at];
                    kv = a.stateKV[at];
                }
            }, bank.vec);
            a.pool = rehearsal ? static_cast<std::uint8_t *>(elsewhere) : home.pool(a.pool, unsigned(position) / 4u);
            cuda_detail::finishCompletedCompressorInterval(a, rehearsal ? 0 : position / 4, sq, bank);
            __syncthreads();
            if (rehearsal) rehearsal = false;
            else ready(r++);
        }
    }
    /** @brief Replace the carried state of eight positions before row @p r. Every row of a forward has a slot of its own, so the rows need no order among each other. */
    template <int Dim, CompressedStream Kind, IndexerStorage Storage, class Of, class Await>
    __device__ __forceinline__ void carryRow(unsigned r, int start, const Of &of, const Await &await)
    {
        static_assert(kMaxRows <= 8u);
        const auto state = fixedState<4, Dim, Kind, Storage>(of(r));
        if ((start + int(r)) / 4 >= state.pool.geometry.poolRows) cuda_detail::invalidDeviceState();
        await(r);
        cuda_detail::writeCompressorCurrentCarry(state.pool, state.stateKV, state.stateScore, start + int(r));
    }
    /** @brief Commit the ratio-4 state of all rows like commitRow() row after row, but publish the pool entries first. The parameters are those of foldRows(). */
    template <int Dim, CompressedStream Kind, IndexerStorage Storage, class Of, class Completes, class Await, class Ready>
    __device__ __forceinline__ void commitRows(unsigned rows, int start, const Of &of, const Completes &completes, const Await &await, const Ready &ready,
                                               void *elsewhere, cuda_detail::CompressorIntervalScratch &bank)
    {
        foldRows<Dim, Kind, Storage>(rows, start, of, completes, await, ready, true, elsewhere, bank);
#pragma unroll 1
        for (unsigned r = 0; r < rows; ++r) carryRow<Dim, Kind, Storage>(r, start, of, await);
        __syncthreads();
    }

    /**
     * @brief foldRows() for a serving body: the rows of each request are a forward of its own.
     * @param at Position of a row. @param banks Its seatBanksOf(). @param from What they are banks of.
     */
    template <bool Wide>
    __device__ __forceinline__ unsigned rowWidthOf(const Forward<Wide> &all, unsigned r)
    {
        if constexpr (Wide) return all.table.reqWidth ? unsigned(all.frame.reqWidth[r]) : all.table.width;
        else return all.table.width;
    }

    template <int Dim, CompressedStream Kind, IndexerStorage Storage, bool Wide, class At, class Banks, class Completes, class Await, class Ready>
    __device__ __forceinline__ void foldSeatsStrided(const Forward<Wide> &all, const PreAttentionSeats::Compressor &from, const At &at, const Banks &banks, const Completes &completes, const Await &await, const Ready &ready,
                                                     cuda_detail::CompressorIntervalScratch &bank, unsigned lane, unsigned stride)
    {
        unsigned seatIdx = 0u;
#pragma unroll 1
        for (unsigned first = 0; first < all.rows;)
        {
            const unsigned w = rowWidthOf(all, first);
            if (seatIdx % stride == lane)
                foldRows<Dim, Kind, Storage>(w, int(at(first)), [&](unsigned r) { return banks(first + r); }, [&](unsigned r) { return completes(first + r); },
                                             [&](unsigned r) { await(first + r); }, [&](unsigned r) { ready(first + r); }, false, nullptr, bank, SeatHome<Wide>{all, from, first});
            first += w;
            ++seatIdx;
        }
    }
    template <int Dim, CompressedStream Kind, IndexerStorage Storage, bool Wide, class At, class Banks, class Of, class Completes, class Await, class Ready>
    __device__ __forceinline__ void commitSeatsStrided(const Forward<Wide> &all, const PreAttentionSeats::Compressor &from, const At &at, const Banks &banks, const Of &of, const Completes &completes, const Await &await, const Ready &ready,
                                                       cuda_detail::CompressorIntervalScratch &bank, unsigned lane, unsigned stride)
    {
        unsigned seatIdx = 0u;
#pragma unroll 1
        for (unsigned first = 0; first < all.rows;)
        {
            const unsigned w = rowWidthOf(all, first);
            if (seatIdx % stride == lane)
            {
                foldRows<Dim, Kind, Storage>(w, int(at(first)), [&](unsigned r) { return banks(first + r); }, [&](unsigned r) { return completes(first + r); },
                                             [&](unsigned r) { await(first + r); }, [&](unsigned r) { ready(first + r); }, false, nullptr, bank, SeatHome<Wide>{all, from, first});
#pragma unroll 1
                for (unsigned j = 0; j < w; ++j)
                    carryRow<Dim, Kind, Storage>(0u, int(at(first + j)), [&](unsigned) { return of(first + j); }, [&](unsigned) { await(first + j); });
            }
            first += w;
            ++seatIdx;
        }
        __syncthreads();
    }
    template <int Dim, CompressedStream Kind, IndexerStorage Storage, bool Wide, class At, class Banks, class Completes, class Await, class Ready>
    __device__ __forceinline__ void foldSeats(const Forward<Wide> &all, const PreAttentionSeats::Compressor &from, const At &at, const Banks &banks, const Completes &completes, const Await &await, const Ready &ready,
                                              cuda_detail::CompressorIntervalScratch &bank)
    {
        foldSeatsStrided<Dim, Kind, Storage>(all, from, at, banks, completes, await, ready, bank, 0u, 1u);
    }
    /** @brief commitRows() for rows of different requests. @param of seatStateOf() of a row. */
    template <int Dim, CompressedStream Kind, IndexerStorage Storage, bool Wide, class At, class Banks, class Of, class Completes, class Await, class Ready>
    __device__ __forceinline__ void commitSeats(const Forward<Wide> &all, const PreAttentionSeats::Compressor &from, const At &at, const Banks &banks, const Of &of, const Completes &completes, const Await &await, const Ready &ready,
                                                cuda_detail::CompressorIntervalScratch &bank)
    {
        foldSeats<Dim, Kind, Storage>(all, from, at, banks, completes, await, ready, bank);
#pragma unroll 1
        for (unsigned r = 0; r < all.rows; ++r) carryRow<Dim, Kind, Storage>(0u, int(at(r)), [&](unsigned) { return of(r); }, [&](unsigned) { await(r); });
        __syncthreads();
    }

    // ---------------------------------------------------------------------------------------------- projections
    using RowsSchedule = decode_flow::PreAttentionRowsSchedule;
    /** @brief Round the row in @p v for all holders of the 128 columns @p block and publish it. @param inverse Travels with it. */
    __device__ __forceinline__ void publishInputs(float (&v)[16], unsigned exponent, float inverse, RowArrivals &to, RowScratch &scratch, unsigned block, unsigned tag, Panel &s)
    {
        const float scale = held_panel::round<4096>(v, exponent, s, [&](uint4 first, uint4 second) {
            rows_panel::storeWide(first, second, scratch.limbs[block]);
        });
        __syncthreads();
        if (!threadIdx.x)
        {
            to.arrival[block].inverse = inverse;
            const auto packet = (static_cast<unsigned long long>(tag) << 32) | __float_as_uint(scale);
            asm volatile("st.release.gpu.u64 [%0],%1;" :: "l"(&to.arrival[block].scale), "l"(packet) : "memory");
        }
    }
    /** @brief Round the normalized hidden row; when splitForState is true also publish pre-split 2-limb BF16 into contiguous splitScratch.limbs[splitSlot..+1]. */
    __device__ __forceinline__ void publishHiddenInputs(const HCReadArgs &read, const residual::Packets &packets, unsigned exponent, RowArrivals &to, RowScratch &scratch, unsigned block,
                                                        unsigned tag, Panel &s, bool splitForState = false, RowScratch *splitScratch = nullptr, unsigned splitSlot = RowInputs::kOutputB)
    {
        const unsigned t = threadIdx.x;
        const float chain = packets.square[t];
        float v[16];
        float inverse;
        {
            float gain[16];
            held_panel::loadInputs(read.gain, gain);
            held_panel::loadInputs(packets.collapsed, v);
            inverse = residual::inverseRMS(read, chain, s.sum);
#pragma unroll
            for (unsigned i = 0; i < 16; ++i) v[i] = v[i] * inverse * gain[i];
        }
        if (splitForState)
        {
            uint2 *const dst = reinterpret_cast<uint2 *>((splitScratch ? splitScratch : &scratch)->limbs[splitSlot]);
#pragma unroll
            for (unsigned i = 0u; i < 8u; ++i)
            {
                unsigned h0, h1;
                held::split2BF16Pair(v[2u * i], v[2u * i + 1u], h0, h1);
                dst[t * 8u + i] = make_uint2(h0, h1);
            }
        }
        publishInputs(v, exponent, inverse, to, scratch, block, tag, s);
    }
    /** @brief Pre-split 2-limb BF16 normalized row into contiguous splitScratch.limbs[splitSlot..+1] on an early state block (0 us QA overhead!). */
    __device__ __forceinline__ void publishPreSplitStateRow(const HCReadArgs &read, const residual::Packets &packets, RowArrivals &to, RowScratch &splitScratch, unsigned splitSlot,
                                                            unsigned tag, float (&sumScratch)[256])
    {
        const unsigned t = threadIdx.x;
        const float chain = packets.square[t];
        float v[16];
        {
            float gain[16];
            held_panel::loadInputs(read.gain, gain);
            held_panel::loadInputs(packets.collapsed, v);
            const float inverse = residual::inverseRMS(read, chain, sumScratch);
#pragma unroll
            for (unsigned i = 0; i < 16; ++i) v[i] = v[i] * inverse * gain[i];
        }
        uint2 *const dst = reinterpret_cast<uint2 *>(splitScratch.limbs[splitSlot]);
#pragma unroll
        for (unsigned i = 0u; i < 8u; ++i)
        {
            unsigned h0, h1;
            held::split2BF16Pair(v[2u * i], v[2u * i + 1u], h0, h1);
            dst[t * 8u + i] = make_uint2(h0, h1);
        }
        __syncthreads();
        if (!t)
        {
            const auto packet = static_cast<unsigned long long>(tag ^ 0x80000000u) << 32;
            asm volatile("st.release.gpu.u64 [%0],%1;" :: "l"(&to.arrival[RowInputs::kOutputB].scale), "l"(packet) : "memory");
        }
    }
    /** @brief Wait in one thread for the pre-split 2-limb BF16 normalized row of row @p r. */
    template <bool Wide>
    __device__ __forceinline__ void awaitPreSplitState(const Forward<Wide> &all, unsigned r)
    {
        const auto &from = all.table.inputs[r].arrival[RowInputs::kOutputB];
        const unsigned wanted = all.tag(r) ^ 0x80000000u;
        unsigned long long packet;
        for (unsigned polls = 0;; ++polls)
        {
            asm volatile("ld.acquire.gpu.u64 %0,[%1];" : "=l"(packet) : "l"(&from.scale) : "memory");
            if (static_cast<unsigned>(packet >> 32) == wanted) break;
            if (polls > flow::kPollLimit) __trap();
        }
    }
    /** @brief Round one stored row of 4096 values. */
    __device__ __forceinline__ void publishStoredInputs(const float *row, unsigned exponent, RowArrivals &to, RowScratch &scratch, unsigned block, unsigned tag, Panel &s)
    {
        float v[16];
        held_panel::loadInputs(row, v);
        publishInputs(v, exponent, 0.f, to, scratch, block, tag, s);
    }
    /** @brief Wait in one thread for the inputs of row @p r for the 128 columns @p block. @param scale If given, receives their power of two (bits). */
    template <bool Wide>
    __device__ __forceinline__ const RowInputs::Arrival &awaitArrival(const Forward<Wide> &all, unsigned r, unsigned block, unsigned *scale = nullptr)
    {
        const auto &from = all.table.inputs[r].arrival[block];
        const unsigned tag = all.tag(r);
        unsigned long long packet;
        for (unsigned polls = 0;; ++polls)
        {
            asm volatile("ld.acquire.gpu.u64 %0,[%1];" : "=l"(packet) : "l"(&from.scale) : "memory");
            if (static_cast<unsigned>(packet >> 32) == tag) break;
            if (polls > flow::kPollLimit) __trap();
        }
        if (scale) *scale = static_cast<unsigned>(packet);
        return from;
    }
    /**
     * @brief Multiply the panel that this block holds with all rows.
     * @param block The 128 columns of PreAttentionRowInputs to which the panel belongs.
     * @param arrived arrived(row, arrival) runs in one thread. @param publish publish(row, column, y): see rows_panel::projectWide().
     */
    template <bool Wide, class Arrived, class Publish>
    __device__ __forceinline__ void projectRows(const Forward<Wide> &all, unsigned block, const Arrived &arrived, const Publish &publish, Panel &s)
    {
        // Behind the powers of two. Read anew for every pass, or the address stays in registers over the product.
        constexpr unsigned kBlock = Forward<Wide>::kCap;
        static_assert(kBlock < sizeof(s.peak) / sizeof(s.peak[0]) && kWideMaxRows * sizeof(RowScratch) < 0x80000000u);
        if (threadIdx.x == kBlock) s.peak[kBlock] = block;
        if (const unsigned r = threadIdx.x; r < all.rows)
        {
            const auto &from = awaitArrival(all, r, block, &s.peak[r]);
            arrived(r, from);
        }
        held::awaitAllBut<0>();
        __syncthreads();
        rows_panel::projectWide<Wide>(all.rows, [&](unsigned r, unsigned at) {
            // One base for all threads and an offset of 32 bits: at the tightest place of the product no thread has two registers for an address.
            const unsigned offset = r * unsigned(sizeof(RowScratch)) + unsigned(offsetof(RowScratch, limbs)) + parked(s.peak[kBlock]) * RowInputs::kBytes + at;
            return reinterpret_cast<const std::uint8_t *>(all.table.scratch) + std::size_t(offset);
        }, [&](unsigned r) { return __uint_as_float(parked(s.peak[r])); }, publish, s);
    }
    /**
     * @brief projectTeams() for several rows: all rows use the held columns before their units are loaded anew.
     *
     * The two lists of columns stay, but all 256 threads work on both: thread t owns one chain of 4096 / 256 steps, so the inputs of three rows fit into registers.
     * One ldmatrix gives a thread eight steps of its chain. Loading them one by one for every row took most of the time.
     * @param hidden hidden(row) is the collapsed row, inverse(row) its factor; both are multiplied as in held::readTeamInput().
     * @param publish publish(row, matrix | number << 16, sum). @param done done(row, group) behind the last fold of a group.
     */
    template <unsigned Groups, unsigned KRows, unsigned KPart, class Matrices, class PackedA, class Publish, class Done>
    __device__ __forceinline__ void projectTeamsRows(const Matrices &all, held::TeamScratch &s, unsigned rows, const PackedA &packedA,
                                                     const Publish &publish, const Done &done)
    {
        (void)KRows;
        (void)KPart;
        held::projectTeamsTCPreSplit<Groups>(all, s, rows, packedA, publish, done);
    }

    // ---------------------------------------------------------------------------------------------- keys of this forward
    /** Where the row of a key is: a pool entry (>= 0), a ring slot (~slot), nowhere, or the projection of row j of this forward. */
    constexpr int kDead = INT_MIN, kForward = INT_MIN + 1;
    __device__ __forceinline__ bool ofForward(int id) { return unsigned(id - kForward) < kWideMaxRows; }
    /** @param r Row that reads (or block width when Block && !Seats). @param before Rows of its request in front of it (or first row of its block when Block). @param position Its position. */
    template <bool Selected, bool Block, bool Wide = false>
    __device__ __forceinline__ void fetchRowSlots(const sparse::StripPlan &strip, unsigned r, unsigned before, int position, int first, int count, const flow::Packet *shortlist, unsigned tag, int *slots)
    {
        const int t = Wide ? int(flow::again(threadIdx.x)) : int(threadIdx.x), index = first + t;
        if (t < count)
        {
            int slot = kDead;
            if constexpr (Block)
            {
                const int context = strip.live - int(r); // Here r is the block width, before is the first row of this block.
                if (index < strip.live) slot = index < context ? ~index : kForward + int(before) + (index - context);
            }
            else if (index < strip.raw)
            {
                const int back = strip.raw - 1 - index; // Distance from the row that reads.
                slot = back <= int(before) ? kForward + (int(r) - back) : ~((position - back) & 127);
            }
            else if (index < strip.live)
            {
                slot = index - strip.raw;
                if constexpr (Selected)
                {
                    slot = int(flow::collectWord(shortlist + slot, tag));
                    if (slot < 0 || slot >= (position + 1) / 4) cuda_detail::invalidDeviceState();
                }
            }
            slots[t] = slot;
        }
        __syncthreads();
    }
    /** @param r Row that reads. */
    template <bool Seats, bool Block = false, bool Wide = false> __device__ __forceinline__ const std::uint8_t *entryOf(const SparseAttentionArgs &a, const Forward<Wide> &all, unsigned r, int id)
    {
        if constexpr (Seats)
        {
            if constexpr (!Block)
                if (id >= 0) return all.table.seats.attention.entries.at(parked(all.frame.seat[r]), unsigned(id));
            const auto *const ring = ringOf(all, a.window, r);
            return id == kDead || ofForward(id) ? ring : ring + static_cast<std::size_t>(~id) * 584;
        }
        if constexpr (Block)
        {
            const auto *const ring = all.table.seats.ring ? ringOf(all, a.window, 0u) : a.rawRing;
            return id == kDead || ofForward(id) ? ring : ring + static_cast<std::size_t>(~id) * 584;
        }
        if (id == kDead || ofForward(id)) return a.rawRing; // Read and discarded.
        return id < 0 ? a.rawRing + static_cast<std::size_t>(~id) * 584 : a.pool + static_cast<std::size_t>(id) * 584;
    }
    __device__ __forceinline__ unsigned exactPair(const float *row, int channel)
    {
        return unsigned(cuda_detail::exactKeyBF16(row[channel], true)) | (unsigned(cuda_detail::exactKeyBF16(row[channel + 1], true)) << 16);
    }
    /** @brief stageKeyRows() with the rows of this forward. */
    template <bool Seats, bool Block, bool Wide, class Rows>
    __device__ __forceinline__ void stageKeys(const SparseAttentionArgs &a, const Forward<Wide> &all, unsigned r, int slot, Rows &rows)
    {
        const int tid = Wide ? int(flow::again(threadIdx.x)) : int(threadIdx.x), lane = tid & 31, warp = tid >> 5, offset = 8 * (lane & 7), d = 64 * warp + offset;
        const bool exact = warp == 7;
        int id[4];
        unsigned w[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            id[k] = __shfl_sync(0xffffffffu, slot, k * 4 + (lane >> 3));
            const std::uint8_t *const e = entryOf<Seats, Block>(a, all, r, id[k]), *const codes = e + (exact ? 448 + 2 * offset : d);
            w[k][0] = issueWord(codes);
            w[k][1] = issueWord(codes + 4);
            w[k][2] = issueWord(exact ? codes + 8 : e + 576 + (warp & 4));
            w[k][3] = exact ? issueWord(codes + 12) : 0u;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            uint4 v = make_uint4(w[k][0], w[k][1], w[k][2], w[k][3]);
            if (!exact)
            {
                const float scale = __uint_as_float(((w[k][2] >> (8 * (warp & 3))) & 255u) << 23);
                v = make_uint4(sparse::packedKVPair(w[k][0], scale), sparse::packedKVPair(w[k][0] >> 16, scale),
                               sparse::packedKVPair(w[k][1], scale), sparse::packedKVPair(w[k][1] >> 16, scale));
            }
            if (id[k] == kDead) v = {};
            else if (ofForward(id[k]))
            {
                const float *const row = all[unsigned(id[k] - kForward)].normal[1];
                v = make_uint4(exactPair(row, d), exactPair(row, d + 2), exactPair(row, d + 4), exactPair(row, d + 6));
            }
            *reinterpret_cast<uint4 *>(rows[k * 4 + (lane >> 3)] + offset) = v;
        }
    }
    /** @brief Keys of a draft block: the committed context and all rows of the block, whatever the row that reads. */
    __device__ __forceinline__ void planBlock(AttentionPlan &p, unsigned frontier, unsigned rows)
    {
        auto &s = p.strip;
        s.raw = s.live = int(min(frontier, 128u) + rows);
        s.tiles = (s.live + 15) / 16;
        s.per = (s.live + 63) / 64;
        p.chunks = 1 + (s.live - 1) / (16 * s.per);
        s.qk = unsigned(s.tiles * s.groups);
        s.pv = unsigned(8 * p.chunks * s.groups);
    }
    /** @brief Write one forward raw key row into bank.keys[warp][slotRow] (for non-sliding pos<128 last-tile seat reuse). */
    template <bool Wide>
    __device__ __forceinline__ void appendForwardKey(const Forward<Wide> &all, unsigned r, int slotRow, cuda_detail::SparsePartitionScratch &bank)
    {
        __syncthreads();
        const int tid = int(flow::again(threadIdx.x)), lane = tid & 31, warp = tid >> 5;
        if (lane < 8)
        {
            const int offset = 8 * lane, d = 64 * warp + offset;
            const float *const row = all[r].normal[1];
            *reinterpret_cast<uint4 *>(bank.keys[warp][slotRow] + offset) =
                make_uint4(exactPair(row, d), exactPair(row, d + 2), exactPair(row, d + 4), exactPair(row, d + 6));
        }
        __syncthreads();
    }
    /** @brief Write one forward raw key row into ValueBank::key[tileIdx][slotRow] (for non-sliding pos<128 last-tile seat reuse). */
    template <bool Wide>
    __device__ __forceinline__ void appendForwardValue(const Forward<Wide> &all, unsigned r, int slice, int tileIdx, int slotRow, ValueBank &s)
    {
        __syncthreads();
        if (const int tid = int(flow::again(threadIdx.x)); tid < 16)
        {
            const int d = slice * 64 + 4 * tid;
            const float *const row = all[r].normal[1];
            *reinterpret_cast<uint2 *>(s.key[tileIdx][slotRow] + ((4 * tid) ^ ((slotRow & 7) * 8))) =
                make_uint2(exactPair(row, d), exactPair(row, d + 2));
        }
        __syncthreads();
    }
    /** @brief Shift staged 16-key SMEM tile left by 1 row and load only the 1 new key into row 15 (16x less HBM traffic on pos>=127). */
    template <bool Seats, bool Wide>
    __device__ __forceinline__ void shiftKeysByOne(const SparseAttentionArgs &a, const Forward<Wide> &all, unsigned r, int slot15, cuda_detail::SparsePartitionScratch &bank)
    {
        __syncthreads();
        {
            const int tid = int(flow::again(threadIdx.x)), lane = tid & 31, warp = tid >> 5;
#pragma unroll 1
            for (int k = 0; k < 15; ++k)
            {
                const unsigned v = reinterpret_cast<const unsigned *>(bank.keys[warp][k + 1])[lane];
                __syncwarp();
                reinterpret_cast<unsigned *>(bank.keys[warp][k])[lane] = v;
                __syncwarp();
            }
        }
        {
            const int tid = int(flow::again(threadIdx.x)), lane = tid & 31, warp = tid >> 5;
            if (lane < 8)
            {
                const int offset = 8 * lane, d = 64 * warp + offset;
                const bool exact = warp == 7;
                const std::uint8_t *const e = entryOf<Seats, false>(a, all, r, slot15);
                const std::uint8_t *const codes = e + (exact ? 448 + 2 * offset : d);
                const unsigned w0 = issueWord(codes);
                const unsigned w1 = issueWord(codes + 4);
                const unsigned w2 = issueWord(exact ? codes + 8 : e + 576 + (warp & 4));
                const unsigned w3 = exact ? issueWord(codes + 12) : 0u;
                uint4 v = make_uint4(w0, w1, w2, w3);
                if (!exact)
                {
                    const float scale = __uint_as_float(((w2 >> (8 * (warp & 3))) & 255u) << 23);
                    v = make_uint4(sparse::packedKVPair(w0, scale), sparse::packedKVPair(w0 >> 16, scale),
                                   sparse::packedKVPair(w1, scale), sparse::packedKVPair(w1 >> 16, scale));
                }
                if (slot15 == kDead) v = {};
                else if (ofForward(slot15))
                {
                    const float *const row = all[unsigned(slot15 - kForward)].normal[1];
                    v = make_uint4(exactPair(row, d), exactPair(row, d + 2), exactPair(row, d + 4), exactPair(row, d + 6));
                }
                *reinterpret_cast<uint4 *>(bank.keys[warp][15] + offset) = v;
            }
        }
        __syncthreads();
    }

    /** @brief Shift nRawTiles raw tiles in ValueBank::key left by 1 row and load only the 1 new raw key into [nRawTiles-1][15]. */
    template <bool Seats, bool Wide>
    __device__ __forceinline__ void shiftValueRawByOne(const SparseAttentionArgs &a, const Forward<Wide> &all, unsigned r, int slice, int nRawTiles, int lastSlot, ValueBank &s)
    {
        {
            const int tid = int(flow::again(threadIdx.x)), i = tid >> 4, j = tid & 15;
            const int dstCol = (4 * j) ^ ((i & 7) * 8);
            const int srcI = (i + 1) & 15;
            const int srcCol = (4 * j) ^ ((srcI & 7) * 8);
#pragma unroll 1
            for (int t = 0; t < nRawTiles; ++t)
            {
                const int srcT = t + (i == 15 ? 1 : 0);
                uint2 val = make_uint2(0u, 0u);
                if (srcT < nRawTiles) val = *reinterpret_cast<const uint2 *>(s.key[srcT][srcI] + srcCol);
                __syncthreads();
                if (srcT < nRawTiles) *reinterpret_cast<uint2 *>(s.key[t][i] + dstCol) = val;
                __syncthreads();
            }
        }
        {
            const int tid = int(flow::again(threadIdx.x)), i = tid >> 4, j = tid & 15;
            if (i == 15)
            {
                const int d = slice * 64 + 4 * j;
                const std::uint8_t *const e = entryOf<Seats, false>(a, all, r, lastSlot);
                unsigned lo = issueWord(e + (slice == 7 ? 448 + j * 8 : d));
                unsigned hi = issueWord(e + (slice == 7 ? 452 + j * 8 : 576 + (slice & 4)));
                if (slice != 7)
                {
                    const float scale = __uint_as_float(((hi >> (8 * (slice & 3))) & 255u) << 23);
                    hi = sparse::packedKVPair(lo >> 16, scale);
                    lo = sparse::packedKVPair(lo, scale);
                }
                if (lastSlot == kDead) lo = hi = 0u;
                else if (ofForward(lastSlot))
                {
                    const float *const row = all[unsigned(lastSlot - kForward)].normal[1];
                    lo = exactPair(row, d);
                    hi = exactPair(row, d + 2);
                }
                *reinterpret_cast<uint2 *>(s.key[nRawTiles - 1][15] + ((4 * j) ^ 56)) = make_uint2(lo, hi);
            }
        }
        __syncthreads();
    }

    /** @brief stageValueRows() for tile sub-range [startTile, endTile) of a chunk (allows reusing identical prefix/compressed tiles). */
    template <bool Selected, bool Block, bool Seats, bool Wide>
    __device__ __forceinline__ void stageValueRowsRange(const SparseAttentionArgs &a, const Forward<Wide> &all, unsigned r, unsigned before,
        const AttentionPlan &p, unsigned task, int base, int startTile, int endTile, ValueBank &s)
    {
        const int slice = task & 7, chunk = task / (8 * p.strip.groups);
        const int first = chunk * p.strip.per + base, count = min(10, min(p.strip.per - base, p.strip.tiles - first));
        const int loT = startTile, hiT = min(count, endTile);
        if (loT >= hiT) return;
        fetchRowSlots<Selected, Block, Wide>(p.strip, Block ? (Seats ? rowWidthOf(all, r) : all.rows) : r, Block ? (Seats ? r - before : 0u) : before,
            p.position, (first + loT) * 16, (hiT - loT) * 16, all.banks[r].shortlist, all.tag(r), s.slot[loT]);
        const int tid = Wide ? int(flow::again(threadIdx.x)) : int(threadIdx.x), i = tid / 16, j = tid & 15, d = slice * 64 + 4 * j;
#pragma unroll 1
        for (int from = loT; from < hiT; from += 4)
        {
            int id[4];
            unsigned word[4][2];
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                if (from + k < hiT)
                {
                    id[k] = s.slot[from + k][i];
                    const std::uint8_t *const e = entryOf<Seats, Block>(a, all, r, id[k]);
                    word[k][0] = issueWord(e + (slice == 7 ? 448 + j * 8 : d));
                    word[k][1] = issueWord(e + (slice == 7 ? 452 + j * 8 : 576 + (slice & 4)));
                }
                else
                {
                    id[k] = kDead;
                    word[k][0] = word[k][1] = 0u;
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k)
                if (from + k < hiT)
                {
                    unsigned lo = word[k][0], hi = word[k][1];
                    if (slice != 7)
                    {
                        const float scale = __uint_as_float(((hi >> (8 * (slice & 3))) & 255u) << 23);
                        hi = sparse::packedKVPair(lo >> 16, scale);
                        lo = sparse::packedKVPair(lo, scale);
                    }
                    if (id[k] == kDead) lo = hi = 0u;
                    else if (ofForward(id[k]))
                    {
                        const float *const row = all[unsigned(id[k] - kForward)].normal[1];
                        lo = exactPair(row, d);
                        hi = exactPair(row, d + 2);
                    }
                    *reinterpret_cast<uint2 *>(s.key[from + k][i] + ((4 * j) ^ ((i & 7) * 8))) = make_uint2(lo, hi);
                }
        }
    }

    /** @brief stageValues() with the rows of this forward. */
    template <bool Selected, bool Block, bool Seats, bool Wide>
    __device__ __forceinline__ void stageValueRows(const SparseAttentionArgs &a, const Forward<Wide> &all, unsigned r, unsigned before, const AttentionPlan &p, unsigned task, int base, ValueBank &s)
    {
        stageValueRowsRange<Selected, Block, Seats, Wide>(a, all, r, before, p, task, base, 0, 10, s);
    }

    /**
     * @brief StateMatrices in the order of this forward. If no row scores its pool, nobody waits for the weights and the state of the shortlist, but the attention
     * waits for a new entry: its state comes first then. The order changes neither the columns of a block nor their arithmetic.
     */
    template <bool Selected> struct RowStateMatrices
    {
        StateMatrices<Selected> all;
        bool scoring;
        __device__ __forceinline__ bool entriesFirst() const { return Selected && !scoring; }
        // Only the scores read the weights of the index heads (projection 4). Without scores they are not projected.
        __device__ __forceinline__ unsigned index(unsigned m) const { return Selected ? (scoring ? 0x32654u : 0x6532u) >> 4u * m & 15u : all.index(m); } // In one step: no register is free where the sums are stored.
        __device__ __forceinline__ unsigned count() const { return all.count() - (entriesFirst() ? 1u : 0u); }
        __device__ __forceinline__ unsigned columns(unsigned m) const { return unsigned(all.args.normalized.projections[index(m)].columns); }
        __device__ __forceinline__ unsigned group(unsigned m) const { return Selected ? (scoring ? 0x22110u : 0x2200u) >> 4u * m & 15u : all.group(m); }
        /** @return Event of a finished group. */
        __device__ __forceinline__ unsigned event(unsigned group) const { return entriesFirst() ? (group ? IndexWeights + group - 1u : unsigned(States)) : IndexWeights + group; }
        __device__ __forceinline__ held::Matrix operator()(unsigned m) const
        {
            const auto &p = all.args.normalized.projections[index(m)];
            return {static_cast<const std::uint8_t *>(p.floatingWeights), p.output};
        }
    };
    /** @brief Indexer-only BF16 state projections (IndexWeights + IndexKV + IndexScore) for Wide CSA layers. */
    struct IndexStateMatrices
    {
        const DecodeIngressArgs &args;
        bool scoring;
        __device__ __forceinline__ unsigned index(unsigned m) const { return (scoring ? 0x654u : 0x65u) >> (4u * m) & 15u; }
        __device__ __forceinline__ unsigned count() const { return scoring ? 3u : 2u; }
        __device__ __forceinline__ unsigned columns(unsigned m) const { return unsigned(args.normalized.projections[index(m)].columns); }
        __device__ __forceinline__ unsigned group(unsigned m) const { return (scoring ? 0x110u : 0x11u) >> (4u * m) & 15u; }
        __device__ __forceinline__ unsigned event(unsigned g) const { return IndexWeights + g; }
        __device__ __forceinline__ held::Matrix operator()(unsigned m) const
        {
            const auto &p = args.normalized.projections[index(m)];
            return {static_cast<const std::uint8_t *>(p.floatingWeights), p.output};
        }
    };
    /** @brief IndexKV + IndexScore (512 cols, 1 group) for post-Merge projection on Wide CSA !scoring layers. */
    struct IndexOnlyMatrices
    {
        const DecodeIngressArgs &args;
        __device__ __forceinline__ unsigned index(unsigned m) const { return m + 5u; }
        __device__ __forceinline__ unsigned count() const { return 2u; }
        __device__ __forceinline__ unsigned columns(unsigned m) const { return unsigned(args.normalized.projections[index(m)].columns); }
        __device__ __forceinline__ unsigned group(unsigned) const { return 0u; }
        __device__ __forceinline__ held::Matrix operator()(unsigned m) const
        {
            const auto &p = args.normalized.projections[index(m)];
            return {static_cast<const std::uint8_t *>(p.floatingWeights), p.output};
        }
    };
    /** @brief Compressor-only BF16 state projections (CompKV + CompScore, 2048 cols) shared across row + holder blocks on Wide layers. */
    struct CompStateMatrices
    {
        const DecodeIngressArgs &args;
        __device__ __forceinline__ unsigned index(unsigned m) const { return m + 2u; }
        __device__ __forceinline__ unsigned count() const { return args.normalized.count >= 4u ? 2u : 0u; }
        __device__ __forceinline__ unsigned columns(unsigned m) const { return unsigned(args.normalized.projections[index(m)].columns); }
        __device__ __forceinline__ unsigned group(unsigned) const { return 0u; }
        __device__ __forceinline__ held::Matrix operator()(unsigned m) const
        {
            const auto &p = args.normalized.projections[index(m)];
            return {static_cast<const std::uint8_t *>(p.floatingWeights), p.output};
        }
    };

    // ---------------------------------------------------------------------------------------------- the kernel
    /** Jobs of single output blocks, counted from Schedule::firstJob(). The first ones, which others wait for, hold neither residual streams nor query heads. */
    struct Jobs
    {
        static constexpr unsigned State = 0, IndexState = 1, Late = 2, First = Late + kMaxRows; ///< Late: one block per row. From First on: selection of one row each, or shares of the fold.
        static constexpr unsigned kFolds = 128, kEnd = First + kFolds;
        static constexpr unsigned kReserved = RowsSchedule::kReservedJobs; ///< The first jobs, which others wait for. Their blocks take no key or value jobs.
        static_assert(kEnd < kOutputBlocks && kMaxRows <= kFolds && kReserved == First + kMaxRows);
        // Layers without a shortlist keep their value tasks over several waves.
        static_assert(kMaxRows * kValueBlocks <= kKept * (Schedule::kMinimumGrid - kReserved - Schedule::kRowBlocks - decode_flow::kResidualWorkers));
    };

    /** @tparam Selected Whether the layer reads a shortlist of its compressed pool. @tparam Block Rows of a draft block instead of verifier rows. @tparam Seats Rows of a serving body, width for each request. @tparam Wide Pointer-backed table for up to 40 rows. */
    template <bool Selected, bool Block = false, bool Seats = false, bool Wide = false>
    __device__ __forceinline__ void execute(const DecodeIngressArgs &args, const ResidentSparseDecode &sparseArgs, const DecodeOutputArgs &after, const Weights &exact,
                                            const std::conditional_t<Wide, PreAttentionWideRowTable, PreAttentionRowTable> &table, Bank *banks, unsigned rows, std::uint8_t *storage)
    {
        static_assert(sizeof(held::TeamScratch) <= decode_flow::kSharedBytes && sizeof(Panel) <= decode_flow::kSharedBytes &&
                      sizeof(shortlist::LeaderBank) <= decode_flow::kSharedBytes && sizeof(ValueBank) <= decode_flow::kSharedBytes);
        auto &scratch = *reinterpret_cast<IngressScratch *>(storage);
        auto &teams = *reinterpret_cast<held::TeamScratch *>(storage);
        auto &panel = *reinterpret_cast<Panel *>(storage);
        auto &frame = *reinterpret_cast<Frame<Wide> *>(storage + decode_flow::kSharedBytes);
        constexpr unsigned indexHeads = Selected ? 64u : 0u, period = Selected ? 4u : 128u;
        const unsigned heads = unsigned(sparseArgs.attention.heads), halves = 2u * heads;
        // Block ranges and limits, computed anew at every use: kept, they would occupy registers over the whole kernel.
        const auto roles = [&] { return Schedule::of(parked(frame.grid), indexHeads); };
        const Schedule whole = Schedule::of(gridDim.x, indexHeads); // roles() reads what the first threads store below.
        static_assert(residual::kWorkers == decode_flow::kResidualWorkers);
        flow::require([&] { return admitsRows<Selected, Wide>(args, sparseArgs, after, whole, rows); });
        if (threadIdx.x < rows) frame.tags[threadIdx.x] = flow::launchTag(banks[threadIdx.x].signals);
        if constexpr (Seats)
            if (threadIdx.x < rows)
            {
                if constexpr (Wide)
                {
                    const bool heterog = table.reqFirst && table.reqWidth;
                    const unsigned rf = heterog ? unsigned(table.reqFirst[threadIdx.x]) : (threadIdx.x / table.width) * table.width;
                    const unsigned rw = heterog ? unsigned(table.reqWidth[threadIdx.x]) : table.width;
                    frame.reqFirst[threadIdx.x] = static_cast<std::uint8_t>(rf);
                    frame.reqWidth[threadIdx.x] = static_cast<std::uint8_t>(rw);
                    frame.seat[threadIdx.x] = heterog ? table.seats.seat[threadIdx.x] : table.seats.seat[threadIdx.x / table.width];
                }
                else
                {
                    frame.seat[threadIdx.x] = table.seats.seat[threadIdx.x / table.width];
                }
                frame.position[threadIdx.x] = unsigned(*table.row[threadIdx.x].position);
            }
        if (!threadIdx.x)
        {
            frame.block = decode_flow::logicalBlock(blockIdx.x, gridDim.x);
            frame.start = unsigned(*table.row[0].position);
            frame.grid = gridDim.x;
            if constexpr (Block && !Seats) frame.seat[0] = table.seats.seat ? table.seats.seat[0] : 0u;
        }
        const Forward<Wide> all{table, banks, frame, rows};
        const auto b = [&] { return parked(frame.block); };
        const auto start = [&] { return parked(frame.start); };
        const auto at = [&](unsigned r) { return Seats ? parked(frame.position[r]) : start() + r; };
        // Rows of the same request in front of row r, and the first one of that request.
        const auto rowWidth = [&](unsigned r) { return rowWidthOf(all, r); };
        const auto first = [&](unsigned r) {
            if constexpr (Seats)
            {
                if constexpr (Wide) return table.reqFirst ? unsigned(frame.reqFirst[r]) : (r / table.width) * table.width;
                else return (r / table.width) * table.width;
            }
            return 0u;
        };
        const auto before = [&](unsigned r) { return r - first(r); };
        __syncthreads();
        all.phase(0).arrive(Opened);
        if constexpr (Wide)
            if (!b() && !threadIdx.x) banks[0].discarded[240] = preNowNs();
        // One block tests the positions, too: for all others the loads would be a second trip to memory before their first request.
        // In a serving body each request has a run of its own.
        if (flow::again(blockIdx.x + 1u) == gridDim.x && threadIdx.x < rows &&
            (unsigned(*all[threadIdx.x].position) != at(first(threadIdx.x)) + before(threadIdx.x) ||
             (Seats && parked(frame.seat[threadIdx.x]) != parked(frame.seat[first(threadIdx.x)]))))
            cuda_detail::invalidDeviceState();
        const auto compressed = [&] { return Selected || (!Block && args.compressedAttention.pool.pool); };
        static_assert(!(Block && Selected));
        if (Block && (args.compressedAttention.pool.pool || sparseArgs.attention.access != CompressedAccess::None)) cuda_detail::invalidDeviceState();
        const auto completes = [&](unsigned r) { return compressed() && (at(r) + 1u) % period == 0u; };
        const auto &indexer = sparseArgs.shortlist.indexer;
        const auto visibleKeys = [&](unsigned r) {
            return at(r) >= sparseArgs.shortlist.firstCompetitivePosition ? min((at(r) + 1u) / 4u, static_cast<unsigned>(indexer.poolRows)) : 0u;
        };
        const auto mostKeys = [&] {
            if constexpr (!Seats) return visibleKeys(rows - 1u); // The last row sees most keys.
            unsigned most = 0u;
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r) most = max(most, visibleKeys(r));
            return most;
        };
        if (!threadIdx.x) frame.scoring = Selected && mostKeys() != 0u;
        __syncthreads();
        const auto scoring = [&] { return Selected && parked(frame.scoring) != 0u; };
        const auto busyScorers = [&](unsigned visible) { return min(roles().early - 1u, (visible + kKeysPerTask - 1u) / kKeysPerTask); };

        // ---- residual streams, 32 blocks per row (1-wave batched on Wide to read mixer weights ONCE; borrows lentBlocks on CSA !scoring!)
        const auto indexStateRange = [&] {
            const Schedule rs = Schedule::of(flow::again(parked(frame.grid)), indexHeads);
            const unsigned lo = 1u + RowsSchedule::lentBlocks(rs, false);
            const unsigned hi = min(rs.attention, rs.early + Schedule::kRowBlocks);
            return decode_flow::ColumnRange{lo, hi > lo ? (hi - lo) : 0u};
        };
        const auto stateRange = [&] {
            if constexpr (Wide && !Selected && !Block)
            {
                if (compressed())
                {
                    // Skip the 8 rawRow blocks (b=1..8) on HCA so CompStateMatrices has no rawRow stragglers AND workers=259 >= 256 (1-wave QK+PV)!
                    const Schedule rs = Schedule::of(flow::again(parked(frame.grid)), indexHeads);
                    const unsigned lo = 1u + kMaxRows, hi = rs.early + Schedule::kRowBlocks;
                    if (hi > lo && hi - lo >= 114u) return decode_flow::ColumnRange{lo, hi - lo};
                }
            }
            return RowsSchedule::stateBlocks(roles(), scoring());
        };
        const auto stateBlocks = [&] { return stateRange().count; };
        const auto stateUnit = [&] {
            if constexpr (Wide && !Selected && !Block)
            {
                if (compressed())
                {
                    const auto rng = stateRange();
                    const unsigned bb = b(), ear = roles().early;
                    if (bb < rng.first || bb >= rng.first + rng.count) return RowsSchedule::kNone;
                    return bb >= ear ? (bb - ear) : ((rng.first + rng.count - ear) + (bb - rng.first));
                }
            }
            return RowsSchedule::stateUnit(roles(), scoring(), b());
        };
        const auto indexStateBlocks = [&] {
            return (Wide && Selected && !scoring() && indexStateRange().count) ? indexStateRange().count : stateBlocks();
        };
        const auto wideSplitMainState = [&] {
            return Wide && Selected && Seats && !flow::again(parked(frame.scoring)) && indexStateRange().count >= kMaxRows;
        };
        const auto holder = [&] { return b() >= roles().early + Schedule::kRowBlocks ? roles().holder(b()) : ~0u; };
        const auto lentUnit = [&] {
            const unsigned lent = RowsSchedule::lentBlocks(roles(), scoring());
            return holder() != ~0u ? holder() : (b() >= 1u && b() <= lent ? roles().query + (b() - 1u) : ~0u);
        };
        const auto lentTotal = [&] { return roles().query + RowsSchedule::lentBlocks(roles(), scoring()); };
        {
            if constexpr (Wide)
            {
                const unsigned numGroups = max(1u, lentTotal() / residual::kWorkers);
                const unsigned resBatch = (rows + numGroups - 1u) / numGroups;
                const unsigned resGroups = (rows + resBatch - 1u) / resBatch;
                const unsigned activeBlocks = resGroups * residual::kWorkers;
                const unsigned ru = lentUnit();
                if (ru < activeBlocks)
                {
                    auto &bank = *reinterpret_cast<residual::BatchedScratch *>(storage);
                    static_assert(sizeof(residual::BatchedScratch) <= decode_flow::kSharedBytes);
                    const auto *weights = static_cast<const float *>(args.mix.projections[0].floatingWeights);
                    const unsigned group = ru / residual::kWorkers, worker = ru % residual::kWorkers;
                    const unsigned rBase = group * resBatch, count = min(resBatch, rows - rBase);
#pragma unroll 1
                    for (unsigned rr = 0u; rr < count; ++rr)
                    {
                        const auto &own = all[rBase + rr];
                        if (own.prior)
                            residual::updateBatchSlot(writeOf(args, own), weights, worker, rr, rr == 0u, bank,
                                residual::Arriving{own.priorSum, own.prior, own.routed}, [&] { all.common().hint(Streams); });
                        else
                            residual::loadStreamsBatchSlot(own.streams, weights, worker, rr, rr == 0u, bank,
                                [&] { all.common().hint(Streams); });
                    }
                    residual::mixBatch<residual::BatchedScratch::kMaxBatch>(weights, count, worker, bank,
                        [&](unsigned rr) -> residual::Packets & { return banks[rBase + rr].residual; },
                        [&](unsigned rr) { return all.tag(rBase + rr); });
#pragma unroll 1
                    for (unsigned rr = 0u; rr < count; ++rr)
                    {
                        const unsigned row = rBase + rr;
                        residual::collapseBatch(readOf(args, all[row]), banks[row].residual, all.tag(row), worker, rr, bank);
                        all.phase(row).arrive(Hidden);
                    }
                    if (!ru && !threadIdx.x) banks[0].discarded[241] = preNowNs();
                }
                else if (holder() != ~0u && RowsSchedule::stateUnit(roles(), scoring(), b()) == RowsSchedule::kNone)
                    all.common().await(Streams, residual::kWorkers * rows);
            }
            else
            {
                const unsigned rowStride = max(1u, roles().query / residual::kWorkers) * residual::kWorkers;
                if (holder() < min(rowStride, residual::kWorkers * rows))
                {
                    auto &bank = *reinterpret_cast<residual::Scratch *>(storage);
                    const auto *weights = static_cast<const float *>(args.mix.projections[0].floatingWeights);
#pragma unroll 1
                    for (unsigned task = holder(); task < residual::kWorkers * rows; task += rowStride)
                    {
                        const unsigned row = task / residual::kWorkers, worker = task % residual::kWorkers;
                        const auto &own = all[row];
                        if (own.prior) residual::update(writeOf(args, own), weights, worker, bank, residual::Arriving{own.priorSum, own.prior, own.routed}, [&] { all.common().hint(Streams); }, true);
                        else residual::loadStreams(own.streams, weights, worker, bank, [&] { all.common().hint(Streams); });
                        residual::mix(banks[row].residual, all.tag(row), worker, bank);
                        residual::collapse(readOf(args, own), banks[row].residual, all.tag(row), worker, bank);
                        all.phase(row).arrive(Hidden);
                    }
                }
                else if (holder() != ~0u && RowsSchedule::stateUnit(roles(), scoring(), b()) == RowsSchedule::kNone)
                    all.common().await(Streams, residual::kWorkers * rows); // As in the one-row program: weights that are needed later do not compete with the streams.
            }
        }
        const auto rawRow = [&] { return b() - 1u - RowsSchedule::lentBlocks(roles(), scoring()); }; // Huge for the blocks in front.
        if constexpr (Wide)
        {
            if (const unsigned r0 = rawRow(); r0 < kMaxRows && r0 < rows)
            {
                all.common().await(RawState, Schedule::kRawPanels);
#pragma unroll 1
                for (unsigned r = r0; r < rows; r += kMaxRows)
                {
                    const auto head = fixedHead<512, true, ActivationQuant::FP8NopeBF16Rope>(headOf(args.rawFinish, all[r], all[r].normal[1]));
                    const HeadConstants constants = headConstants(head);
                    finishHead(head, 0u, constants, scratch.head);
                    all.phase(r).arrive(RawReady);
                }
                if (!r0 && !threadIdx.x) banks[0].discarded[243] = preNowNs();
            }
        }
        else if (rawRow() < rows)
        {
            // ---- raw rows
            const unsigned r = rawRow();
            const auto head = fixedHead<512, true, ActivationQuant::FP8NopeBF16Rope>(headOf(args.rawFinish, all[r], all[r].normal[1]));
            const HeadConstants constants = headConstants(head);
            all.common().await(RawState, Schedule::kRawPanels);
            finishHead(head, 0u, constants, scratch.head);
            all.phase(r).arrive(RawReady);
        }
        if (b() >= roles().early && b() < roles().early + Schedule::kRowBlocks)
        {
            // ---- query A and the raw rows, then the matrices without an FP8 form
            // These numbers are computed anew at every use: over the product no register is free for them.
            const auto unit = [&] { return b() - roles().early; };
            const auto raw = [&] { return unit() >= Schedule::kQueryAPanels; };
            const auto number = [&] { return unit() % Schedule::kQueryAPanels; };
            static_assert(Schedule::kRawPanels <= Schedule::kQueryAPanels);
            const auto block = [&] { return (raw() ? RowInputs::kRawKV : RowInputs::kQueryA) + number() / RowsSchedule::kHolders; };
            {
                const auto &matrix = raw() ? exact.rawKV : exact.queryA;
                if constexpr (Wide) rows_panel::holdWideAsync(matrix.codes + std::size_t(number()) * held_panel::kBytes, held_panel::kRows, panel);
                else rows_panel::holdWide<2>(matrix.codes + std::size_t(number()) * held_panel::kBytes, held_panel::kRows, panel);
                if constexpr (Wide)
                {
                    if (const unsigned r0 = number() % RowsSchedule::kHolders; r0 < rows)
                    {
                        const unsigned exponent = held_panel::factor<4096>(matrix, 16u * number());
                        const bool splitHere = Selected && scoring() && (block() == RowInputs::kQueryA);
#pragma unroll 1
                        for (unsigned r = r0; r < rows; r += RowsSchedule::kHolders)
                        {
                            all.phase(r).await(Hidden, residual::kWorkers);
                            publishHiddenInputs(args.read, banks[r].residual, exponent, table.inputs[r], table.scratch[r], block(), all.tag(r), panel,
                                splitHere, &table.scratch[r >> 4], RowInputs::kOutputB + 2u * (r & 15u));
                        }
                    }
                }
                else if (const unsigned r = number() % RowsSchedule::kHolders; r < rows)
                {
                    const unsigned exponent = held_panel::factor<4096>(matrix, 16u * number());
                    const bool splitHere = Selected && scoring() && (block() == RowInputs::kQueryA);
                    all.phase(r).await(Hidden, residual::kWorkers);
                    publishHiddenInputs(args.read, banks[r].residual, exponent, table.inputs[r], table.scratch[r], block(), all.tag(r), panel,
                        splitHere, &table.scratch[r >> 4], RowInputs::kOutputB + 2u * (r & 15u));
                }
            }
            projectRows(all, block(), [&](unsigned r, const RowInputs::Arrival &from) { frame.inverse[r] = from.inverse; },
                [&](unsigned r, unsigned column, float y) { all[r].normal[raw() ? 1 : 0][16u * number() + column] = y; }, panel);
            all.common().arrive(raw() ? RawState : QueryA); // Joins the block.
            if constexpr (Wide)
                if (!unit() && !threadIdx.x) banks[0].discarded[242] = preNowNs();
        }
        const auto packedHiddenA = [&](unsigned r) {
            const unsigned off = (r >> 4) * unsigned(sizeof(RowScratch)) + unsigned(offsetof(RowScratch, limbs)) +
                                 (RowInputs::kOutputB + 2u * (r & 15u)) * RowInputs::kBytes;
            return reinterpret_cast<const uint2 *>(reinterpret_cast<const std::uint8_t *>(table.scratch) + std::size_t(off));
        };
        if constexpr (Wide && Selected)
        {
            if (RowsSchedule::stateUnit(roles(), scoring(), b()) != RowsSchedule::kNone)
            {
                __syncthreads();
                if (scoring())
                {
                    const IndexStateMatrices matrices{args, true};
                    held::planTeams(matrices, teams, RowsSchedule::stateUnit(roles(), true, b()), stateBlocks());
                    held::preloadTeams<8>(matrices, teams);
                    if (flow::again(b()) < roles().early || flow::again(b()) >= roles().early + RowsSchedule::kHolders)
                    {
                        if (const unsigned r = threadIdx.x; r < rows) (void)awaitArrival(all, r, RowInputs::kQueryA);
                        __syncthreads();
                    }
                    projectTeamsRows<2, 3u, 2u>(matrices, teams, rows, packedHiddenA,
                        [&](unsigned r, unsigned entry, float sum) { all[r].normal[matrices.index(entry & 15u)][entry >> 16] = sum; },
                        [&](unsigned r, unsigned group) { all.phase(r).arriveLane(matrices.event(group)); });
                }
                else
                {
                    // Project CompKV + CompScore first across all stateBlocks, then IndexKV + IndexScore on b=22..139 before Merge!
                    if (const CompStateMatrices matrices{args}; matrices.count())
                    {
                        const unsigned earlyLo = 1u + RowsSchedule::lentBlocks(roles(), false) + kMaxRows, earlyCnt = roles().early - earlyLo;
                        if (flow::again(b()) >= earlyLo && flow::again(b()) < roles().early)
                        {
                            for (unsigned r = flow::again(b()) - earlyLo; r < rows; r += earlyCnt)
                            {
                                all.phase(r).await(Hidden, residual::kWorkers);
                                publishPreSplitStateRow(args.read, banks[r].residual, table.inputs[r], table.scratch[r >> 4], RowInputs::kOutputB + 2u * (r & 15u), all.tag(r), panel.sum);
                            }
                            __syncthreads();
                        }
                        held::planTeams(matrices, teams, RowsSchedule::stateUnit(roles(), false, b()), stateBlocks());
                        held::preloadTeams<8>(matrices, teams);
                        if (const unsigned r = threadIdx.x; r < rows) awaitPreSplitState(all, r);
                        __syncthreads();
                        projectTeamsRows<1, 3u, 2u>(matrices, teams, rows, packedHiddenA,
                            [&](unsigned r, unsigned entry, float sum) { all[r].normal[matrices.index(entry & 15u)][entry >> 16] = sum; },
                            [&](unsigned r, unsigned) { all.phase(r).arriveLane(States); });
                        held::awaitAllBut<0>();
                        if (!RowsSchedule::stateUnit(roles(), false, b()) && !threadIdx.x) banks[0].discarded[247] = preNowNs();
                    }
                    // Project IndexKV + IndexScore (512 cols) right here on b=22..139 (hidden behind QK/PV before Merge!).
                    if (const auto rng = indexStateRange(); rng.count && flow::again(b()) >= rng.first && flow::again(b()) < rng.first + rng.count)
                    {
                        __syncthreads();
                        const IndexOnlyMatrices matrices{args};
                        held::planTeams(matrices, teams, flow::again(b()) - rng.first, rng.count);
                        held::preloadTeams<8>(matrices, teams);
                        projectTeamsRows<1, 2u, 4u>(matrices, teams, rows, packedHiddenA,
                            [&](unsigned r, unsigned entry, float sum) { all[r].normal[matrices.index(entry & 15u)][entry >> 16] = sum; },
                            [&](unsigned r, unsigned) { all.phase(r).arriveLane(IndexState); });
                        held::awaitAllBut<0>();
                    }
                }
            }
        }
        else if (stateUnit() != RowsSchedule::kNone)
        {
            // ---- the matrices without an FP8 form
            if (const RowStateMatrices<Selected> matrices{{args}, scoring()}; matrices.count())
            {
                __syncthreads();
                const auto rng = stateRange();
                const unsigned earlyLo = max(rng.first, 1u + RowsSchedule::lentBlocks(roles(), scoring()) + kMaxRows);
                const bool earlySplit = !scoring() && earlyLo < roles().early;
                if (earlySplit && flow::again(b()) >= earlyLo && flow::again(b()) < roles().early)
                {
                    const unsigned earlyCnt = roles().early - earlyLo;
                    for (unsigned r = flow::again(b()) - earlyLo; r < rows; r += earlyCnt)
                    {
                        all.phase(r).await(Hidden, residual::kWorkers);
                        publishPreSplitStateRow(args.read, banks[r].residual, table.inputs[r], table.scratch[r >> 4], RowInputs::kOutputB + 2u * (r & 15u), all.tag(r), panel.sum);
                    }
                    __syncthreads();
                }
                held::planTeams(matrices, teams, stateUnit(), stateBlocks());
                held::preloadTeams<8>(matrices, teams);
                if (earlySplit)
                {
                    if (const unsigned r = threadIdx.x; r < rows) awaitPreSplitState(all, r);
                    __syncthreads();
                }
                else if (b() < roles().early || b() >= roles().early + RowsSchedule::kHolders)
                {
                    if (const unsigned r = threadIdx.x; r < rows) (void)awaitArrival(all, r, RowInputs::kQueryA);
                    __syncthreads();
                }
                static_assert(IndexState == IndexWeights + 1 && States == IndexWeights + 2);
                projectTeamsRows<3, 3u, 2u>(matrices, teams, rows, packedHiddenA,
                    [&](unsigned r, unsigned entry, float sum) { all[r].normal[matrices.index(entry & 15u)][entry >> 16] = sum; },
                    [&](unsigned r, unsigned group) { all.phase(r).arriveLane(matrices.event(group)); });
                if constexpr (Wide)
                    if (!stateUnit() && !threadIdx.x) banks[0].discarded[247] = preNowNs();
            }
        }
        // ---- query B and the index query. The scores need the index query first. Without scores nobody reads it, and it is not computed.
#pragma unroll 1
        for (unsigned n = RowsSchedule::queryPanel(roles(), scoring(), b(), RowsSchedule::kNone); n != RowsSchedule::kNone;
             n = RowsSchedule::queryPanel(roles(), scoring(), b(), n))
        {
            const auto resident = [&] { return n < roles().query || b() < roles().early; }; // The first panel of a block arrives before its row does.
            const bool front = Selected && scoring(), index = front ? n < Schedule::kIndexPanels : n >= Schedule::kQueryPanels;
            const unsigned number = front ? (index ? n : n - Schedule::kIndexPanels) : (index ? n - Schedule::kQueryPanels : n);
            const auto &matrix = index ? exact.indexQuery : exact.queryB;
            const auto *const codes = matrix.codes + std::size_t(number) * held_panel::kBytes;
            if constexpr (Wide)
            {
                if (!resident()) __syncthreads();
                held_panel::holdAsync(codes, held_panel::kRows, panel);
            }
            else
            {
                if (resident()) held_panel::hold<2>(codes, held_panel::kRows, panel);
                else held_panel::hold<8>(codes, held_panel::kRows, panel);
            }
            if (resident())
            {
                all.common().await(QueryA, Schedule::kQueryAPanels);
                if (n < rows)
                {
                    // One block normalizes a row for all.
                    HeadNormRopeArgs a = args.queryBottleneck;
                    a.data = all[n].normal[0];
                    normalizeBottleneck(a, panel);
#pragma unroll
                    for (unsigned k = 0; k < 4; ++k) table.scratch[n].query[threadIdx.x + 256u * k] = panel.row()[threadIdx.x + 256u * k];
                    all.common().arrive(Normalized);
                }
                all.common().await(Normalized, rows);
            }
            if constexpr (Wide)
                rows_panel::projectNarrow8(rows, [&](unsigned r) { return table.scratch[r].query; }, matrix.exponents + (number >> 1) * 8u,
                    [&](unsigned r, unsigned column, float y) { (index ? all[r].indexQuery : all[r].query)[64u * number + column] = y; }, panel);
            else
                rows_panel::projectNarrow(rows, [&](unsigned r) { return table.scratch[r].query; }, matrix.exponents + (number >> 1) * 8u,
                    [&](unsigned r, unsigned column, float y) { (index ? all[r].indexQuery : all[r].query)[64u * number + column] = y; }, panel);
            all.common().arrive(index ? IndexQuery : QueryB);
            if constexpr (Wide)
                if (!holder() && !index && !threadIdx.x) banks[0].discarded[244] = preNowNs();
        }
        if (Selected && scoring() && b() && b() < roles().early) // Block zero has no head.
        {
            // ---- index heads, then the scores: held keys serve every row
            auto &bank = *reinterpret_cast<ScoreBank *>(storage);
            const auto scorers = [&] { return roles().early - 1u; };
            const auto own = [&] { return (b() - 1u) * kKeysPerTask; };
            const auto stride = [&] { return scorers() * kKeysPerTask; };
            unsigned lastEntry = ~0u; // Last row that completes an entry.
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
                if (completes(r)) lastEntry = r;
            const auto stage = [&](unsigned firstKey) {
                // Entries of this forward lie behind (start() + 1) / 4 - 1.
                if (lastEntry != ~0u && firstKey + kKeysPerTask > start() / 4u) all.phase(lastEntry).await(IndexCommit, 1u);
                stageScoreKeys(indexer, mostKeys(), firstKey, bank);
            };
            // Different requests have keys of their own.
            const auto stageOwn = [&](unsigned r, unsigned from) {
#pragma unroll 1
                for (unsigned j = first(r); j <= r; ++j)
                    if (completes(j) && from + kKeysPerTask > at(j) / 4u) all.phase(j).await(IndexCommit, 1u);
                const unsigned seat = parked(frame.seat[r]), visible = visibleKeys(r);
                stageScoreKeys([&](unsigned k) { return static_cast<const std::uint8_t *>(table.seats.indexer.entries.at(seat, k < visible ? k : 0u)); }, from, bank);
            };
            const bool early = !Seats && own() < mostKeys() && own() + kKeysPerTask <= start() / 4u;
            if (early) stageScoreKeys(indexer, mostKeys(), own(), bank);
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
            {
                const auto head = headOf(args.indexFinish, all[r], all[r].indexQuery);
                if (!r) all.common().await(IndexQuery, Schedule::kIndexPanels);
                all.phase(r).await(IndexWeights, stateBlocks());
                const IndexRotation rotation(head); // Not before the wait: it would not fit into the registers.
                if (threadIdx.x < 32u) finishIndexHead(head, b() - 1u, rotation, all[r].partial, visibleKeys(r) != 0u);
                all.phase(r).arrive(IndexHeads);
            }
            if constexpr (Wide)
            {
                if (!threadIdx.x) frame.waves = (mostKeys() + kKeysPerTask - 1u) / kKeysPerTask;
                __syncthreads();
                const auto maxChunks = [&] { return parked(frame.waves); };
                const auto shardRows = [&] { return maxChunks() <= scorers(); };
                // b < early never uses frame.inverse when scoring() == true; park loop state for 0 B spills & single scoreWide site.
                unsigned *const sAux = reinterpret_cast<unsigned *>(frame.inverse);
                const bool seatMode = Seats && !table.reqFirst && !table.reqWidth && table.width > 1u && shardRows() &&
                                      (rows / table.width) * maxChunks() >= scorers();
                if (!threadIdx.x)
                {
                    sAux[0] = (seatMode || shardRows()) ? (b() - 1u) : 0u;
                    sAux[1] = seatMode ? 1u : 0u;
                }
                __syncthreads();
#pragma unroll 1
                for (;;)
                {
                    const unsigned tNow = parked(sAux[0]);
                    const bool sm = parked(sAux[1]) != 0u;
                    const unsigned mc = maxChunks();
                    const unsigned total = sm ? (rows / table.width) * mc
                        : (shardRows() ? rows * mc : rows * ((mc - 1u) / scorers() + 1u));
                    if (tNow >= total) break;
                    if (sm)
                    {
                        const unsigned rw = table.width, r0 = (tNow / mc) * rw, fk = (tNow % mc) * kKeysPerTask;
                        if (fk < visibleKeys(r0 + rw - 1u)) stageOwn(r0 + rw - 1u, fk);
                    }
                    if (!threadIdx.x) sAux[2] = 0u;
                    __syncthreads();
#pragma unroll 1
                    for (;;)
                    {
                        {
                            const unsigned dr = parked(sAux[2]);
                            const bool sm2 = parked(sAux[1]) != 0u;
                            if (dr >= (sm2 ? table.width : 1u)) break;
                            const unsigned tCur = parked(sAux[0]), mcCur = maxChunks();
                            const unsigned r = sm2 ? ((tCur / mcCur) * table.width + dr)
                                : (shardRows() ? (tCur / mcCur) : (tCur % rows));
                            const unsigned firstKey = sm2 ? ((tCur % mcCur) * kKeysPerTask)
                                : (shardRows() ? ((tCur % mcCur) * kKeysPerTask) : (own() + (tCur / rows) * stride()));
                            const unsigned visible = visibleKeys(r);
                            if (!threadIdx.x)
                            {
                                sAux[3] = firstKey < visible ? (r + 1u) : 0u;
                                sAux[4] = firstKey;
                                sAux[5] = visible;
                                sAux[6] = (sm2 || shardRows() || firstKey + stride() >= visible) ? 1u : 0u;
                            }
                            __syncthreads();
                            if (firstKey < visible)
                            {
                                if (!sm2)
                                {
                                    if constexpr (Seats)
                                    {
                                        if (shardRows() || r == first(r) || firstKey + kKeysPerTask > at(first(r)) / 4u) stageOwn(r, firstKey);
                                    }
                                    else if (shardRows() || !r)
                                    {
                                        if (shardRows() || firstKey != own() || !early) stage(firstKey);
                                    }
                                }
                                if (sm2 || shardRows() || firstKey == own()) all.phase(r).await(IndexHeads, indexHeads);
                            }
                        }
                        if (const unsigned r1 = parked(sAux[3]); r1)
                        {
                            scoreWide(indexerOf(indexer, all[r1 - 1u]), all[r1 - 1u].partial, parked(sAux[5]), parked(sAux[4]), bank);
                            if (parked(sAux[6])) all.phase(parked(sAux[3]) - 1u).arrive(Scores);
                        }
                        if (!threadIdx.x) sAux[2] = parked(sAux[2]) + 1u;
                        __syncthreads();
                    }
                    if (!threadIdx.x) sAux[0] = parked(sAux[0]) + ((parked(sAux[1]) || shardRows()) ? scorers() : 1u);
                    __syncthreads();
                }
                if (b() == 1u && !threadIdx.x) banks[0].discarded[254] = preNowNs();
            }
            else
            {
#pragma unroll 1
                for (unsigned firstKey = own(); firstKey < mostKeys(); firstKey += stride())
                {
                    if (!Seats && (firstKey != own() || !early)) stage(firstKey);
#pragma unroll 1
                    for (unsigned r = 0; r < rows; ++r)
                    {
                        const unsigned visible = visibleKeys(r);
                        if (firstKey >= visible) continue;
                        if constexpr (Seats) stageOwn(r, firstKey);
                        if (firstKey == own()) all.phase(r).await(IndexHeads, indexHeads);
                        scoreWide(indexerOf(indexer, all[r]), all[r].partial, visible, firstKey, bank);
                        if (firstKey + stride() >= visible) all.phase(r).arrive(Scores);
                    }
                }
            }
        }
        if ((Wide ? lentUnit() : holder()) < heads * rows)
        {
            const unsigned hu = Wide ? lentUnit() : holder(), hStride = Wide ? lentTotal() : roles().query;
            all.common().await(QueryB, Schedule::kQueryPanels);
#pragma unroll 1
            for (unsigned htask = hu; htask < heads * rows; htask += hStride)
            {
                const unsigned row = htask / heads, task = htask % heads;
                const auto head = fixedHead<512, true, ActivationQuant::None>(headOf(args.queryFinish, all[row], all[row].query));
                const HeadConstants constants = headConstants(head);
                finishHead(head, task, constants, scratch.head);
                splitQueryHead(attentionOf(sparseArgs.attention, all[row]), task, scratch.head);
                all.phase(row).arrive(Heads);
            }
            if constexpr (Wide)
                if (!hu && !threadIdx.x) banks[0].discarded[245] = preNowNs();
        }
        // ---- Wide CSA (scoring) compressor state projections (CompKV + CompScore, 2048 cols) shared across all row + non-reserved holder blocks
        const auto compBlocks = [&] { return (Wide && Selected && scoring()) ? (flow::again(parked(frame.grid)) - roles().early - Jobs::kReserved) : stateBlocks(); };
        if constexpr (Wide && Selected)
        {
            if (scoring())
            {
                const auto compUnit = [&] {
                    const unsigned bb = flow::again(b()), ear = roles().early, fj = roles().firstJob();
                    return bb < ear ? RowsSchedule::kNone
                        : (bb < fj ? (bb - ear) : (bb < fj + Jobs::kReserved ? RowsSchedule::kNone : (bb - ear - Jobs::kReserved)));
                };
                if (compUnit() != RowsSchedule::kNone)
                {
                    if (const CompStateMatrices matrices{args}; matrices.count())
                    {
                        __syncthreads();
                        held::planTeams(matrices, teams, compUnit(), compBlocks());
                        held::preloadTeams<8>(matrices, teams);
                        if (flow::again(b()) >= roles().early + RowsSchedule::kHolders)
                        {
                            if (const unsigned r = held::thread(); r < rows) (void)awaitArrival(all, r, RowInputs::kQueryA);
                            __syncthreads();
                        }
                        projectTeamsRows<1, 3u, 2u>(matrices, teams, rows, packedHiddenA,
                            [&](unsigned r, unsigned entry, float sum) { all[r].normal[matrices.index(entry & 15u)][entry >> 16] = sum; },
                            [&](unsigned r, unsigned) { all.phase(r).arriveLane(States); });
                        if (!compUnit() && !threadIdx.x) banks[0].discarded[247] = preNowNs();
                    }
                }
            }
        }
        // ---- work beside the critical path
        const auto mainState = [&](unsigned r) {
            if constexpr (Seats) return seatStateOf(args.compressedAttention, all[r], all[r].compressorKV, all[r].compressorScore, table.seats.attention, parked(frame.seat[r]), at(r));
            else return stateOf(args.compressedAttention, all[r], all[r].compressorKV, all[r].compressorScore);
        };
        const auto indexState = [&](unsigned r) {
            if constexpr (Seats) return seatStateOf(args.compressedIndexer, all[r], all[r].indexerKV, all[r].indexerScore, table.seats.indexer, parked(frame.seat[r]), at(r));
            else return stateOf(args.compressedIndexer, all[r], all[r].indexerKV, all[r].indexerScore);
        };
        const auto mainBanks = [&](unsigned r) { return seatBanksOf(args.compressedAttention, all[r], all[r].compressorKV, all[r].compressorScore, table.seats.attention); };
        const auto indexBanks = [&](unsigned r) { return seatBanksOf(args.compressedIndexer, all[r], all[r].indexerKV, all[r].indexerScore, table.seats.indexer); };
        const auto doBeside = [&](unsigned job) {
            __syncthreads();
            if (job >= Jobs::Late && job < Jobs::Late + (Wide ? kMaxRows : rows))
            {
                const auto runLate = [&](unsigned r) {
                    residual::finish(readOf(args, all[r]), banks[r].residual, all.tag(r), all[r].mixes, *reinterpret_cast<float (*)[8][256]>(storage));
                    // Every partial has arrived, so every worker of this row has received its columns.
                    if (all[r].priorSum.endpoints) ::llaminar2::cuda::inline_rank_sum::retire(all[r].priorSum, args.priorFFN.write.hidden);
                    // The readers of the hidden row and of query A normalize them themselves; the declared outputs follow here.
                    all.phase(r).await(Hidden, residual::kWorkers);
                    residual::publishHidden(readOf(args, all[r]), banks[r].residual, scratch.head.sum);
                    all.common().await(QueryB, Schedule::kQueryPanels);
                    if (Selected && scoring()) all.common().await(IndexQuery, Schedule::kIndexPanels); // One after the other: nobody waits here, and awaitBoth() needs one more register.
                    cuda_detail::executeHeadNormRopeTile(headOf(args.queryBottleneck, all[r], all[r].normal[0]), 0, scratch.head);
                };
                if constexpr (Wide)
                {
#pragma unroll 1
                    for (unsigned r = job - Jobs::Late; r < rows; r += kMaxRows) runLate(r);
                }
                else runLate(job - Jobs::Late);
            }
            else if ((job == Jobs::State || (Wide && Selected && Seats && job >= Jobs::First + kMaxRows && job < Jobs::First + 2u * kMaxRows - 1u)) && compressed())
            {
                if constexpr (Selected && Seats)
                {
                    if constexpr (Wide)
                    {
                        const unsigned lane = job == Jobs::State ? 0u : (job - (Jobs::First + kMaxRows) + 1u);
                        if (!wideSplitMainState())
                            commitSeatsStrided<512, CompressedStream::Attention, IndexerStorage::MXFP4>(all, table.seats.attention, at, mainBanks, mainState, completes,
                                [&](unsigned r) { all.phase(r).await(States, compBlocks()); }, [&](unsigned r) { all.phase(r).arrive(EntryReady); }, scratch.compressor, lane, kMaxRows);
                        else
                        {
                            foldSeatsStrided<512, CompressedStream::Attention, IndexerStorage::MXFP4>(all, table.seats.attention, at, mainBanks, completes,
                                [&](unsigned r) { all.phase(r).await(States, compBlocks()); }, [&](unsigned r) { all.phase(r).arrive(EntryReady); }, scratch.compressor, lane, kMaxRows);
                            __syncthreads();
                        }
                    }
                    else
                    {
                        foldSeats<512, CompressedStream::Attention, IndexerStorage::MXFP4>(all, table.seats.attention, at, mainBanks, completes,
                            [&](unsigned r) { all.phase(r).await(States, compBlocks()); }, [&](unsigned r) { all.phase(r).arrive(EntryReady); }, scratch.compressor);
                        if (!wideSplitMainState())
#pragma unroll 1
                            for (unsigned r = 0u; r < rows; ++r)
                                carryRow<512, CompressedStream::Attention, IndexerStorage::MXFP4>(0u, int(at(r)), [&](unsigned) { return mainState(r); },
                                    [&](unsigned) { all.phase(r).await(States, compBlocks()); });
                        __syncthreads();
                    }
                }
                else if constexpr (Selected)
                    commitRows<512, CompressedStream::Attention, IndexerStorage::MXFP4>(rows, int(start()),
                        [&](unsigned r) { return stateOf(args.compressedAttention, all[r], all[r].compressorKV, all[r].compressorScore); }, completes,
                        [&](unsigned r) { all.phase(r).await(States, compBlocks()); }, [&](unsigned r) { all.phase(r).arrive(EntryReady); }, banks[0].discarded,
                        scratch.compressor);
                else
                {
#pragma unroll 1
                    for (unsigned r = 0; r < rows; ++r)
                    {
                        const auto state = mainState(r);
                        const unsigned position = at(r);
                        all.phase(r).await(States, compBlocks());
                        if (position / 128u >= unsigned(state.pool.geometry.poolRows)) cuda_detail::invalidDeviceState();
                        if (completes(r))
                        {
                            all.phase(r).arrive(Carry); // The rows before this one are in the carry.
                            all.phase(r).await(Fold, Jobs::kFolds);
                            finishInterval(state, position, banks[r].folded, scratch.compressor);
                        }
                        cuda_detail::writeCompressorCurrentCarry(intervalPool(state), state.stateKV, state.stateScore, int(position));
                        __syncthreads();
                        if (completes(r)) all.phase(r).arrive(EntryReady);
                    }
                }
            }
            else if constexpr (Selected)
            {
                if (Seats && (job == Jobs::IndexState || (Wide && job >= Jobs::First + 2u * kMaxRows - 1u && job < Jobs::First + 3u * kMaxRows - 2u)) && !RowsSchedule::sharesLateIndex(rows, scoring()))
                {
                    if constexpr (Wide)
                    {
                        const unsigned lane = job == Jobs::IndexState ? 0u : (job - (Jobs::First + 2u * kMaxRows - 1u) + 1u);
                        commitSeatsStrided<128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(all, table.seats.indexer, at, indexBanks, indexState, completes,
                            [&](unsigned r) { all.phase(r).await(IndexState, indexStateBlocks()); }, [&](unsigned r) { all.phase(r).arrive(IndexCommit); }, scratch.compressor, lane, kMaxRows);
                    }
                    else
                        commitSeats<128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(all, table.seats.indexer, at, indexBanks, indexState, completes,
                            [&](unsigned r) { all.phase(r).await(IndexState, indexStateBlocks()); }, [&](unsigned r) { all.phase(r).arrive(IndexCommit); }, scratch.compressor);
                }
                else if (job == Jobs::IndexState && !RowsSchedule::sharesLateIndex(rows, scoring())) // Otherwise see lateIndexJob().
                    commitRows<128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(rows, int(start()),
                        [&](unsigned r) { return stateOf(args.compressedIndexer, all[r], all[r].indexerKV, all[r].indexerScore); }, completes,
                        [&](unsigned r) { all.phase(r).await(IndexState, indexStateBlocks()); }, [&](unsigned r) { all.phase(r).arrive(IndexCommit); }, banks[0].discarded,
                        scratch.compressor);
                else if (job >= Jobs::First && job - Jobs::First < (Wide ? kMaxRows : rows))
                {
                    const auto runPick = [&](unsigned r) {
                        const unsigned visible = visibleKeys(r), topK = unsigned(indexer.topK);
                        const auto own = indexerOf(indexer, all[r]);
                        if (visible > topK && visible <= shortlist::kMaxKeys)
                        {
                            auto &bank = *reinterpret_cast<shortlist::LeaderBank *>(storage);
                            shortlist::prepare(bank);
                            all.phase(r).await(Scores, busyScorers(visible));
                            shortlist::choose(visible, topK, all.tag(r), own.scores, own.selected, banks[r].shortlist, bank,
                                              [](float v) { return cuda_detail::orderedKey(v); }, [&] { all.phase(r).arrive(Picking); });
                        }
                        else
                        {
                            if (visible) all.phase(r).await(Scores, busyScorers(visible));
                            cuda_detail::publishIndexerShortlistRow<IndexerTopKArgs, false, true>(own, 0, 0,
                                static_cast<int>(min((at(r) + 1u) / 4u, static_cast<unsigned>(indexer.poolRows))), true,
                                *reinterpret_cast<cuda_detail::IndexerShortlistScratch *>(storage));
                            all.phase(r).arrive(Picking);
#pragma unroll 1
                            for (unsigned k = threadIdx.x; k < topK; k += 256u) flow::sendWord(banks[r].shortlist + k, all.tag(r), unsigned(own.selected[k]));
                        }
                    };
                    if constexpr (Wide)
                    {
#pragma unroll 1
                        for (unsigned r = job - Jobs::First; r < rows; r += kMaxRows) runPick(r);
                    }
                    else runPick(job - Jobs::First);
                }
            }
            else if (job >= Jobs::First && job < Jobs::kEnd)
            {
#pragma unroll 1
                for (unsigned r = 0; r < rows; ++r)
                    if (completes(r)) // At most one row of a forward, but any row of a serving body.
                    {
                        all.phase(r).await(States, compBlocks());
                        all.phase(r).await(Carry, 1u);
                        foldShare(mainState(r), at(r), job - Jobs::First, Jobs::kFolds,
                                  scratch.seamTile, banks[r].folded);
                        all.phase(r).arrive(Fold);
                    }
            }
            __syncthreads();
        };
        // Output blocks do their single job first. Then all but the reserved ones compute keys and values together with the attention blocks: alone, those needed
        // three waves of value jobs for six rows. No single job waits for keys or values, and the output panel is not needed before the rows are merged.
        if (b() >= roles().attention)
            if (const unsigned job = b() - roles().firstJob(); job < Jobs::kEnd) doBeside(job); // huge for output blocks in front of the first one
        const auto busy = [&] { return (Wide && Selected && scoring()) ? decode_flow::ColumnRange{roles().early, 0u} : (compressed() && !scoring() ? stateRange() : decode_flow::ColumnRange{roles().early, 0u}); };
        const auto worker = [&] { return RowsSchedule::worker(roles(), busy(), b()); };
        {
            // Entries that rows up to r complete in this forward.
            const auto awaitEntries = [&](unsigned r) {
#pragma unroll 1
                for (unsigned j = first(r); j <= r; ++j)
                    if (completes(j)) all.phase(j).await(EntryReady, 1u);
            };
            // With a shortlist, awaitEntries() is left to the caller: only the shortlist tells which task reads a new entry.
            const auto awaitRows = [&](const AttentionPlan &plan, unsigned r, int from, int count) {
                const int last = from + count - 1, raw = plan.strip.raw;
                const unsigned bFirst = Block ? (Seats ? first(r) : 0u) : first(r);
                const unsigned bEnd = Block ? (Seats ? first(r) + rowWidth(r) : rows) : r + 1u;
                if (from < raw && last >= raw - (Block ? int(Seats ? rowWidth(r) : rows) : 1 + int(before(r))))
#pragma unroll 1
                    for (unsigned j = bFirst; j < bEnd; ++j) all.phase(j).await(RawReady, 1u);
                if (Selected && last >= raw) all.phase(r).await(Picking, 1u);
                if (!Selected && last >= plan.strip.live - 1) awaitEntries(r);
            };
            const auto now = [&] { return parked(frame.row); };
            const auto operands = [&] { return attentionOf(sparseArgs.attention, all[now()]); };
            const auto scores = [&] { return sparse::QKWave{all[now()].attention, all[now()].low, heads}; };
            const auto put = [&](unsigned &word, unsigned value) {
                __syncthreads();
                if (!threadIdx.x) word = value;
                __syncthreads();
            };
            const auto plan = [&] { // Eight numbers, cheaper to compute than to keep.
                AttentionPlan p(sparseArgs.attention, int(at(now())), sparseArgs.groups);
                if constexpr (Block) planBlock(p, Seats ? at(first(now())) : start(), Seats ? rowWidth(now()) : rows);
                return p;
            };
            const auto planAt = [&](unsigned r) { return AttentionPlan(sparseArgs.attention, int(at(r)), sparseArgs.groups); };
            const auto seatShareable = [&](unsigned r0, unsigned rw) {
                if constexpr (!Wide || Block || !Seats) return false;
                else
                {
                    if (rw <= 1u || (Selected && scoring())) return false;
                    const unsigned rLast = r0 + rw - 1u;
                    if (at(r0) < 127u && at(rLast) >= 128u) return false;
                    const AttentionPlan p0 = planAt(r0), pLast = planAt(rLast);
                    return p0.strip.tiles == pLast.strip.tiles && p0.strip.per == pLast.strip.per &&
                           p0.chunks == pLast.chunks && p0.waves() == pLast.waves();
                }
            };
            // Jobs are dealt out over all attention blocks in this order: for every wave the key tasks of all rows, then their value tasks; the merges come last.
            // A job waits for earlier ones only, so blocks that take their jobs in this order never wait for each other in a circle.
            const auto blocks = [&] { return RowsSchedule::workers(roles(), busy()); };
            const auto wave = [&] { return Selected ? 0 : int(parked(frame.wave)); }; // A layer with a shortlist has one wave.
            const auto turn = [&](unsigned firstJob) { return (worker() + blocks() - firstJob % blocks()) % blocks(); }; // First task of this block, if the row has that many.
            const auto scored = [&] { // Key tasks of this row up to this wave.
                const auto p = plan();
                unsigned n = p.tasks(0);
#pragma unroll 1
                for (int w = 1; w <= wave(); ++w) n += p.tasks(10 * w);
                return n;
            };
            if (worker() != RowsSchedule::kNone)
            {
                if constexpr (Wide && Block && Seats)
                {
                    // Draft block seats: every row in a seat shares identical committed+block KV slots and waves() == 1.
                    put(frame.dealt, 0u);
#pragma unroll 1
                    for (put(frame.row, 0u); now() < rows; put(frame.row, now() + rowWidth(now())))
                    {
                        if (plan().waves() != 1 || plan().strip.pv > kValueBlocks) cuda_detail::invalidDeviceState();
                        auto &bank = *reinterpret_cast<cuda_detail::SparsePartitionScratch *>(storage);
                        int *const slots = reinterpret_cast<int *>(storage + decode_flow::kSharedBytes) - 16;
                        static_assert(sizeof(bank) <= kKeptAt);
                        const unsigned rw = rowWidth(now()), tasks0 = plan().tasks(0);
#pragma unroll 1
                        for (unsigned job = turn(parked(frame.dealt)); job < tasks0; job += blocks())
                        {
                            const unsigned task = plan().task(job, 0);
                            const int tile = task / plan().strip.groups;
                            awaitRows(plan(), now(), tile * 16, 16);
                            fetchRowSlots<false, true>(plan().strip, rw, now(), plan().position, tile * 16, 16, banks[now()].shortlist, all.tag(now()), slots);
                            stageKeys<true, true>(sparseArgs.attention, all, now(), slots[threadIdx.x & 15u], bank.keys[threadIdx.x >> 5]);
                            __syncthreads();
#pragma unroll 1
                            for (unsigned dr = 0; dr < rw; ++dr)
                            {
                                const unsigned r = now() + dr;
                                if (dr) __syncthreads();
                                all.phase(r).await(Heads, heads);
                                multiplyKeys(attentionOf(sparseArgs.attention, all[r]), plan().strip, task, bank,
                                    sparse::QKWave{all[r].attention, all[r].low, heads}, job, Results{banks[r].discarded, true});
                                all.phase(r).arrive(Logits);
                            }
                        }
                        put(frame.dealt, (parked(frame.dealt) + tasks0) % blocks());
                    }
                    if (!worker() && !threadIdx.x) banks[0].discarded[248] = preNowNs();
                    put(frame.values, parked(frame.dealt));
#pragma unroll 1
                    for (put(frame.row, 0u); now() < rows; put(frame.row, now() + rowWidth(now())))
                    {
                        const unsigned pvTotal = unsigned(plan().strip.pv), rw = rowWidth(now());
                        const unsigned task = turn(parked(frame.values));
                        put(frame.values, (parked(frame.values) + pvTotal) % blocks());
                        if (task < pvTotal)
                        {
                            auto &bank = *reinterpret_cast<ValueBank *>(storage);
                            awaitRows(plan(), now(), 0, plan().strip.live);
                            stageValueRows<false, true, true>(sparseArgs.attention, all, now(), 0u, plan(), task, 0, bank);
#pragma unroll 1
                            for (unsigned dr = 0; dr < rw; ++dr)
                            {
                                const unsigned r = now() + dr;
                                if (dr) __syncthreads();
                                all.phase(r).await(Logits, plan().tasks(0));
                                float m = 0.f, l = 0.f, o[4] = {};
                                multiplyValues(attentionOf(sparseArgs.attention, all[r]), plan(), task, 0, bank,
                                    sparse::QKWave{all[r].attention, all[r].low, heads}, m, l, o, Results{banks[r].discarded, true});
                                all.phase(r).arrive(Values);
                            }
                        }
                    }
                    if (!worker() && !threadIdx.x) banks[0].discarded[249] = preNowNs();
                }
                else if constexpr (Wide && !Block)
                {
                    // frame.inverse[0..39] is dead after state projections; park ALL QK/PV loop state here for 0 B spills.
                    unsigned *const aux = reinterpret_cast<unsigned *>(frame.inverse);
                    const auto scoredAt = [&](const AttentionPlan &p) {
                        unsigned n = p.tasks(0);
#pragma unroll 1
                        for (int w = 1; w <= wave(); ++w) n += p.tasks(10 * w);
                        return n;
                    };
                    if constexpr (!Selected)
                    {
                        put(frame.row, flow::again(rows) - 1u);
                        put(frame.waves, unsigned(plan().waves()));
                        if constexpr (Seats)
                        {
#pragma unroll 1
                            for (put(frame.row, 0u); now() < rows; put(frame.row, now() + 1u)) put(frame.waves, max(parked(frame.waves), unsigned(plan().waves())));
                        }
                    }
                    put(frame.dealt, 0u);
#pragma unroll 1
                    for (put(frame.wave, 0u); parked(frame.wave) < (Selected ? 1u : parked(frame.waves)); put(frame.wave, parked(frame.wave) + 1u))
                    {
#pragma unroll 1
                        for (put(frame.row, 0u); now() < rows; put(frame.row, now() + (Seats ? rowWidth(now()) : 1u)))
                        {
                            if (!threadIdx.x)
                            {
                                aux[0] = seatShareable(now(), Seats ? rowWidth(now()) : 1u) ? 1u : 0u;
                                aux[1] = 0u;
                            }
                            __syncthreads();
#pragma unroll 1
                            for (; parked(aux[1]) < (parked(aux[0]) ? 1u : (Seats ? rowWidth(now()) : 1u)); )
                            {
                                {
                                    const bool shared = parked(aux[0]) != 0u;
                                    const unsigned rRef = shared ? (now() + rowWidth(now()) - 1u) : (now() + parked(aux[1]));
                                    const AttentionPlan pRef = planAt(rRef);
                                    if ((Selected && (pRef.position >= sparseArgs.admittedContext || pRef.waves() != 1)) || pRef.strip.pv > kValueBlocks)
                                        cuda_detail::invalidDeviceState();
                                    if (wave() >= pRef.waves())
                                    {
                                        __syncthreads();
                                        if (!threadIdx.x) aux[1] = parked(aux[1]) + 1u;
                                        __syncthreads();
                                        continue;
                                    }
                                    // Seat-shared QK deals 1 head-group per block (4x parallelism, 3 multiplyKeys/blk); unshared deals 1 tile (gs groups).
                                    if (!threadIdx.x)
                                    {
                                        aux[2] = shared ? pRef.tasks(10 * wave()) : (pRef.tasks(10 * wave()) / unsigned(pRef.strip.groups));
                                        aux[3] = turn(parked(frame.dealt));
                                    }
                                    __syncthreads();
                                }
                                auto &bank = *reinterpret_cast<cuda_detail::SparsePartitionScratch *>(storage);
                                int *const slots = reinterpret_cast<int *>(storage + decode_flow::kSharedBytes) - 16;
                                static_assert(sizeof(bank) <= kKeptAt);
#pragma unroll 1
                                for (; parked(aux[3]) < parked(aux[2]); )
                                {
                                    {
                                        unsigned stageKind = 2u; // 0=sameTile, 1=shiftTile, 2=perRow, 3=appendLastRaw
                                        if (parked(aux[0]))
                                        {
                                            const unsigned r0 = now(), rw = rowWidth(r0), rLast = r0 + rw - 1u;
                                            const AttentionPlan p0 = planAt(r0), pLast = planAt(rLast);
                                            const unsigned gs = unsigned(pLast.strip.groups);
                                            const int tile = int(pLast.task(parked(aux[3]), 10 * wave()) / gs);
                                            if (at(r0) >= 127u)
                                            {
                                                if (tile < 8) stageKind = 1u;
                                                else if (p0.strip.live == pLast.strip.live || (tile + 1) * 16 <= p0.strip.live) stageKind = 0u;
                                            }
                                            else if (!Selected && pLast.strip.live == pLast.strip.raw)
                                            {
                                                stageKind = ((tile + 1) * 16 <= p0.strip.raw) ? 0u : 3u;
                                            }
                                            else if (Selected && (tile + 1) * 16 <= p0.strip.raw)
                                            {
                                                stageKind = 0u;
                                            }
                                        }
                                        __syncthreads();
                                        if (!threadIdx.x)
                                        {
                                            aux[4] = stageKind;
                                            aux[5] = 0u;
                                        }
                                        __syncthreads();
                                    }
                                    if (parked(aux[4]) != 2u)
                                    {
                                        const unsigned r0 = now(), rLast = r0 + rowWidth(r0) - 1u;
                                        const unsigned sk = parked(aux[4]);
                                        const unsigned rStage = (sk == 0u && at(r0) >= 127u) ? rLast : r0;
                                        const AttentionPlan pStage = planAt(rStage);
                                        const unsigned gs = unsigned(pStage.strip.groups);
                                        const int tile = int(pStage.task(parked(aux[3]), 10 * wave()) / gs);
                                        const unsigned rAw = sk == 1u ? rLast : rStage;
                                        awaitRows(planAt(rAw), rAw, tile * 16, 16);
                                        fetchRowSlots<Selected, false, true>(pStage.strip, rStage, before(rStage), pStage.position, tile * 16, 16, banks[rStage].shortlist, all.tag(rStage), slots);
                                        if (Selected && sk == 0u && at(r0) >= 127u && __syncthreads_or(slots[threadIdx.x & 15u] >= int(at(r0) / 4u))) awaitEntries(rLast);
                                        stageKeys<Seats, false>(sparseArgs.attention, all, rStage, slots[threadIdx.x & 15u], bank.keys[threadIdx.x >> 5]);
                                        __syncthreads();
                                    }
#pragma unroll 1
                                    for (; parked(aux[5]) < (parked(aux[0]) ? rowWidth(now()) : 1u); )
                                    {
                                        {
                                            const bool shared = parked(aux[0]) != 0u;
                                            const unsigned dr = parked(aux[5]);
                                            const unsigned r = shared ? (now() + dr) : (now() + parked(aux[1]));
                                            const unsigned sk = parked(aux[4]);
                                            if (sk == 1u && dr)
                                            {
                                                const AttentionPlan pr = planAt(r);
                                                const unsigned gs = unsigned(pr.strip.groups);
                                                const int tile = int(pr.task(parked(aux[3]), 10 * wave()) / gs);
                                                const int back = 127 - (tile * 16 + 15);
                                                const int slot15 = back <= int(dr) ? (kForward + int(r) - back) : ~((int(at(r)) - back) & 127);
                                                shiftKeysByOne<Seats, Wide>(sparseArgs.attention, all, r, slot15, bank);
                                            }
                                            else if (sk == 3u && dr)
                                            {
                                                all.phase(r).await(RawReady, 1u);
                                                appendForwardKey<Wide>(all, r, int(at(r) & 15u), bank);
                                            }
                                            else if (sk == 2u)
                                            {
                                                if (dr) __syncthreads();
                                                const AttentionPlan pr = planAt(r);
                                                const unsigned gs = unsigned(pr.strip.groups);
                                                const unsigned jobBase = shared ? parked(aux[3]) : (parked(aux[3]) * gs);
                                                const int tile = int(pr.task(jobBase, 10 * wave()) / gs);
                                                awaitRows(pr, r, tile * 16, 16);
                                                fetchRowSlots<Selected, false, true>(pr.strip, r, before(r), pr.position, tile * 16, 16, banks[r].shortlist, all.tag(r), slots);
                                                if (Selected && __syncthreads_or(slots[threadIdx.x & 15u] >= int((Seats ? at(first(r)) : start()) / 4u))) awaitEntries(r);
                                                stageKeys<Seats, false>(sparseArgs.attention, all, r, slots[threadIdx.x & 15u], bank.keys[threadIdx.x >> 5]);
                                                __syncthreads();
                                            }
                                            else if (dr) __syncthreads();
                                            {
                                                const AttentionPlan pr = planAt(r);
                                                const unsigned gs = unsigned(pr.strip.groups);
                                                const unsigned pvArr = (pr.chunks == 1) ? pr.strip.pv : (pr.strip.pv / gs);
                                                if (!wave()) all.phase(r).await(Heads, heads);
                                                else all.phase(r).await(Values, unsigned(wave()) * pvArr);
                                            }
                                            if (!threadIdx.x) aux[6] = 0u;
                                            __syncthreads();
                                        }
#pragma unroll 1
                                        for (; parked(aux[6]) < (parked(aux[0]) ? 1u : unsigned(sparseArgs.groups)); )
                                        {
                                            const bool shared = parked(aux[0]) != 0u;
                                            const unsigned g = parked(aux[6]);
                                            const unsigned rr = shared ? (now() + parked(aux[5])) : (now() + parked(aux[1]));
                                            const AttentionPlan pr = planAt(rr);
                                            const unsigned gs = unsigned(pr.strip.groups);
                                            const unsigned jobIdx = shared ? parked(aux[3]) : (parked(aux[3]) * gs + g);
                                            const unsigned taskIdx = pr.task(jobIdx, 10 * wave());
                                            multiplyKeys(attentionOf(sparseArgs.attention, all[rr]), pr.strip, taskIdx, bank,
                                                sparse::QKWave{all[rr].attention, all[rr].low, heads}, jobIdx, Results{banks[rr].discarded, true});
                                            if (!shared)
                                            {
                                                __syncthreads();
                                                if (!threadIdx.x) aux[6] = g + 1u;
                                                __syncthreads();
                                            }
                                            else break;
                                        }
                                        all.phase(parked(aux[0]) ? (now() + parked(aux[5])) : (now() + parked(aux[1]))).arrive(Logits);
                                        if (!parked(aux[0])) break;
                                        __syncthreads();
                                        if (!threadIdx.x) aux[5] = parked(aux[5]) + 1u;
                                        __syncthreads();
                                    }
                                    __syncthreads();
                                    if (!threadIdx.x) aux[3] = parked(aux[3]) + blocks();
                                    __syncthreads();
                                }
                                __syncthreads();
                                if (!threadIdx.x)
                                {
                                    frame.dealt = (parked(frame.dealt) + parked(aux[2])) % blocks();
                                    aux[1] = parked(aux[1]) + 1u;
                                }
                                __syncthreads();
                            }
                        }
                        if (!worker() && !threadIdx.x) banks[0].discarded[248] = preNowNs();
                        if (!wave()) put(frame.kept, parked(frame.dealt));
                        put(frame.values, parked(frame.kept));
#pragma unroll 1
                        for (put(frame.row, 0u); now() < rows; put(frame.row, now() + (Seats ? rowWidth(now()) : 1u)))
                        {
                            if (!threadIdx.x)
                            {
                                aux[0] = seatShareable(now(), Seats ? rowWidth(now()) : 1u) ? 1u : 0u;
                                aux[1] = 0u;
                            }
                            __syncthreads();
#pragma unroll 1
                            for (; parked(aux[1]) < (parked(aux[0]) ? 1u : (Seats ? rowWidth(now()) : 1u)); )
                            {
                                {
                                    const bool shared = parked(aux[0]) != 0u;
                                    const unsigned rRef = shared ? (now() + rowWidth(now()) - 1u) : (now() + parked(aux[1]));
                                    const AttentionPlan pRef = planAt(rRef);
                                    const unsigned gs = unsigned(pRef.strip.groups);
                                    const bool splitG = (pRef.chunks == 1) && (gs > 1u);
                                    const unsigned pvJobs = splitG ? pRef.strip.pv : (pRef.strip.pv / gs);
                                    const unsigned stask = turn(parked(frame.values));
                                    __syncthreads();
                                    if (!threadIdx.x)
                                    {
                                        frame.values = (parked(frame.values) + pvJobs) % blocks();
                                        aux[2] = splitG ? (stask & 7u) : stask;
                                        aux[7] = splitG ? (1u + (stask >> 3)) : 0u; // 0 = all groups, 1+g = single group g
                                    }
                                    __syncthreads();
                                    if (stask >= pvJobs || wave() >= pRef.waves())
                                    {
                                        if (!threadIdx.x) aux[1] = parked(aux[1]) + 1u;
                                        __syncthreads();
                                        continue;
                                    }
                                }
                                auto &bank = *reinterpret_cast<ValueBank *>(storage);
                                {
                                    unsigned pvMode = 3u; // 0=allAligned(+appendRaw), 1=shiftRaw(+comp), 2=prefixReuse, 3=perRow, 4=compTail
                                    if (parked(aux[0]))
                                    {
                                        const unsigned r0 = now(), rw = rowWidth(r0), rLast = r0 + rw - 1u;
                                        const AttentionPlan p0 = planAt(r0), pLast = planAt(rLast);
                                        const int firstT = int(parked(aux[2]) >> 3) * pLast.strip.per + 10 * wave();
                                        const int count = min(10, min(pLast.strip.per - 10 * wave(), pLast.strip.tiles - firstT));
                                        if (at(r0) >= 127u)
                                        {
                                            if (firstT < 8) pvMode = 1u;
                                            else if (p0.strip.live == pLast.strip.live || (firstT + count) * 16 <= p0.strip.live) pvMode = 0u;
                                            else pvMode = 4u;
                                        }
                                        else if (!Selected && pLast.strip.live == pLast.strip.raw)
                                            pvMode = 0u;
                                        else
                                            pvMode = 2u;
                                    }
                                    if (!threadIdx.x)
                                    {
                                        aux[4] = pvMode;
                                        aux[5] = 0u;
                                    }
                                    __syncthreads();
                                }
                                if (parked(aux[4]) <= 1u)
                                {
                                    if (parked(aux[4]) == 0u)
                                    {
                                        const unsigned r0 = now(), rLast = r0 + rowWidth(r0) - 1u;
                                        const bool sliding = at(r0) >= 127u;
                                        const unsigned rSt = sliding ? rLast : r0;
                                        const AttentionPlan pSt = planAt(rSt);
                                        const unsigned gs = unsigned(pSt.strip.groups), st = parked(aux[2]);
                                        const unsigned task0 = (st & 7u) + 8u * gs * (st >> 3);
                                        const int firstT = int(st >> 3) * pSt.strip.per + 10 * wave();
                                        const int count = min(10, min(pSt.strip.per - 10 * wave(), pSt.strip.tiles - firstT));
                                        awaitRows(pSt, rSt, firstT * 16, min(count * 16, pSt.strip.live - firstT * 16));
                                        if (Selected && sliding) awaitEntries(rLast);
                                        stageValueRows<Selected, false, Seats>(sparseArgs.attention, all, rSt, before(rSt), pSt, task0, 10 * wave(), bank);
                                    }
                                    else
                                    {
                                        {
                                            const unsigned r0 = now(), rLast = r0 + rowWidth(r0) - 1u;
                                            const AttentionPlan p0 = planAt(r0), pLast = planAt(rLast);
                                            const unsigned gs = unsigned(pLast.strip.groups), st = parked(aux[2]);
                                            const unsigned task0 = (st & 7u) + 8u * gs * (st >> 3);
                                            const int firstT = int(st >> 3) * pLast.strip.per + 10 * wave();
                                            const int count = min(10, min(pLast.strip.per - 10 * wave(), pLast.strip.tiles - firstT));
                                            const int nRaw = min(count, 8 - firstT);
                                            awaitRows(pLast, rLast, firstT * 16, min(count * 16, pLast.strip.live - firstT * 16));
                                            stageValueRowsRange<Selected, false, Seats>(sparseArgs.attention, all, r0, before(r0), p0, task0, 10 * wave(), 0, nRaw, bank);
                                        }
                                        {
                                            const unsigned r0 = now(), rLast = r0 + rowWidth(r0) - 1u;
                                            const AttentionPlan p0 = planAt(r0), pLast = planAt(rLast);
                                            const unsigned gs = unsigned(pLast.strip.groups), st = parked(aux[2]);
                                            const unsigned task0 = (st & 7u) + 8u * gs * (st >> 3);
                                            const int firstT = int(st >> 3) * pLast.strip.per + 10 * wave();
                                            const int count = min(10, min(pLast.strip.per - 10 * wave(), pLast.strip.tiles - firstT));
                                            const int nRaw = min(count, 8 - firstT);
                                            if (nRaw < count)
                                            {
                                                const bool compSame = (p0.strip.live == pLast.strip.live) || ((firstT + count) * 16 <= p0.strip.live);
                                                const unsigned rC = compSame ? rLast : r0;
                                                if (Selected)
                                                {
                                                    if (!compSame) all.phase(rC).await(Picking, 1u);
                                                    awaitEntries(rC);
                                                }
                                                stageValueRowsRange<Selected, false, Seats>(sparseArgs.attention, all, rC, before(rC), planAt(rC), task0, 10 * wave(), nRaw, count, bank);
                                            }
                                        }
                                    }
                                }
#pragma unroll 1
                                for (; parked(aux[5]) < (parked(aux[0]) ? rowWidth(now()) : 1u); )
                                {
                                    {
                                        const bool shared = parked(aux[0]) != 0u;
                                        const unsigned dr = parked(aux[5]);
                                        const unsigned r = shared ? (now() + dr) : (now() + parked(aux[1]));
                                        const unsigned pm = parked(aux[4]);
                                        const unsigned gs = unsigned(sparseArgs.groups), st = parked(aux[2]);
                                        const unsigned task0 = (st & 7u) + 8u * gs * (st >> 3);
                                        if (pm == 0u && dr && at(now()) < 127u)
                                        {
                                            const AttentionPlan pr = planAt(r);
                                            const int firstT = int(st >> 3) * pr.strip.per + 10 * wave();
                                            const int count = min(10, min(pr.strip.per - 10 * wave(), pr.strip.tiles - firstT));
                                            if (firstT + count == pr.strip.tiles)
                                            {
                                                all.phase(r).await(RawReady, 1u);
                                                appendForwardValue<Wide>(all, r, int(task0 & 7u), count - 1, int(at(r) & 15u), bank);
                                            }
                                            else __syncthreads();
                                        }
                                        else if (pm == 1u && dr)
                                        {
                                            __syncthreads();
                                            {
                                                const AttentionPlan p0 = planAt(now());
                                                const int firstT = int(st >> 3) * p0.strip.per + 10 * wave();
                                                const int count = min(10, min(p0.strip.per - 10 * wave(), p0.strip.tiles - firstT));
                                                const int nRaw = min(count, 8 - firstT);
                                                const int back = 127 - ((firstT + nRaw) * 16 - 1);
                                                const int lastSlot = back <= int(dr) ? (kForward + int(r) - back) : ~((int(at(r)) - back) & 127);
                                                shiftValueRawByOne<Seats, Wide>(sparseArgs.attention, all, r, int(task0 & 7u), nRaw, lastSlot, bank);
                                            }
                                            {
                                                const unsigned rr = now() + parked(aux[5]);
                                                const unsigned st2 = parked(aux[2]);
                                                const AttentionPlan p0 = planAt(now()), pLast = planAt(now() + rowWidth(now()) - 1u);
                                                const int firstT = int(st2 >> 3) * p0.strip.per + 10 * wave();
                                                const int count = min(10, min(p0.strip.per - 10 * wave(), p0.strip.tiles - firstT));
                                                const int nRaw = min(count, 8 - firstT);
                                                if (nRaw < count && p0.strip.live != pLast.strip.live && (firstT + count) * 16 > p0.strip.live)
                                                {
                                                    const AttentionPlan pr = planAt(rr);
                                                    const unsigned task2 = (st2 & 7u) + 8u * unsigned(pr.strip.groups) * (st2 >> 3);
                                                    if (Selected)
                                                    {
                                                        all.phase(rr).await(Picking, 1u);
                                                        awaitEntries(rr);
                                                    }
                                                    stageValueRowsRange<Selected, false, Seats>(sparseArgs.attention, all, rr, before(rr), pr, task2, 10 * wave(), count - 1, count, bank);
                                                }
                                            }
                                        }
                                        else if (pm >= 2u)
                                        {
                                            if (dr) __syncthreads();
                                            const AttentionPlan pr = planAt(r);
                                            const int firstT = int(st >> 3) * pr.strip.per + 10 * wave();
                                            const int count = min(10, min(pr.strip.per - 10 * wave(), pr.strip.tiles - firstT));
                                            const int startT = (pm == 2u && dr) ? max(0, min(count, (planAt(now()).strip.raw / 16) - firstT))
                                                : ((pm == 4u && dr) ? (count - 1) : 0);
                                            if (startT < count)
                                            {
                                                awaitRows(pr, r, (firstT + startT) * 16, min((count - startT) * 16, pr.strip.live - (firstT + startT) * 16));
                                                if (Selected && (firstT + count) * 16 > pr.strip.raw) awaitEntries(r);
                                                stageValueRowsRange<Selected, false, Seats>(sparseArgs.attention, all, r, before(r), pr, task0, 10 * wave(), startT, count, bank);
                                            }
                                        }
                                        else if (dr) __syncthreads();
                                        {
                                            const AttentionPlan pr = planAt(r);
                                            all.phase(r).await(Logits, shared ? scoredAt(pr) : (scoredAt(pr) / gs));
                                        }
                                        if (!threadIdx.x) aux[6] = parked(aux[7]) ? (parked(aux[7]) - 1u) : 0u;
                                        __syncthreads();
                                    }
#pragma unroll 1
                                    for (; parked(aux[6]) < (parked(aux[7]) ? parked(aux[7]) : unsigned(sparseArgs.groups)); )
                                    {
                                        float m = 0.f, l = 0.f, o[4] = {};
                                        if constexpr (!Selected)
                                            if (wave())
                                            {
                                                const unsigned rr = parked(aux[0]) ? (now() + parked(aux[5])) : (now() + parked(aux[1]));
                                                const unsigned stNow = parked(aux[2]), gs = unsigned(sparseArgs.groups);
                                                const unsigned gtask = (stNow & 7u) + 8u * gs * (stNow >> 3) + 8u * parked(aux[6]);
                                                reinterpret_cast<KeptValues *>(table.scratch[rr].extraKept[gtask])->load(m, l, o);
                                            }
                                        {
                                            const unsigned rr = parked(aux[0]) ? (now() + parked(aux[5])) : (now() + parked(aux[1]));
                                            const unsigned stNow = parked(aux[2]), gs = unsigned(sparseArgs.groups);
                                            const unsigned gtask = (stNow & 7u) + 8u * gs * (stNow >> 3) + 8u * parked(aux[6]);
                                            multiplyValues(attentionOf(sparseArgs.attention, all[rr]), planAt(rr), gtask, 10 * wave(), bank,
                                                sparse::QKWave{all[rr].attention, all[rr].low, heads}, m, l, o, Results{banks[rr].discarded, true});
                                        }
                                        if constexpr (!Selected)
                                        {
                                            const unsigned rr = parked(aux[0]) ? (now() + parked(aux[5])) : (now() + parked(aux[1]));
                                            if (wave() + 1 < planAt(rr).waves())
                                            {
                                                const unsigned stNow = parked(aux[2]), gs = unsigned(sparseArgs.groups);
                                                const unsigned gtask = (stNow & 7u) + 8u * gs * (stNow >> 3) + 8u * parked(aux[6]);
                                                reinterpret_cast<KeptValues *>(table.scratch[rr].extraKept[gtask])->store(m, l, o);
                                            }
                                        }
                                        __syncthreads();
                                        if (!threadIdx.x) aux[6] = parked(aux[6]) + 1u;
                                        __syncthreads();
                                    }
                                    all.phase(parked(aux[0]) ? (now() + parked(aux[5])) : (now() + parked(aux[1]))).arrive(Values);
                                    if (!parked(aux[0])) break;
                                    __syncthreads();
                                    if (!threadIdx.x) aux[5] = parked(aux[5]) + 1u;
                                    __syncthreads();
                                }
                                __syncthreads();
                                if (!threadIdx.x) aux[1] = parked(aux[1]) + 1u;
                                __syncthreads();
                            }
                        }
                    }
                    if (!worker() && !threadIdx.x) banks[0].discarded[249] = preNowNs();
                }
                else
                {
                    if constexpr (!Selected)
                    {
                        put(frame.row, flow::again(rows) - 1u);
                        put(frame.waves, unsigned(plan().waves())); // No row of one request has more than the last one.
                        if constexpr (Seats)
                        {
#pragma unroll 1
                            for (put(frame.row, 0u); now() < rows; put(frame.row, now() + 1u)) put(frame.waves, max(parked(frame.waves), unsigned(plan().waves())));
                        }
                    }
                    put(frame.dealt, 0u);
#pragma unroll 1
                    for (put(frame.wave, 0u); parked(frame.wave) < (Selected ? 1u : parked(frame.waves)); put(frame.wave, parked(frame.wave) + 1u))
                    {
#pragma unroll 1
                        for (put(frame.row, 0u); now() < rows; put(frame.row, now() + 1u))
                        {
                            if ((Selected && (plan().position >= sparseArgs.admittedContext || plan().waves() != 1)) || plan().strip.pv > kValueBlocks) cuda_detail::invalidDeviceState();
                            if (wave() >= plan().waves()) continue;
                            auto &bank = *reinterpret_cast<cuda_detail::SparsePartitionScratch *>(storage);
                            int *const slots = reinterpret_cast<int *>(storage + decode_flow::kSharedBytes) - 16;
                            static_assert(sizeof(bank) <= kKeptAt);
#pragma unroll 1
                            for (unsigned job = turn(parked(frame.dealt)); job < plan().tasks(10 * wave()); job += blocks())
                            {
                                const unsigned task = plan().task(job, 10 * wave());
                                const int tile = task / plan().strip.groups;
                                awaitRows(plan(), now(), tile * 16, 16);
                                fetchRowSlots<Selected, Block>(plan().strip, Block ? (Seats ? rowWidth(now()) : rows) : now(), Block ? (Seats ? first(now()) : 0u) : before(now()), plan().position, tile * 16, 16, banks[now()].shortlist, all.tag(now()), slots);
                                // Entries from there on are completed by this forward. All other key tasks go on without them.
                                if (Selected && __syncthreads_or(slots[threadIdx.x & 15u] >= int((Seats ? at(first(now())) : start()) / 4u))) awaitEntries(now());
                                stageKeys<Seats, Block>(sparseArgs.attention, all, now(), slots[threadIdx.x & 15u], bank.keys[threadIdx.x >> 5]);
                                __syncthreads();
                                if (!wave()) all.phase(now()).await(Heads, heads);
                                else all.phase(now()).await(Values, unsigned(wave()) * plan().strip.pv); // These scores replace those of the last wave.
                                multiplyKeys(operands(), plan().strip, task, bank, scores(), job, Results{banks[now()].discarded, true});
                                all.phase(now()).arrive(Logits);
                            }
                            put(frame.dealt, (parked(frame.dealt) + plan().tasks(10 * wave())) % blocks());
                        }
                        if (!wave()) put(frame.values, parked(frame.dealt)); // The same in every wave: a value task stays with its block.
                        put(frame.kept, 0u);
#pragma unroll 1
                        for (put(frame.row, 0u); now() < rows; put(frame.row, now() + 1u))
                        {
                            const auto task = [&] { return turn(parked(frame.values) + now() * kValueBlocks); };
                            if (task() >= plan().strip.pv) continue;
                            if (wave() >= plan().waves())
                            {
                                put(frame.kept, parked(frame.kept) + 1u); // Rows can have different numbers of waves. This one keeps its place among the kept values.
                                continue;
                            }
                            auto &bank = *reinterpret_cast<ValueBank *>(storage);
                            const unsigned keptSlot = parked(frame.kept);
                            auto &kept = keptSlot < kKept
                                ? reinterpret_cast<KeptValues *>(storage + kKeptAt)[keptSlot]
                                : *reinterpret_cast<KeptValues *>(table.scratch[now()].extraKept[task()]);
                            float m = 0.f, l = 0.f, o[4] = {};
                            awaitRows(plan(), now(), 0, plan().strip.live);
                            if (Selected) awaitEntries(now()); // A value task reads one slice of every row.
                            stageValueRows<Selected, Block, Seats>(sparseArgs.attention, all, now(), before(now()), plan(), task(), 10 * wave(), bank);
                            all.phase(now()).await(Logits, scored());
                            if (!Selected && wave()) kept.load(m, l, o);
                            multiplyValues(operands(), plan(), task(), 10 * wave(), bank, scores(), m, l, o, Results{banks[now()].discarded, true});
                            if (!Selected && wave() + 1 < plan().waves()) kept.store(m, l, o);
                            all.phase(now()).arrive(Values);
                            put(frame.kept, parked(frame.kept) + 1u);
                        }
                    }
                }
            }
            // The output blocks load their panels now, so only attention blocks merge (preserving row-by-row OutputA pipelining).
            // On Wide, each attention block merges a full 512-dim head at once (2x fewer atomics/expfs/barriers, 0-ULP).
            if (b() < roles().attention)
            {
                if constexpr (Wide)
                {
                    const unsigned totalHeads = rows * heads;
#pragma unroll 1
                    for (unsigned m = b(); m < totalHeads; m += roles().attention)
                    {
                        const unsigned r = m / heads, h = m % heads;
                        const auto op = attentionOf(sparseArgs.attention, all[r]);
                        AttentionPlan p(sparseArgs.attention, int(at(r)), sparseArgs.groups);
                        if constexpr (Block) planBlock(p, Seats ? at(first(r)) : start(), Seats ? rowWidth(r) : rows);
                        const float2 rotation = outputRotation(op, p.position, 1u);
                        const unsigned pvArrivals = (!Block && p.chunks > 1) ? (p.strip.pv / unsigned(p.strip.groups)) : p.strip.pv;
                        all.phase(r).await(Values, unsigned(p.waves()) * pvArrivals);
                        mergeFullHead(op, p.chunks, h, rotation);
                        all.phase(r).arrive(Merged);
                    }
                    if (!b() && !threadIdx.x) banks[0].discarded[250] = preNowNs();
                }
                else
                {
                    const unsigned totalMerges = rows * halves;
#pragma unroll 1
                    for (unsigned m = b(); m < totalMerges; m += roles().attention)
                    {
                        const unsigned r = m / halves, half = m % halves;
                        const auto op = attentionOf(sparseArgs.attention, all[r]);
                        AttentionPlan p(sparseArgs.attention, int(at(r)), sparseArgs.groups);
                        if constexpr (Block) planBlock(p, Seats ? at(first(r)) : start(), Seats ? rowWidth(r) : rows);
                        const float2 rotation = outputRotation(op, p.position, half);
                        all.phase(r).await(Values, unsigned(p.waves()) * p.strip.pv);
                        mergeHalf(op, p.chunks, half, rotation);
                        all.phase(r).arrive(Merged);
                    }
                }
            }
        }
        if (b() >= roles().attention)
        {
            __syncthreads();
            // ---- low-rank output projection: one panel, all rows
            // Sixteen columns each. The number is computed anew at every use: over the product no register is free for it.
            const auto number = [&] { return b() - roles().attention; };
            const auto block = [&] { return RowInputs::kOutputA + number() / RowsSchedule::kHolders; };
            if constexpr (Wide)
            {
                rows_panel::holdWideAsync(exact.outputA.codes + std::size_t(number()) * held_panel::kBytes, held_panel::kRows, panel);
                constexpr unsigned kBlock = Forward<Wide>::kCap;
                if (threadIdx.x == kBlock) panel.peak[kBlock] = block();
                float (&part)[2][8][8][16] = *reinterpret_cast<float (*)[2][8][8][16]>(panel.input);
                const unsigned r0 = number() % RowsSchedule::kHolders;
                const unsigned exponent = held_panel::factor<4096>(exact.outputA, 16u * number());
#pragma unroll 1
                for (unsigned first = 0u; first < rows; first += 8u)
                {
                    if (first + r0 < rows)
                    {
                        const unsigned r = first + r0;
                        all.phase(r).await(Merged, heads);
                        publishStoredInputs(all[r].attention + (number() >> 6) * 4096u, exponent, table.inputs[r], table.scratch[r], block(), all.tag(r), panel);
                    }
                    if (!first) held::awaitAllBut<0>();
                    const unsigned rem = min(8u, rows - first);
                    if (const unsigned dr = threadIdx.x; dr < rem)
                        (void)awaitArrival(all, first + dr, block(), &panel.peak[8u + dr]);
                    __syncthreads();
                    const unsigned buf = (first >> 3) & 1u;
                    {
                        float c0[4], c1[4];
                        rows_panel::multiplyWide8([&](unsigned r, unsigned at) {
                            const unsigned offset = r * unsigned(sizeof(RowScratch)) + unsigned(offsetof(RowScratch, limbs)) + parked(panel.peak[kBlock]) * RowInputs::kBytes + at;
                            return reinterpret_cast<const std::uint8_t *>(all.table.scratch) + std::size_t(offset);
                        }, first, rem, panel, c0, c1);
                        float *const to0 = part[buf][threadIdx.x >> 5][threadIdx.x & 3u] + (threadIdx.x >> 2 & 7u);
                        to0[0] = c0[0] + c0[1];
                        to0[8] = c0[2] + c0[3];
                        float *const to1 = part[buf][threadIdx.x >> 5][4u + (threadIdx.x & 3u)] + (threadIdx.x >> 2 & 7u);
                        to1[0] = c1[0] + c1[1];
                        to1[8] = c1[2] + c1[3];
                    }
                    __syncthreads();
                    if (const unsigned row = threadIdx.x >> 4, column = threadIdx.x & 15u; row < rem)
                    {
                        float q[4];
#pragma unroll
                        for (unsigned j = 0; j < 4; ++j) q[j] = part[buf][2u * j][row][column] + part[buf][2u * j + 1u][row][column];
                        all[first + row].low[16u * number() + column] = ((q[0] + q[1]) + (q[2] + q[3])) * __uint_as_float(parked(panel.peak[8u + row]));
                    }
                    all.phase(first >> 3).arrive(LowRank);
                }
                if (!number() && !threadIdx.x) banks[0].discarded[251] = preNowNs();
            }
            else
            {
                rows_panel::holdWide<2>(exact.outputA.codes + std::size_t(number()) * held_panel::kBytes, held_panel::kRows, panel);
                if (number() % RowsSchedule::kHolders < rows)
                {
                    const unsigned exponent = held_panel::factor<4096>(exact.outputA, 16u * number()), r = number() % RowsSchedule::kHolders;
                    all.phase(r).await(Merged, halves);
                    publishStoredInputs(all[r].attention + (number() >> 6) * 4096u, exponent, table.inputs[r], table.scratch[r], block(), all.tag(r), panel); // the eight heads of this group
                }
                projectRows(all, block(), [](unsigned, const RowInputs::Arrival &) {},
                    [&](unsigned r, unsigned column, float y) { all[r].low[16u * number() + column] = y; }, panel);
                all.common().arrive(LowRank);
            }
        }
        // ---- the ring, behind its last reader: every row is merged before LowRank
        if (!Block && RowsSchedule::ringRow(roles(), b()) < (Wide ? kMaxRows : rows))
        {
            const unsigned r0 = RowsSchedule::ringRow(roles(), b());
            if (r0 < rows)
            {
                all.phase(Wide ? ((rows - 1u) >> 3) : 0u).await(LowRank, kOutputBlocks);
                const auto packRing = [&](unsigned r) {
                    RawStoreArgs raw = after.raw;
                    raw.positions = all[r].position;
                    raw.kv = all[r].normal[1];
                    if constexpr (Seats) raw.ring = ringOf(all, raw.window, r);
                    cuda_detail::packRawRingRow(raw, 0, int(at(r)), reinterpret_cast<PreSumOutputScratch *>(storage)->raw);
                };
                if constexpr (Wide)
                {
#pragma unroll 1
                    for (unsigned r = r0; r < rows; r += kMaxRows) packRing(r);
                    // Parallel seat-level compressor carry write on post-LowRank blocks with zero OutputB work (hidden behind OutputB!).
                    if constexpr (Selected && Seats)
                    {
                        if (wideSplitMainState())
                        {
                            unsigned seatIdx = 0u;
#pragma unroll 1
                            for (unsigned base = 0u; base < rows; )
                            {
                                const unsigned w = rowWidth(base);
                                if (seatIdx % kMaxRows == r0)
                                {
#pragma unroll 1
                                    for (unsigned j = 0u; j < w; ++j)
                                        if (completes(base + j)) all.phase(base + j).await(EntryReady, 1u);
#pragma unroll 1
                                    for (unsigned j = 0u; j < w; ++j)
                                        carryRow<512, CompressedStream::Attention, IndexerStorage::MXFP4>(
                                            0u, int(at(base + j)), [&](unsigned) { return mainState(base + j); },
                                            [&](unsigned) { all.phase(base + j).await(States, compBlocks()); });
                                }
                                base += w;
                                ++seatIdx;
                            }
                        }
                    }
                }
                else packRing(r0);
                __syncthreads();
            }
        }
        // Without scores nobody in this grid reads the state of the index. Committed among the first jobs, it would delay the low-rank panel of that block, and all wait for it.
        if constexpr (Selected)
            if (const unsigned late = RowsSchedule::lateIndexJob(roles(), b()); RowsSchedule::sharesLateIndex(rows, scoring()) && late <= (Wide ? kMaxRows : rows))
            {
                __syncthreads();
                std::uint8_t *lateStorage = storage;
                if constexpr (Wide) asm volatile("" : "+l"(lateStorage));
                auto &lateComp = reinterpret_cast<IngressScratch *>(lateStorage)->compressor;
                const auto projected = [&](unsigned r) { all.phase(r).await(IndexState, indexStateBlocks()); };
                if constexpr (Seats && Wide)
                {
                    if (late < kMaxRows)
                        commitSeatsStrided<128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(all, table.seats.indexer, at, indexBanks, indexState, completes,
                            projected, [](unsigned) {}, lateComp, late, kMaxRows);
                }
                else if (Seats && !late)
                    foldSeats<128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(all, table.seats.indexer, at, indexBanks, completes, projected,
                        [&](unsigned r) { all.phase(r).arrive(IndexCommit); }, lateComp);
                else if (!late)
                    foldRows<128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(rows, int(start()), indexState, completes, projected,
                        [&](unsigned r) { all.phase(r).arrive(IndexCommit); }, false, banks[0].discarded, lateComp);
                else
                {
                    // The folds read the old state.
#pragma unroll 1
                    for (unsigned r = 0; r < rows; ++r)
                        if (completes(r)) all.phase(r).await(IndexCommit, 1u);
                    const auto doCarry = [&](unsigned r) {
                        if constexpr (Seats)
                            carryRow<128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(0u, int(at(r)), [&](unsigned) { return indexState(r); },
                                [&](unsigned) { projected(r); });
                        else carryRow<128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(r, int(start()), indexState, projected);
                    };
                    if constexpr (Wide)
                    {
#pragma unroll 1
                        for (unsigned r = late - 1u; r < rows; r += kMaxRows) doCarry(r);
                    }
                    else doCarry(late - 1u);
                }
                __syncthreads();
            }
        // ---- output projection
        if constexpr (Wide)
        {
            const unsigned splitCol = min(roles().attention, 256u) & ~7u;
            const unsigned helperLimit = roles().grid > 2u * kMaxRows + 1u ? roles().grid - 2u * kMaxRows - 1u : 256u;
            if (b() < 256u)
            {
                __syncthreads();
                if (!b() && !threadIdx.x) banks[0].discarded[252] = preNowNs();
                const unsigned ownFirst = 16u * b();
                const unsigned blk = RowInputs::kOutputB + (ownFirst >> 7);
                rows_panel::holdWideAsync(exact.outputB.codes + std::size_t(ownFirst) * 4096u, 64u, panel);
                constexpr unsigned kBlock = Forward<Wide>::kCap;
                if (threadIdx.x == kBlock) panel.peak[kBlock] = blk;
                float (&part)[2][8][8][16] = *reinterpret_cast<float (*)[2][8][8][16]>(panel.input);
                const unsigned r0 = b() & 7u;
                const unsigned exponent = held_panel::factor<4096>(exact.outputB, ownFirst);
                if (b() < splitCol)
                {
#pragma unroll 1
                    for (unsigned first = 0u; first < rows; first += 8u)
                    {
                        if (first + r0 < rows)
                        {
                            const unsigned r = first + r0;
                            all.phase(first >> 3).await(LowRank, kOutputBlocks);
                            publishStoredInputs(all[r].low, exponent, table.inputs[r], table.scratch[r], blk, all.tag(r), panel);
                        }
                        if (!first) held::awaitAllBut<0>();
                        const unsigned rem = min(8u, rows - first);
                        if (const unsigned dr = threadIdx.x; dr < rem)
                            (void)awaitArrival(all, first + dr, blk, &panel.peak[8u + dr]);
                        __syncthreads();
                        const unsigned buf = (first >> 3) & 1u;
                        {
                            float c0[4], c1[4];
                            rows_panel::multiplyWide8([&](unsigned r, unsigned at) {
                                const unsigned offset = r * unsigned(sizeof(RowScratch)) + unsigned(offsetof(RowScratch, limbs)) + parked(panel.peak[kBlock]) * RowInputs::kBytes + at;
                                return reinterpret_cast<const std::uint8_t *>(all.table.scratch) + std::size_t(offset);
                            }, first, rem, panel, c0, c1);
                            float *const to0 = part[buf][threadIdx.x >> 5][threadIdx.x & 3u] + (threadIdx.x >> 2 & 7u);
                            to0[0] = c0[0] + c0[1];
                            to0[8] = c0[2] + c0[3];
                            float *const to1 = part[buf][threadIdx.x >> 5][4u + (threadIdx.x & 3u)] + (threadIdx.x >> 2 & 7u);
                            to1[0] = c1[0] + c1[1];
                            to1[8] = c1[2] + c1[3];
                        }
                        __syncthreads();
                        if (const unsigned row = threadIdx.x >> 4, number = threadIdx.x & 15u; row < rem)
                        {
                            float q[4];
#pragma unroll
                            for (unsigned j = 0; j < 4; ++j) q[j] = part[buf][2u * j][row][number] + part[buf][2u * j + 1u][row][number];
                            const unsigned column = 16u * b() + number;
                            const float y = ((q[0] + q[1]) + (q[2] + q[3])) * __uint_as_float(parked(panel.peak[8u + row]));
                            const auto &to = all[first + row].outputSum;
                            all[first + row].output[column] = y;
                            if (to.endpoints) ::llaminar2::cuda::inline_rank_sum::send(to, column, y, ::llaminar2::cuda::inline_rank_sum::epochOf(to, column));
                        }
                    }
                }
                else
                {
                    const bool hasHelper = (256u + (b() - splitCol)) < helperLimit;
                    const unsigned step = hasHelper ? 16u : 8u;
#pragma unroll 1
                    for (unsigned r = r0; r < rows; r += step)
                    {
                        all.phase(r >> 3).await(LowRank, kOutputBlocks);
                        publishStoredInputs(all[r].low, exponent, table.inputs[r], table.scratch[r], blk, all.tag(r), panel);
                    }
                    held::awaitAllBut<0>();
                    if (const unsigned r = threadIdx.x; r < rows)
                        (void)awaitArrival(all, r, blk, &panel.peak[r]);
                    __syncthreads();
#pragma unroll 1
                    for (unsigned first = 0u; first < rows; first += 8u)
                    {
                        const unsigned rem = min(8u, rows - first);
                        const unsigned buf = (first >> 3) & 1u;
                        {
                            float c0[4], c1[4];
                            rows_panel::multiplyWide8([&](unsigned r, unsigned at) {
                                const unsigned offset = r * unsigned(sizeof(RowScratch)) + unsigned(offsetof(RowScratch, limbs)) + parked(panel.peak[kBlock]) * RowInputs::kBytes + at;
                                return reinterpret_cast<const std::uint8_t *>(all.table.scratch) + std::size_t(offset);
                            }, first, rem, panel, c0, c1);
                            float *const to0 = part[buf][threadIdx.x >> 5][threadIdx.x & 3u] + (threadIdx.x >> 2 & 7u);
                            to0[0] = c0[0] + c0[1];
                            to0[8] = c0[2] + c0[3];
                            float *const to1 = part[buf][threadIdx.x >> 5][4u + (threadIdx.x & 3u)] + (threadIdx.x >> 2 & 7u);
                            to1[0] = c1[0] + c1[1];
                            to1[8] = c1[2] + c1[3];
                        }
                        __syncthreads();
                        if (const unsigned row = threadIdx.x >> 4, number = threadIdx.x & 15u; row < rem)
                        {
                            float q[4];
#pragma unroll
                            for (unsigned j = 0; j < 4; ++j) q[j] = part[buf][2u * j][row][number] + part[buf][2u * j + 1u][row][number];
                            const unsigned column = 16u * b() + number;
                            const float y = ((q[0] + q[1]) + (q[2] + q[3])) * __uint_as_float(parked(panel.peak[first + row]));
                            const auto &to = all[first + row].outputSum;
                            all[first + row].output[column] = y;
                            if (to.endpoints) ::llaminar2::cuda::inline_rank_sum::send(to, column, y, ::llaminar2::cuda::inline_rank_sum::epochOf(to, column));
                        }
                    }
                }
                __syncthreads();
            }
            else if (b() < helperLimit && b() - 256u < 256u - splitCol)
            {
                __syncthreads();
                const unsigned targetB = splitCol + (b() - 256u);
                const unsigned ownFirst = 16u * targetB;
                const unsigned blk = RowInputs::kOutputB + (ownFirst >> 7);
                const unsigned r0 = (targetB & 7u) + 8u;
                const unsigned exponent = held_panel::factor<4096>(exact.outputB, ownFirst);
#pragma unroll 1
                for (unsigned r = r0; r < rows; r += 16u)
                {
                    all.phase(r >> 3).await(LowRank, kOutputBlocks);
                    publishStoredInputs(all[r].low, exponent, table.inputs[r], table.scratch[r], blk, all.tag(r), panel);
                }
                __syncthreads();
            }
        }
        else
        {
            const auto own = [&] { return roles().outputColumns(b()); }; // Computed anew like the numbers above.
            if (own().count)
            {
                __syncthreads();
                const auto block = [&] { return RowInputs::kOutputB + own().first / 128u; };
                {
                    const auto *const codes = exact.outputB.codes + std::size_t(own().first) * 4096u;
                    if (b() < roles().attention) rows_panel::holdWide<4>(codes, 64u, panel);
                    else rows_panel::holdWide<8>(codes, 32u, panel);
                }
                if (RowsSchedule::outputProducer(roles(), b()) < rows)
                {
                    const unsigned exponent = held_panel::factor<4096>(exact.outputB, own().first), r = RowsSchedule::outputProducer(roles(), b());
                    all.common().await(LowRank, kOutputBlocks);
                    publishStoredInputs(all[r].low, exponent, table.inputs[r], table.scratch[r], block(), all.tag(r), panel);
                }
                projectRows(all, block(), [](unsigned, const RowInputs::Arrival &) {}, [&](unsigned r, unsigned number, float y) {
                    const auto mine = own();
                    if (number < mine.count) // Half a panel leaves the other half of the product unused.
                    {
                        const unsigned column = mine.first + number;
                        const auto &to = all[r].outputSum;
                        all[r].output[column] = y;
                        if (to.endpoints) ::llaminar2::cuda::inline_rank_sum::send(to, column, y, ::llaminar2::cuda::inline_rank_sum::epochOf(to, column));
                    }
                }, panel);
                __syncthreads();
            }
        }
        if (!b())
        {
            if constexpr (Wide)
                if (!threadIdx.x) banks[0].discarded[253] = preNowNs();
            all.phase(0).await(Opened, parked(frame.grid)); // Every block has read the launch numbers.
            if (const unsigned r = threadIdx.x; r < rows) all.phase(r).closeLane();
        }
        if constexpr (Wide)
            if (!threadIdx.x)
                atomicMax(reinterpret_cast<unsigned long long *>(&banks[0].discarded[255]),
                    ((static_cast<unsigned long long>(preNowNs()) & 0x001FFFFFFFFFFFFFULL) << 10) | static_cast<unsigned long long>(b()));
    }
}
#endif

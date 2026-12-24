/** @file CUDADeepSeekV4PreAttentionRowsFlow.cuh
 * @brief The pre-attention dataflow for the one to six rows of one grouped target forward, in one launch.
 *
 * A verifier row is an ordinary decode row at the next position. This kernel runs the jobs of CUDADeepSeekV4PreAttentionFlow.cuh for all rows
 * and keeps their chains and folds, so every row gets the bits of serial decode. The rows share the memory traffic: a block holds the weights
 * of a few columns and applies them to one row after the other before it loads the next ones. No value lives in a register across rows.
 *
 *   early blocks   normalized rows, raw rows, index heads and scores
 *   row stream     columns with K = 4096, all rows per filling of the ring
 *   query stream   residual streams first (32 blocks per row), then columns with K = 1024, then the query heads of one row
 *   attention      key and value blocks, row after row
 *   output         low-rank projection, all rows on held weights; at last the output projection on every block
 *
 * Rows of one forward see each other. A row reads the raw keys of the rows before it from their projections, by the rule that serial decode has
 * for its own raw row, and the ring is written after the last reader of the launch. Compressor state is written by one block in row order.
 * Each row has a bank with counters, packets and a launch number of its own: launches of different width share the banks.
 * Included after CUDADeepSeekV4PreAttentionFlow.cuh.
 */
#pragma once
#include "CUDADeepSeekV4PreAttentionFlow.cuh"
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
    };
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
namespace llaminar2::deepseek4::cuda::pre_attention_rows
{
    using namespace pre_attention_flow;
    constexpr unsigned kMaxRows = decode_flow::PreAttentionRowsSchedule::kMaxRows;
    constexpr unsigned Normal = EventCount, Carry = EventCount + 1u, Opened = EventCount + 2u;
    static_assert(Opened < flow::Signals::kEvents);

    /**
     * @brief Numbers that every thread of a block needs again and again, behind the slab of the block. The projections need every register for
     * themselves, so nothing here is kept in one: parked() loads a word anew at every use.
     */
    struct Frame
    {
        unsigned tags[kMaxRows]; ///< Launch number of every bank.
        unsigned block, start;   ///< Number of this block; position of the first row.
        unsigned row;            ///< Row that the attention works on.
        unsigned dealt;          ///< Key blocks: tasks of all rows before, modulo the number of key blocks. They go round without a gap between rows.
        unsigned wave;           ///< Value blocks: wave of ten key tiles per partition.
        unsigned expected;       ///< Value blocks: scores of this row that must have arrived.
    };
    __device__ __forceinline__ unsigned parked(const unsigned &word)
    {
        unsigned v;
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&word))) : "memory");
        return v;
    }

    /** @brief The rows of this launch, their banks and their launch numbers. */
    struct Forward
    {
        const PreAttentionRowTable &table;
        Bank *banks;
        const Frame &frame;
        unsigned rows;
        __device__ __forceinline__ const PreAttentionRow &operator[](unsigned r) const { return table.row[r]; }
        __device__ __forceinline__ unsigned tag(unsigned r) const { return parked(frame.tags[r]); }
        __device__ __forceinline__ flow::Phase phase(unsigned r) const { return {banks[r].signals, tag(r)}; }
    };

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

    // ---------------------------------------------------------------------------------------------- K = 4096
    /**
     * @brief projectTeams() for several rows: all rows use the held columns before their units are loaded anew.
     * @param input input(row, first, x) reads the input values of this thread; `first` marks the first use of the row in this projection.
     * @param publish publish(row, matrix | number << 16, sum). @param done done(row, group) behind the last fold of a group.
     */
    template <unsigned Groups, class Matrices, class Input, class Publish, class Done>
    __device__ __forceinline__ void projectTeamsRows(const Matrices &all, held::TeamScratch &s, unsigned rows, const Input &input, const Publish &publish, const Done &done)
    {
        using held::TeamScratch;
        const unsigned t = held::thread() & 127u, team = held::thread() >> 7;
        unsigned issued = TeamScratch::kUnits;
#pragma unroll 1
        for (unsigned g = 0; g < Groups; ++g)
        {
            const auto before = [&](unsigned who) { return g ? s.end[who][g - 1u] : 0u; };
            const unsigned most = max(s.end[0][g] - before(0u), s.end[1][g] - before(1u));
            unsigned base = 0;
            do
            {
                const unsigned from = before(team) + base, to = min(from + TeamScratch::kRound, s.end[team][g]);
                unsigned last = 0;
                if (from < to)
                {
                    const unsigned entry = s.column[team][to - 1u];
                    last = (entry >> 4 & 31u) + (all(entry & 15u).exponents ? 0u : 1u);
                    held::awaitAllBut(issued - 1u - last);
                }
                __syncthreads();
#pragma unroll 1
                for (unsigned row = 0; row < rows; ++row)
                {
                    float2 x[16];
                    input(row, !g && !base, x);
                    const std::uint8_t *factors = nullptr;
#pragma unroll 1
                    for (unsigned n = from; n < to; ++n)
                    {
                        const unsigned entry = s.column[team][n], unit = entry >> 4 & 31u;
                        const held::Matrix m = all(entry & 15u);
                        const std::uint8_t *const next = m.exponents ? m.exponents + (entry >> 23) * 32u : nullptr;
                        if (next != factors)
                        {
                            held::moveInput<32>(factors, next, t >> 6, [&](unsigned k, float f) {
                                x[k].x *= f;
                                x[k].y *= f;
                            });
                            factors = next;
                        }
                        float even = 0.f, odd = 0.f;
                        if (m.exponents)
                        {
                            const unsigned char *codes = s.ring[team][unit % TeamScratch::kUnits] + 2u * t;
#pragma unroll
                            for (unsigned k = 0; k < 16; ++k)
                            {
                                const float2 w = held::decodeCodes(*reinterpret_cast<const unsigned short *>(codes + 256u * k));
                                even = fmaf(x[k].x, w.x, even);
                                odd = fmaf(x[k].y, w.y, odd);
                            }
                        }
                        else
                        {
#pragma unroll
                            for (unsigned h = 0; h < 2; ++h)
                            {
                                const unsigned *pairs = reinterpret_cast<const unsigned *>(s.ring[team][(unit + h) % TeamScratch::kUnits]) + t;
#pragma unroll
                                for (unsigned k = 0; k < 8; ++k)
                                {
                                    const unsigned pair = pairs[k * 128u];
                                    even = fmaf(x[8u * h + k].x, held::lower(pair), even);
                                    odd = fmaf(x[8u * h + k].y, held::upper(pair), odd);
                                }
                            }
                        }
                        *reinterpret_cast<float2 *>(&s.parts[2u * (n - from) + team][2u * t]) = make_float2(even, odd);
                    }
                    __syncthreads();
                    const unsigned lane = held::thread() & 31u, c = held::thread() >> 5, who = c & 1u, own = before(who) + base + (c >> 1);
                    if (own < s.end[who][g])
                    {
                        const float *p = s.parts[c] + lane;
                        float sum = ((p[0] + p[128]) + (p[64] + p[192])) + ((p[32] + p[160]) + (p[96] + p[224]));
#pragma unroll
                        for (int stride = 16; stride; stride >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, stride);
                        if (!lane)
                        {
                            const unsigned entry = s.column[who][own];
                            publish(row, (entry & 15u) | (entry & 0xffff0000u), sum);
                        }
                    }
                    __syncthreads(); // The next row overwrites the partials, and the refill the weights.
                    if (base + TeamScratch::kRound >= most) done(row, g);
                }
                if (from < to)
#pragma unroll 1
                    for (; issued <= last + TeamScratch::kUnits; ++issued) held::issueUnit(all, s, issued);
                base += TeamScratch::kRound;
            } while (base < most);
        }
    }

    // ---------------------------------------------------------------------------------------------- K = 1024
    /** @brief Two rounds of columns per warp, and query A of every row. */
    struct QueryRowsBank
    {
        static constexpr unsigned kRound = 3, kSlots = 2u * kRound;
        unsigned char ring[8][kSlots][1024];
        float row[kMaxRows][1024];
        float sum[256];
        QueryBank::Share share[8];
        struct Turn
        {
            unsigned row, base, used; ///< Where this warp is: row, first column of the round in its share, columns it has used before.
        } turn[8];
    };
    __device__ __forceinline__ void issueQueryRows(const Weights &exact, QueryRowsBank &s, unsigned n)
    {
        const unsigned lane = held::thread() & 31u, warp = held::thread() >> 5;
        const auto &own = s.share[warp];
        if (n < own.lead.count + own.main.count)
        {
            const bool lead = n < own.lead.count;
            const unsigned column = lead ? own.lead.first + n : own.main.first + n - own.lead.count;
            const std::uint8_t *from = (lead ? exact.indexQuery : exact.queryB).codes + std::size_t(column) * 1024u + lane * 16u;
#pragma unroll
            for (unsigned q = 0; q < 2; ++q) held::copy16(s.ring[warp][n % QueryRowsBank::kSlots] + q * 512u + lane * 16u, from + q * 512u);
        }
        held::closeGroup();
    }
    __device__ __forceinline__ void holdQueryRows(const DecodeIngressArgs &args, const Weights &exact, const Schedule &roles, unsigned holder, QueryRowsBank &s)
    {
        const unsigned owner = holder * 8u + (threadIdx.x >> 5), owners = roles.holders() * 8u;
        const auto &p = args.bottleneck;
        QueryBank::Share own;
        if (p.count == 2u) own.lead = decode_flow::ownColumns(owner, owners, unsigned(p.projections[1].columns));
        own.main = decode_flow::ownColumns(owner, owners, unsigned(p.projections[0].columns));
        if (!(threadIdx.x & 31u)) s.share[threadIdx.x >> 5] = own;
        __syncwarp();
#pragma unroll 1
        for (unsigned n = 0; n < QueryRowsBank::kSlots; ++n)
        {
            issueQueryRows(exact, s, n);
            if (n + 1u < QueryRowsBank::kSlots) held::awaitAllBut<1>();
        }
    }
    /** @brief normalizeBottleneck() for one row of the bank. */
    __device__ __forceinline__ void normalizeQueryRow(const HeadNormRopeArgs &a, const float *data, float (&row)[1024], float (&scratch)[256])
    {
        const unsigned t = threadIdx.x;
        if (a.headDim != 1024 || a.rope.ropeDim || a.quant != ActivationQuant::None) cuda_detail::invalidDeviceState();
        float x[4], gain[4];
#pragma unroll
        for (unsigned k = 0; k < 4; ++k)
        {
            x[k] = data[t + 256u * k];
            gain[k] = a.gain ? a.gain[t + 256u * k] : 1.0f;
        }
        if (a.normalize)
        {
            float partial = 0.f;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) partial = fmaf(x[k], x[k], partial);
            const float inv = cuda_detail::originalRMSInverse(cuda_detail::reduce256(partial, scratch), a.headDim, a.eps);
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) x[k] = x[k] * inv * gain[k];
        }
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) row[t + 256u * k] = x[k];
        __syncthreads();
    }
    /**
     * @brief Project one matrix for all rows. Every warp runs the same rounds, whatever the size of its share.
     * @tparam Main Query B, otherwise the index query. @tparam First Whether this is the first matrix of the launch: it receives query A.
     */
    template <bool Main, bool First>
    __device__ __forceinline__ void projectQueryMatrix(const DecodeIngressArgs &args, const Weights &exact, const Schedule &roles, const Forward &all, QueryRowsBank &s)
    {
        const auto lane = [] { return held::thread() & 31u; };
        const auto turn = [&]() -> QueryRowsBank::Turn & { return s.turn[held::thread() >> 5]; };
        const auto most = [&] { return (unsigned(args.bottleneck.projections[Main ? 0 : 1].columns) + roles.holders() * 8u - 1u) / (roles.holders() * 8u); };
        const auto share = [&]() -> const decode_flow::ColumnRange & { return Main ? s.share[held::thread() >> 5].main : s.share[held::thread() >> 5].lead; };
        const auto count = [&] {
            const unsigned base = parked(turn().base), own = parked(share().count);
            return base < own ? min(QueryRowsBank::kRound, own - base) : 0u;
        };
        if (!lane()) turn().base = 0u;
        __syncwarp();
#pragma unroll 1
        while (parked(turn().base) < most())
        {
            held::awaitAllBut<QueryRowsBank::kSlots - QueryRowsBank::kRound>();
            if (!lane()) turn().row = 0u;
            __syncthreads();
#pragma unroll 1
            while (parked(turn().row) < all.rows)
            {
                if (First && !parked(turn().base))
                {
                    all.phase(parked(turn().row)).await(QueryA, roles.row);
                    normalizeQueryRow(args.queryBottleneck, all[parked(turn().row)].normal[0], s.row[parked(turn().row)], s.sum);
                }
                {
                    float2 x[16];
                    const auto *row = reinterpret_cast<const float2 *>(s.row[parked(turn().row)]) + lane();
#pragma unroll
                    for (unsigned k = 0; k < 16; ++k) x[k] = row[k * 32u];
#pragma unroll 1
                    for (unsigned i = 0; i < count(); ++i)
                    {
                        const auto factorsOf = [&](unsigned column) { return (Main ? exact.queryB : exact.indexQuery).exponents + (column >> 7) * 8u; };
                        {
                            const unsigned column = parked(share().first) + parked(turn().base) + i;
                            if (!i || !(column & 127u)) held::moveInput<8>(i ? factorsOf(column - 1u) : nullptr, factorsOf(column), 0u, [&](unsigned k, float f) {
                                x[k].x *= f;
                                x[k].y *= f;
                            });
                        }
                        const unsigned char *codes = s.ring[held::thread() >> 5][(parked(turn().used) + i) % QueryRowsBank::kSlots] + 2u * lane();
                        QueryChains chains = {};
#pragma unroll
                        for (unsigned k = 0; k < 16; ++k) chains.add(k, *reinterpret_cast<const unsigned short *>(codes + 64u * k), x[k]);
                        const float sum = QueryChains::fold(chains.join());
                        if (!lane())
                        {
                            const auto &own = all[parked(turn().row)];
                            (Main ? own.query : own.indexQuery)[parked(share().first) + parked(turn().base) + i] = sum;
                        }
                    }
                }
                if (parked(turn().base) + QueryRowsBank::kRound >= most()) all.phase(parked(turn().row)).arrive(Main ? QueryB : IndexQuery);
                __syncwarp();
                if (!lane()) ++turn().row;
                __syncwarp();
            }
#pragma unroll 1
            for (unsigned i = 0; i < count(); ++i) issueQueryRows(exact, s, parked(turn().used) + i + QueryRowsBank::kSlots);
            const unsigned done = count();
            __syncwarp();
            if (!lane())
            {
                turn().used += done;
                turn().base += QueryRowsBank::kRound;
            }
            __syncwarp();
        }
    }
    template <bool Selected>
    __device__ __forceinline__ void projectQueryRows(const DecodeIngressArgs &args, const Weights &exact, const Schedule &roles, const Forward &all, QueryRowsBank &s)
    {
        if (args.bottleneck.count != (Selected ? 2u : 1u)) cuda_detail::invalidDeviceState();
        if (!(held::thread() & 31u)) s.turn[held::thread() >> 5].used = 0u;
        __syncwarp();
        if constexpr (Selected) projectQueryMatrix<false, true>(args, exact, roles, all, s);
        projectQueryMatrix<true, !Selected>(args, exact, roles, all, s);
    }

    // ---------------------------------------------------------------------------------------------- keys of this forward
    /** Where the row of a key is: a pool entry (>= 0), a ring slot (~slot), nowhere, or the projection of row j of this forward. */
    constexpr int kDead = INT_MIN, kForward = INT_MIN + 1;
    __device__ __forceinline__ bool ofForward(int id) { return unsigned(id - kForward) < kMaxRows; }
    /** @param r Row that reads. @param position Its position. */
    template <bool Selected>
    __device__ __forceinline__ void fetchRowSlots(const sparse::StripPlan &strip, unsigned r, int position, int first, int count, const flow::Packet *shortlist, unsigned tag, int *slots)
    {
        const int t = threadIdx.x, index = first + t;
        if (t < count)
        {
            int slot = kDead;
            if (index < strip.raw)
            {
                const int back = strip.raw - 1 - index; // Distance from the row that reads.
                slot = back <= int(r) ? kForward + (int(r) - back) : ~((position - back) & 127);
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
    __device__ __forceinline__ const std::uint8_t *entryOf(const SparseAttentionArgs &a, int id)
    {
        if (id == kDead || ofForward(id)) return a.rawRing; // Read and discarded.
        return id < 0 ? a.rawRing + static_cast<std::size_t>(~id) * 584 : a.pool + static_cast<std::size_t>(id) * 584;
    }
    __device__ __forceinline__ unsigned exactPair(const float *row, int channel)
    {
        return unsigned(cuda_detail::exactKeyBF16(row[channel], true)) | (unsigned(cuda_detail::exactKeyBF16(row[channel + 1], true)) << 16);
    }
    /** @brief stageKeyRows() with the rows of this forward. */
    template <class Rows>
    __device__ __forceinline__ void stageKeys(const SparseAttentionArgs &a, const Forward &all, int slot, Rows &rows)
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, offset = 8 * (lane & 7), d = 64 * warp + offset;
        const bool exact = warp == 7;
        int id[4];
        unsigned w[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            id[k] = __shfl_sync(0xffffffffu, slot, k * 4 + (lane >> 3));
            const std::uint8_t *const e = entryOf(a, id[k]), *const codes = e + (exact ? 448 + 2 * offset : d);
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
    /** @brief stageValues() with the rows of this forward. */
    template <bool Selected>
    __device__ __forceinline__ void stageValueRows(const SparseAttentionArgs &a, const Forward &all, unsigned r, const AttentionPlan &p, unsigned task, int base, ValueBank &s)
    {
        const int slice = task & 7, chunk = task / (8 * p.strip.groups);
        const int first = chunk * p.strip.per + base, count = min(10, min(p.strip.per - base, p.strip.tiles - first));
        const int i = threadIdx.x / 16, j = threadIdx.x & 15, d = slice * 64 + 4 * j;
        fetchRowSlots<Selected>(p.strip, r, p.position, first * 16, count * 16, all.banks[r].shortlist, all.tag(r), s.slot[0]);
#pragma unroll 1
        for (int from = 0; from < count; from += 5)
        {
            int id[5];
            unsigned word[5][2];
#pragma unroll
            for (int k = 0; k < 5; ++k)
            {
                id[k] = from + k < count ? s.slot[from + k][i] : kDead;
                const std::uint8_t *const e = entryOf(a, id[k]);
                word[k][0] = issueWord(e + (slice == 7 ? 448 + j * 8 : d));
                word[k][1] = issueWord(e + (slice == 7 ? 452 + j * 8 : 576 + (slice & 4)));
            }
#pragma unroll
            for (int k = 0; k < 5; ++k)
                if (from + k < count)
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

    // ---------------------------------------------------------------------------------------------- the kernel
    /** Single jobs of the first output blocks. The last output block publishes the late results. */
    struct Jobs
    {
        static constexpr unsigned State = 0, IndexState = 1, RawRing = 2, First = 4; ///< From First on: selection of one row each, or shares of the fold.
        static constexpr unsigned kFolds = 128, kEnd = First + kFolds;
        static_assert(kEnd < kOutputBlocks && kMaxRows <= kFolds);
    };

    template <bool Selected>
    __device__ __forceinline__ void execute(const DecodeIngressArgs &args, const ResidentSparseDecode &sparseArgs, const DecodeOutputArgs &after, const Weights &exact,
                                            const PreAttentionRowTable &table, Bank *banks, unsigned rows, std::uint8_t *storage)
    {
        static_assert(sizeof(held::TeamScratch) <= decode_flow::kSharedBytes && sizeof(QueryRowsBank) <= decode_flow::kSharedBytes &&
                      sizeof(shortlist::LeaderBank) <= decode_flow::kSharedBytes && sizeof(ValueBank) <= decode_flow::kSharedBytes);
        auto &scratch = *reinterpret_cast<IngressScratch *>(storage);
        auto &teams = *reinterpret_cast<held::TeamScratch *>(storage);
        auto &frame = *reinterpret_cast<Frame *>(storage + decode_flow::kSharedBytes);
        constexpr unsigned indexHeads = Selected ? 64u : 0u, period = Selected ? 4u : 128u;
        const unsigned heads = unsigned(sparseArgs.attention.heads), halves = 2u * heads;
        // Block ranges and limits, computed anew at every use: kept, they would occupy registers over the whole kernel.
        const auto roles = [] { return Schedule::of(flow::again(gridDim.x), indexHeads, 1024u); };
        if (!rows || rows > kMaxRows || !roles().admits(heads) || roles().query < max(residual::kWorkers, heads) * rows || after.a.groups != int(Schedule::kGroups) ||
            after.a.rank != 1024 || !held::carriesOutput(kOutputBlocks, after.a.groups)) cuda_detail::invalidDeviceState();
        if (threadIdx.x < rows) frame.tags[threadIdx.x] = flow::launchTag(banks[threadIdx.x].signals);
        if (!threadIdx.x)
        {
            frame.block = decode_flow::logicalBlock(blockIdx.x, gridDim.x);
            frame.start = unsigned(*table.row[0].position);
        }
        const Forward all{table, banks, frame, rows};
        const auto b = [&] { return parked(frame.block); };
        const auto start = [&] { return parked(frame.start); };
        __syncthreads();
        all.phase(0).arrive(Opened);
        if (threadIdx.x < rows && unsigned(*all[threadIdx.x].position) != start() + threadIdx.x) cuda_detail::invalidDeviceState();
        const bool compressed = Selected || args.compressedAttention.pool.pool;
        const auto completes = [&](unsigned r) { return compressed && (start() + r + 1u) % period == 0u; };
        const auto &indexer = sparseArgs.shortlist.indexer;
        const auto visibleKeys = [&](unsigned r) {
            return start() + r >= sparseArgs.shortlist.firstCompetitivePosition ? min((start() + r + 1u) / 4u, static_cast<unsigned>(indexer.poolRows)) : 0u;
        };
        const auto busyScorers = [&](unsigned visible) { return min(roles().early - 1u, (visible + kKeysPerTask - 1u) / kKeysPerTask); };

        // ---- residual streams, 32 blocks per row
        const auto firstQuery = [&] { return roles().early + roles().row; };
        if (b() >= firstQuery() && b() - firstQuery() < residual::kWorkers * rows)
        {
            const unsigned row = (b() - firstQuery()) / residual::kWorkers, worker = (b() - firstQuery()) % residual::kWorkers;
            auto &bank = *reinterpret_cast<residual::Scratch *>(storage);
            const auto *weights = static_cast<const float *>(args.mix.projections[0].floatingWeights);
            const auto &own = all[row];
            if (own.prior) residual::update(writeOf(args, own), weights, worker, bank, residual::Arriving{own.priorSum, own.prior, own.routed});
            else residual::loadStreams(own.streams, weights, worker, bank);
            residual::mix(banks[row].residual, all.tag(row), worker, bank);
            residual::collapse(readOf(args, own), banks[row].residual, all.tag(row), worker, bank);
            all.phase(row).arrive(Hidden);
        }
        // ---- normalized rows
        if (b() >= 2u && b() - 2u < rows)
        {
            const unsigned row = b() - 2u;
            all.phase(row).await(Hidden, residual::kWorkers);
            residual::publishHidden(readOf(args, all[row]), banks[row].residual, scratch.head.sum);
            all.phase(row).arrive(Normal);
        }
        if (b() >= roles().early && b() < firstQuery())
        {
            // ---- row stream
            const RowMatrices<Selected> matrices{args, exact};
            held::planTeams(matrices, teams, b() - roles().early, roles().row);
            held::preloadTeams(matrices, teams);
            projectTeamsRows<4>(matrices, teams, rows,
                [&](unsigned r, bool first, float2 (&x)[16]) {
                    if (first) all.phase(r).await(Normal, 1u);
                    held::readTeamInput(all[r].normalized, x);
                },
                [&](unsigned r, unsigned entry, float sum) { all[r].normal[matrices.index(entry & 15u)][entry >> 16] = sum; },
                [&](unsigned r, unsigned group) { all.phase(r).arrive(QueryA + group); });
        }
        else if (b() == (Selected ? 0u : 1u))
        {
            // ---- raw rows
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
            {
                const auto head = fixedHead<512, true, ActivationQuant::FP8NopeBF16Rope>(headOf(args.rawFinish, all[r], all[r].normal[1]));
                const HeadConstants constants = headConstants(head);
                all.phase(r).await(RawState, roles().row);
                finishHead(head, 0u, constants, scratch.head);
                all.phase(r).arrive(RawReady);
            }
        }
        else if (Selected && b() < roles().early)
        {
            // ---- index heads, then the scores: held keys serve every row
            auto &bank = *reinterpret_cast<ScoreBank *>(storage);
            const unsigned scorers = roles().early - 1u, own = (b() - 1u) * kKeysPerTask, stride = scorers * kKeysPerTask, most = visibleKeys(rows - 1u);
            unsigned lastEntry = kNobody; // Last row that completes an entry.
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
                if (completes(r)) lastEntry = r;
            const auto stage = [&](unsigned first) {
                // Entries of this forward lie behind (start() + 1) / 4 - 1.
                if (lastEntry != kNobody && first + kKeysPerTask > start() / 4u) all.phase(lastEntry).await(IndexCommit, 1u);
                stageScoreKeys(indexer, most, first, bank);
            };
            const bool early = own < most && own + kKeysPerTask <= start() / 4u;
            if (early) stageScoreKeys(indexer, most, own, bank);
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
            {
                const auto head = headOf(args.indexFinish, all[r], all[r].indexQuery);
                const IndexRotation rotation(head);
                all.phase(r).await(IndexState, roles().row);
                all.phase(r).await(IndexQuery, roles().holders());
                if (threadIdx.x < 32u) finishIndexHead(head, b() - 1u, rotation, all[r].partial, visibleKeys(r) != 0u);
                all.phase(r).arrive(IndexHeads);
            }
#pragma unroll 1
            for (unsigned first = own; first < most; first += stride)
            {
                if (first != own || !early) stage(first);
#pragma unroll 1
                for (unsigned r = 0; r < rows; ++r)
                {
                    const unsigned visible = visibleKeys(r);
                    if (first >= visible) continue;
                    if (first == own) all.phase(r).await(IndexHeads, indexHeads);
                    scoreWide(indexerOf(indexer, all[r]), all[r].partial, visible, first, bank);
                    if (first + stride >= visible) all.phase(r).arrive(Scores);
                }
            }
        }
        // ---- query stream
        const unsigned holder = b() >= firstQuery() ? (b() + 1u < gridDim.x ? b() - firstQuery() : kNobody) : Selected || b() >= roles().early || b() == 1u ? kNobody : roles().holder(b());
        if (holder != kNobody)
        {
            auto &queries = *reinterpret_cast<QueryRowsBank *>(storage);
            holdQueryRows(args, exact, roles(), holder, queries);
            projectQueryRows<Selected>(args, exact, roles(), all, queries);
            if (b() >= firstQuery() && b() - firstQuery() < heads * rows)
            {
                const unsigned row = (b() - firstQuery()) / heads, task = (b() - firstQuery()) % heads;
                const auto head = fixedHead<512, true, ActivationQuant::None>(headOf(args.queryFinish, all[row], all[row].query));
                const HeadConstants constants = headConstants(head);
                all.phase(row).await(QueryB, roles().holders());
                finishHead(head, task, constants, scratch.head);
                splitQueryHead(attentionOf(sparseArgs.attention, all[row]), task, scratch.head);
                all.phase(row).arrive(Heads);
            }
        }
        // ---- work beside the critical path
        const auto doBeside = [&](unsigned job) {
            __syncthreads();
            if (b() == gridDim.x - 1u)
            {
#pragma unroll 1
                for (unsigned r = 0; r < rows; ++r)
                {
                    residual::finish(readOf(args, all[r]), banks[r].residual, all.tag(r), all[r].mixes, *reinterpret_cast<float (*)[8][256]>(storage));
                    // Every partial has arrived, so every worker of this row has received its columns.
                    if (all[r].priorSum.endpoints) ::llaminar2::cuda::inline_rank_sum::retire(all[r].priorSum, args.priorFFN.write.hidden);
                    all.phase(r).await(QueryB, roles().holders()); // The readers of query A normalize it themselves.
                    cuda_detail::executeHeadNormRopeTile(headOf(args.queryBottleneck, all[r], all[r].normal[0]), 0, scratch.head);
                    __syncthreads();
                }
            }
            else if (job == Jobs::State && compressed)
            {
#pragma unroll 1
                for (unsigned r = 0; r < rows; ++r)
                {
                    const auto state = stateOf(args.compressedAttention, all[r], all[r].compressorKV, all[r].compressorScore);
                    const unsigned position = start() + r;
                    all.phase(r).await(States, roles().row);
                    if constexpr (Selected) commitRow<4, 512, CompressedStream::Attention, IndexerStorage::MXFP4>(state, int(position), scratch.compressor);
                    else
                    {
                        if (position / 128u >= unsigned(state.pool.geometry.poolRows)) cuda_detail::invalidDeviceState();
                        if (completes(r))
                        {
                            all.phase(r).arrive(Carry); // The rows before this one are in the carry.
                            all.phase(r).await(Fold, Jobs::kFolds);
                            finishInterval(state, position, banks[r].folded, scratch.compressor);
                        }
                        cuda_detail::writeCompressorCurrentCarry(intervalPool(state), state.stateKV, state.stateScore, int(position));
                    }
                    __syncthreads();
                    if (completes(r)) all.phase(r).arrive(EntryReady);
                }
            }
            else if constexpr (Selected)
            {
                if (job == Jobs::IndexState)
#pragma unroll 1
                    for (unsigned r = 0; r < rows; ++r)
                    {
                        all.phase(r).await(IndexState, roles().row);
                        commitRow<4, 128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(
                            stateOf(args.compressedIndexer, all[r], all[r].indexerKV, all[r].indexerScore), int(start() + r), scratch.compressor);
                        all.phase(r).arrive(IndexCommit);
                    }
                else if (job >= Jobs::First && job - Jobs::First < rows)
                {
                    const unsigned r = job - Jobs::First, visible = visibleKeys(r), topK = unsigned(indexer.topK);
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
                            static_cast<int>(min((start() + r + 1u) / 4u, static_cast<unsigned>(indexer.poolRows))), true,
                            *reinterpret_cast<cuda_detail::IndexerShortlistScratch *>(storage));
                        all.phase(r).arrive(Picking);
#pragma unroll 1
                        for (unsigned k = threadIdx.x; k < topK; k += 256u) flow::sendWord(banks[r].shortlist + k, all.tag(r), unsigned(own.selected[k]));
                    }
                }
            }
            else if (job >= Jobs::First && job < Jobs::kEnd)
            {
#pragma unroll 1
                for (unsigned r = 0; r < rows; ++r)
                    if (completes(r)) // At most one row of a forward.
                    {
                        all.phase(r).await(States, roles().row);
                        all.phase(r).await(Carry, 1u);
                        foldShare(stateOf(args.compressedAttention, all[r], all[r].compressorKV, all[r].compressorScore), start() + r, job - Jobs::First, Jobs::kFolds,
                                  scratch.seamTile, banks[r].folded);
                        all.phase(r).arrive(Fold);
                    }
            }
            __syncthreads();
        };
        if (b() < roles().attention)
        {
            const auto keyBlocks = [&] { return roles().keyBlocks(); };
            const auto awaitRows = [&](const AttentionPlan &plan, unsigned r, int first, int count) {
                const int last = first + count - 1, raw = plan.strip.raw;
                if (first < raw && last >= raw - 1 - int(r))
#pragma unroll 1
                    for (unsigned j = 0; j <= r; ++j) all.phase(j).await(RawReady, 1u);
                if (Selected && last >= raw) all.phase(r).await(Picking, 1u);
                if (Selected ? last >= raw : last >= plan.strip.live - 1)
#pragma unroll 1
                    for (unsigned j = 0; j <= r; ++j)
                        if (completes(j)) all.phase(j).await(EntryReady, 1u);
            };
            const auto now = [&] { return parked(frame.row); };
            const auto operands = [&] { return attentionOf(sparseArgs.attention, all[now()]); };
            const auto scores = [&] { return sparse::QKWave{all[now()].attention, all[now()].low, heads}; };
            const auto put = [&](unsigned &word, unsigned value) {
                __syncthreads();
                if (!threadIdx.x) word = value;
                __syncthreads();
            };
            put(frame.dealt, 0u);
#pragma unroll 1
            for (put(frame.row, 0u); now() < rows; put(frame.row, now() + 1u))
            {
                const auto plan = [&] { return AttentionPlan(sparseArgs.attention, int(start() + now()), sparseArgs.groups); }; // Eight numbers, cheaper to compute than to keep.
                if ((Selected && (plan().position >= sparseArgs.admittedContext || plan().waves() != 1)) || plan().strip.pv > kValueBlocks) cuda_detail::invalidDeviceState();
                if (b() < keyBlocks())
                {
                    auto &bank = *reinterpret_cast<cuda_detail::SparsePartitionScratch *>(storage);
                    int *const slots = reinterpret_cast<int *>(storage + decode_flow::kSharedBytes) - 16;
                    static_assert(sizeof(bank) + 64 <= decode_flow::kSharedBytes);
#pragma unroll 1
                    for (int w = 0; w < (Selected ? 1 : plan().waves()); ++w)
                    {
                        const unsigned tasks = plan().tasks(10 * w);
#pragma unroll 1
                        for (unsigned job = (b() + keyBlocks() - parked(frame.dealt)) % keyBlocks(); job < tasks; job += keyBlocks())
                        {
                            const unsigned task = plan().task(job, 10 * w);
                            const int tile = task / plan().strip.groups;
                            awaitRows(plan(), now(), tile * 16, 16);
                            fetchRowSlots<Selected>(plan().strip, now(), plan().position, tile * 16, 16, banks[now()].shortlist, all.tag(now()), slots);
                            stageKeys(sparseArgs.attention, all, slots[threadIdx.x & 15u], bank.keys[threadIdx.x >> 5]);
                            __syncthreads();
                            all.phase(now()).await(Heads, heads);
                            multiplyKeys(operands(), plan().strip, task, bank, scores(), job, Results{banks[now()].discarded, true});
                            all.phase(now()).arrive(Logits);
                        }
                        put(frame.dealt, (parked(frame.dealt) + plan().tasks(10 * w)) % keyBlocks());
                        if (!Selected && w + 1 < plan().waves()) all.phase(now()).await(Values, unsigned(w + 1) * kValueBlocks); // The next wave overwrites these scores.
                    }
                }
                else
                {
                    auto &bank = *reinterpret_cast<ValueBank *>(storage);
                    const auto task = [&] { return b() - keyBlocks(); };
                    const auto base = [&] { return Selected ? 0 : 10 * int(parked(frame.wave)); }; // A layer with a shortlist has one wave.
                    float m = 0.f, l = 0.f, o[4] = {};
                    put(frame.expected, 0u);
                    if (!Selected) put(frame.wave, 0u);
#pragma unroll 1
                    for (;;)
                    {
                        awaitRows(plan(), now(), 0, plan().strip.live);
                        if (task() < plan().strip.pv) stageValueRows<Selected>(sparseArgs.attention, all, now(), plan(), task(), base(), bank);
                        put(frame.expected, parked(frame.expected) + plan().tasks(base()));
                        all.phase(now()).await(Logits, parked(frame.expected));
                        if (task() < plan().strip.pv) multiplyValues(operands(), plan(), task(), base(), bank, scores(), m, l, o, Results{banks[now()].discarded, true});
                        all.phase(now()).arrive(Values);
                        if (Selected || base() + 10 >= plan().strip.per) break;
                        put(frame.wave, parked(frame.wave) + 1u);
                    }
                }
            }
            if (b() < halves)
#pragma unroll 1
                for (unsigned r = 0; r < rows; ++r)
                {
                    const SparseAttentionArgs a = attentionOf(sparseArgs.attention, all[r]);
                    const AttentionPlan plan(a, int(start() + r), sparseArgs.groups);
                    const float2 rotation = outputRotation(a, plan.position, b());
                    all.phase(r).await(Values, unsigned(Selected ? 1 : plan.waves()) * kValueBlocks);
                    mergeHalf(a, plan.chunks, b(), rotation);
                    all.phase(r).arrive(Merged);
                }
        }
        else
        {
            doBeside(b() - roles().attention);
            // ---- low-rank output projection: held weights, all rows
            auto &hold = *reinterpret_cast<held::OutputHold *>(storage);
            const auto share = held::outputShare(after.a, exact.outputA, b() - roles().attention);
            const std::size_t input = share.input - after.a.input, output = share.output - after.a.output;
            held::preloadOutput(share, hold);
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
            {
                all.phase(r).await(Merged, halves);
                held::projectOutput({share.codes, share.factors, all[r].attention + input, all[r].low + output, share.count}, hold);
                all.phase(r).arrive(LowRank);
            }
        }
        // ---- output projection, on every block
        const OutputMatrix matrix{exact};
        held::planTeams(matrix, teams, b(), gridDim.x);
        held::preloadTeams(matrix, teams);
        projectTeamsRows<1>(matrix, teams, rows,
            [&](unsigned r, bool first, float2 (&x)[16]) {
                if (first) all.phase(r).await(LowRank, kOutputBlocks);
                held::readTeamInput(all[r].low, x);
            },
            [&](unsigned r, unsigned entry, float sum) {
                const unsigned column = entry >> 16;
                const auto &to = all[r].outputSum;
                all[r].output[column] = sum;
                if (to.endpoints) ::llaminar2::cuda::inline_rank_sum::send(to, column, sum, ::llaminar2::cuda::inline_rank_sum::epochOf(to, column));
            },
            [](unsigned, unsigned) {});
        // ---- the ring, behind its last reader: every row is merged before LowRank
        if (b() == roles().attention + Jobs::RawRing)
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
            {
                RawStoreArgs raw = after.raw;
                raw.positions = all[r].position;
                raw.kv = all[r].normal[1];
                cuda_detail::packRawRingRow(raw, 0, int(start() + r), reinterpret_cast<PreSumOutputScratch *>(storage)->raw);
                __syncthreads();
            }
        if (!b())
        {
            all.phase(0).await(Opened, gridDim.x); // Every block has read the launch numbers.
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r) all.phase(r).close();
        }
    }
}
#endif

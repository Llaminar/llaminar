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
 * A product with K = 1024 has room for more than one row, so two rows share it. With K = 4096 one row fills the product. Its inputs are the same for 128
 * columns, so one block rounds them for all holders of these columns (PreAttentionRowInputs). Every holder rounds another row at the same time and then
 * multiplies all of them: a further row costs a holder one product and not the whole chain of waiting, loading, scaling and rounding.
 *
 * Rows of one forward see each other. A row reads the raw keys of the rows before it from their projections, by the rule that serial decode has
 * for its own raw row, and the ring is written after the last reader of the launch. Compressor state is written by one block in row order.
 * Each row has a bank with counters, packets and a launch number of its own: launches of different width share the banks.
 *
 * The rows of a DSpark draft block are such a forward, too, with one difference: nothing is committed. Every row reads the whole committed
 * context in slot order and then all rows of the block (DeepSeekV4DSparkBlockAttention.h), and the ring stays as it is. See `Block`.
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
        decode_flow::PreAttentionRowInputs *inputs; ///< One per row.
    };
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
namespace llaminar2::deepseek4::cuda::pre_attention_rows
{
    using namespace pre_attention_flow;
    constexpr unsigned kMaxRows = decode_flow::PreAttentionRowsSchedule::kMaxRows;
    constexpr unsigned Carry = EventCount, Opened = EventCount + 1u;
    static_assert(Opened < flow::Signals::kEvents);

    /**
     * @brief Numbers that every thread of a block needs again and again, behind the slab of the block. The attention needs every register for
     * itself, so nothing here is kept in one: parked() loads a word anew at every use.
     */
    struct Frame
    {
        unsigned tags[kMaxRows]; ///< Launch number of every bank.
        float inverse[kMaxRows]; ///< Row blocks: factors that normalize the hidden rows.
        unsigned block, start;   ///< Number of this block; position of the first row.
        unsigned row;            ///< Row that the attention works on.
        unsigned wave, waves;    ///< Wave of ten key tiles per partition, and their number.
        unsigned dealt;          ///< Number of the next key job, modulo the attention blocks. They go round without a gap between rows.
        unsigned values;         ///< Number of the first value job, counted alike.
        unsigned kept;           ///< Value jobs of this block before the current one.
    };
    __device__ __forceinline__ unsigned parked(const unsigned &word)
    {
        unsigned v;
        asm volatile("ld.shared.u32 %0,[%1];" : "=r"(v) : "r"(static_cast<unsigned>(__cvta_generic_to_shared(&word))) : "memory");
        return v;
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
    static_assert(kMaxRows * kValueBlocks <= kKept * (Schedule::kMinimumGrid - kOutputBlocks));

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
        /** @brief Events that a block reports once for all rows: QueryA, RawState, QueryB, IndexQuery and LowRank. */
        __device__ __forceinline__ flow::Phase common() const { return phase(0); }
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

    // ---------------------------------------------------------------------------------------------- projections
    using RowInputs = decode_flow::PreAttentionRowInputs;
    using RowsSchedule = decode_flow::PreAttentionRowsSchedule;
    /** @brief Round the row in @p v for all holders of the 128 columns @p block and publish it. @param inverse Travels with it. */
    __device__ __forceinline__ void publishInputs(float (&v)[16], unsigned exponent, float inverse, RowInputs &to, unsigned block, unsigned tag, Panel &s)
    {
        const float scale = held_panel::round<4096>(v, exponent, s, [&](uint4 first, uint4 second) {
            uint4 *const own = reinterpret_cast<uint4 *>(to.limbs[block]) + 2u * held::thread();
            own[0] = first;
            own[1] = second;
        });
        __syncthreads();
        if (!threadIdx.x)
        {
            to.arrival[block].inverse = inverse;
            const auto packet = (static_cast<unsigned long long>(tag) << 32) | __float_as_uint(scale);
            asm volatile("st.release.gpu.u64 [%0],%1;" :: "l"(&to.arrival[block].scale), "l"(packet) : "memory");
        }
    }
    /** @brief Round the normalized hidden row. */
    __device__ __forceinline__ void publishHiddenInputs(const HCReadArgs &read, const residual::Packets &packets, unsigned exponent, RowInputs &to, unsigned block,
                                                        unsigned tag, Panel &s)
    {
        const unsigned t = threadIdx.x;
        const float chain = packets.square[t];
        float gain[16], v[16];
        held_panel::loadInputs(read.gain, gain);
        held_panel::loadInputs(packets.collapsed, v);
        const float inverse = residual::inverseRMS(read, chain, s.sum);
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) v[i] = v[i] * inverse * gain[i];
        publishInputs(v, exponent, inverse, to, block, tag, s);
    }
    /** @brief Round one stored row of 4096 values. */
    __device__ __forceinline__ void publishStoredInputs(const float *row, unsigned exponent, RowInputs &to, unsigned block, unsigned tag, Panel &s)
    {
        float v[16];
        held_panel::loadInputs(row, v);
        publishInputs(v, exponent, 0.f, to, block, tag, s);
    }
    /** @brief Request 16 bytes now. The compiler neither moves nor sinks it to its use. */
    __device__ __forceinline__ uint4 issueLimb(const std::uint8_t *from)
    {
        uint4 v;
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from));
        return v;
    }
    /**
     * @brief Multiply the panel that this block holds with all rows.
     * The limbs of the next row travel while the current one is multiplied. They wait in registers: shared memory has room for the operands of one product.
     * @param block The 128 columns of PreAttentionRowInputs to which the panel belongs. @param codeRows Code rows that hold() was asked for.
     * @param arrived arrived(row, arrival) runs in one thread. @param publish publish(row, y) runs in every thread, see held_panel::fold().
     */
    template <class Arrived, class Publish>
    __device__ __forceinline__ void projectRows(const Forward &all, unsigned block, unsigned codeRows, const Arrived &arrived, const Publish &publish, Panel &s)
    {
        static_assert(kMaxRows <= sizeof(s.peak) / sizeof(s.peak[0]));
        if (const unsigned r = threadIdx.x; r < all.rows)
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
            s.peak[r] = static_cast<unsigned>(packet);
            arrived(r, from);
        }
        held::awaitAllBut<0>();
        __syncthreads();
        const auto limb = [&](unsigned r, unsigned which) { return issueLimb(all.table.inputs[r].limbs[block] + 32u * held::thread() + 16u * which); };
        uint4 first = limb(0u, 0u), second = limb(0u, 1u);
#pragma unroll 1
        for (unsigned r = 0; r < all.rows; ++r)
        {
            held_panel::placeLimbs(first, second, s);
            __syncthreads(); // Codes and limbs are complete.
            const unsigned next = r + 1u < all.rows ? r + 1u : r; // Not from the number of the last row: the compiler would keep that over the whole kernel.
            first = limb(next, 0u);
            second = limb(next, 1u);
            float c[4];
            held_panel::multiply(s, codeRows, c);
            publish(r, held_panel::fold<4096>(c, __uint_as_float(parked(s.peak[r])), s)); // Its barrier ends the use of the limbs.
        }
    }
    /**
     * @brief projectTeams() for several rows: all rows use the held columns before their units are loaded anew.
     * @param input input(row, x) reads the normalized input values of this thread.
     * @param publish publish(row, matrix | number << 16, sum). @param done done(row, group) behind the last fold of a group.
     */
    template <unsigned Groups, class Matrices, class Input, class Publish, class Done>
    __device__ __forceinline__ void projectTeamsRows(const Matrices &all, held::TeamScratch &s, unsigned rows, const Input &input, const Publish &publish, const Done &done)
    {
        using held::TeamScratch;
        static_assert(TeamScratch::kUnits == 2u * TeamScratch::kRound); // A round of columns fills the ring.
        const unsigned t = held::thread() & 127u, team = held::thread() >> 7;
        unsigned issued = TeamScratch::kUnits;
#pragma unroll 1
        for (unsigned g = 0; g < Groups; ++g)
        {
            const auto before = [&](unsigned who) { return g ? s.end[who][g - 1u] : 0u; };
            const unsigned most = max(s.end[0][g] - before(0u), s.end[1][g] - before(1u));
            unsigned base = 0;
            do // A group without columns is reported, too.
            {
                const unsigned from = before(team) + base, to = min(from + TeamScratch::kRound, s.end[team][g]);
                if (from < to) held::awaitAllBut(issued - 2u * to);
                __syncthreads();
#pragma unroll 1
                for (unsigned row = 0; row < rows; ++row)
                {
                    float2 x[16];
                    input(row, x);
#pragma unroll 1
                    for (unsigned n = from; n < to; ++n)
                    {
                        float even = 0.f, odd = 0.f;
#pragma unroll
                        for (unsigned h = 0; h < 2; ++h)
                        {
                            const unsigned *pairs = reinterpret_cast<const unsigned *>(s.ring[team][(2u * n + h) % TeamScratch::kUnits]) + t;
#pragma unroll
                            for (unsigned k = 0; k < 8; ++k)
                            {
                                const unsigned pair = pairs[k * 128u];
                                even = fmaf(x[8u * h + k].x, held::lower(pair), even);
                                odd = fmaf(x[8u * h + k].y, held::upper(pair), odd);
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
                        if (!lane) publish(row, s.column[who][own], sum);
                    }
                    __syncthreads(); // The next row overwrites the partials, and the refill the weights.
                    if (base + TeamScratch::kRound >= most) done(row, g);
                }
                if (from < to)
#pragma unroll 1
                    for (; issued < 2u * to + TeamScratch::kUnits; ++issued) held::issueUnit(all, s, issued);
                base += TeamScratch::kRound;
            } while (base < most);
        }
    }

    /** Rows that share one product with K = 1024. More would need the place where a row is normalized. */
    constexpr unsigned kShared = 2;
    /**
     * @brief One panel of query B or of the index query for all rows.
     * @param data data(row): query A of the row, not normalized. @param output output(row): first column of this panel.
     */
    template <class Data, class Output>
    __device__ __forceinline__ void projectQueryRows(const HeadNormRopeArgs &norm, unsigned exponent, unsigned rows, const Data &data, const Output &output, Panel &s)
    {
#pragma unroll 1
        for (unsigned first = 0; first < rows; first += kShared)
        {
            const unsigned count = min(kShared, rows - first), t = threadIdx.x;
            float scale[kShared] = {};
#pragma unroll 1
            for (unsigned j = 0; j < count; ++j)
            {
                HeadNormRopeArgs a = norm;
                a.data = data(first + j);
                normalizeBottleneck(a, s);
                float v[16];
#pragma unroll
                for (unsigned i = 0; i < 16; ++i) v[i] = s.row()[(16u * t + i) & 1023u];
                const float power = held_panel::stage<1024>(v, exponent, s, j);
                __syncthreads(); // Everybody has read this row and its peaks.
                if (j) scale[1] = power;
                else scale[0] = power;
            }
            held::awaitAllBut<0>();
            __syncthreads(); // Codes and limbs are complete.
            float c[4];
            held_panel::multiply(s, held_panel::kRows, c);
            const float y = held_panel::foldRows(c, scale, s);
            if (t < 64u * count) output(first + (t >> 6))[t & 63u] = y;
            __syncthreads();
        }
    }

    // ---------------------------------------------------------------------------------------------- keys of this forward
    /** Where the row of a key is: a pool entry (>= 0), a ring slot (~slot), nowhere, or the projection of row j of this forward. */
    constexpr int kDead = INT_MIN, kForward = INT_MIN + 1;
    __device__ __forceinline__ bool ofForward(int id) { return unsigned(id - kForward) < kMaxRows; }
    /** @param r Row that reads. @param position Its position. */
    template <bool Selected, bool Block>
    __device__ __forceinline__ void fetchRowSlots(const sparse::StripPlan &strip, unsigned r, int position, int first, int count, const flow::Packet *shortlist, unsigned tag, int *slots)
    {
        const int t = threadIdx.x, index = first + t;
        if (t < count)
        {
            int slot = kDead;
            if constexpr (Block)
            {
                const int context = strip.live - int(r); // Here r is the number of rows of the block.
                if (index < strip.live) slot = index < context ? ~index : kForward + index - context;
            }
            else if (index < strip.raw)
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
    /** @brief stageValues() with the rows of this forward. */
    template <bool Selected, bool Block>
    __device__ __forceinline__ void stageValueRows(const SparseAttentionArgs &a, const Forward &all, unsigned r, const AttentionPlan &p, unsigned task, int base, ValueBank &s)
    {
        const int slice = task & 7, chunk = task / (8 * p.strip.groups);
        const int first = chunk * p.strip.per + base, count = min(10, min(p.strip.per - base, p.strip.tiles - first));
        const int i = threadIdx.x / 16, j = threadIdx.x & 15, d = slice * 64 + 4 * j;
        fetchRowSlots<Selected, Block>(p.strip, Block ? all.rows : r, p.position, first * 16, count * 16, all.banks[r].shortlist, all.tag(r), s.slot[0]);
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
    /** Jobs of single output blocks, counted from Schedule::firstJob(). The first ones, which others wait for, hold neither residual streams nor query heads. */
    struct Jobs
    {
        static constexpr unsigned State = 0, IndexState = 1, RawRing = 2, Late = 3, First = 4; ///< From First on: selection of one row each, or shares of the fold.
        static constexpr unsigned kFolds = 128, kEnd = First + kFolds;
        static_assert(kEnd < kOutputBlocks && kMaxRows <= kFolds);
    };

    /** @tparam Selected Whether the layer reads a shortlist of its compressed pool. @tparam Block Rows of a draft block instead of verifier rows. */
    template <bool Selected, bool Block = false>
    __device__ __forceinline__ void execute(const DecodeIngressArgs &args, const ResidentSparseDecode &sparseArgs, const DecodeOutputArgs &after, const Weights &exact,
                                            const PreAttentionRowTable &table, Bank *banks, unsigned rows, std::uint8_t *storage)
    {
        static_assert(sizeof(held::TeamScratch) <= decode_flow::kSharedBytes && sizeof(Panel) <= decode_flow::kSharedBytes &&
                      sizeof(shortlist::LeaderBank) <= decode_flow::kSharedBytes && sizeof(ValueBank) <= decode_flow::kSharedBytes);
        auto &scratch = *reinterpret_cast<IngressScratch *>(storage);
        auto &teams = *reinterpret_cast<held::TeamScratch *>(storage);
        auto &panel = *reinterpret_cast<Panel *>(storage);
        auto &frame = *reinterpret_cast<Frame *>(storage + decode_flow::kSharedBytes);
        constexpr unsigned indexHeads = Selected ? 64u : 0u, period = Selected ? 4u : 128u;
        const unsigned heads = unsigned(sparseArgs.attention.heads), halves = 2u * heads;
        // Block ranges and limits, computed anew at every use: kept, they would occupy registers over the whole kernel.
        const auto roles = [] { return Schedule::of(flow::again(gridDim.x), indexHeads); };
        if (!rows || rows > kMaxRows || !roles().admits(heads) || roles().query < max(residual::kWorkers, heads) * rows || after.a.groups != int(Schedule::kGroups) ||
            after.a.rank != 1024 || after.columns != 4096 ||
            args.normalized.projections[0].columns != 1024 || args.normalized.projections[1].columns != 512 || args.bottleneck.count != (Selected ? 2u : 1u) ||
            args.bottleneck.projections[0].columns != 16384 || (Selected && args.bottleneck.projections[1].columns != 8192)) cuda_detail::invalidDeviceState();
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
        const bool compressed = Selected || (!Block && args.compressedAttention.pool.pool);
        static_assert(!(Selected && Block));
        if (Block && (args.compressedAttention.pool.pool || sparseArgs.attention.access != CompressedAccess::None)) cuda_detail::invalidDeviceState();
        const auto completes = [&](unsigned r) { return compressed && (start() + r + 1u) % period == 0u; };
        const auto &indexer = sparseArgs.shortlist.indexer;
        const auto visibleKeys = [&](unsigned r) {
            return start() + r >= sparseArgs.shortlist.firstCompetitivePosition ? min((start() + r + 1u) / 4u, static_cast<unsigned>(indexer.poolRows)) : 0u;
        };
        const auto busyScorers = [&](unsigned visible) { return min(roles().early - 1u, (visible + kKeysPerTask - 1u) / kKeysPerTask); };

        // ---- residual streams, 32 blocks per row
        const auto holder = [&] { return b() >= roles().early + Schedule::kRowBlocks ? roles().holder(b()) : ~0u; };
        if (holder() < residual::kWorkers * rows)
        {
            const unsigned row = holder() / residual::kWorkers, worker = holder() % residual::kWorkers;
            auto &bank = *reinterpret_cast<residual::Scratch *>(storage);
            const auto *weights = static_cast<const float *>(args.mix.projections[0].floatingWeights);
            const auto &own = all[row];
            if (own.prior) residual::update(writeOf(args, own), weights, worker, bank, residual::Arriving{own.priorSum, own.prior, own.routed});
            else residual::loadStreams(own.streams, weights, worker, bank);
            residual::mix(banks[row].residual, all.tag(row), worker, bank);
            residual::collapse(readOf(args, own), banks[row].residual, all.tag(row), worker, bank);
            all.phase(row).arrive(Hidden);
        }
        if (b() >= roles().early && b() < roles().early + Schedule::kRowBlocks)
        {
            // ---- query A and the raw rows, then the matrices without an FP8 form
            const auto unit = [&] { return b() - roles().early; };
            {
                const bool raw = unit() >= Schedule::kQueryAPanels;
                const unsigned number = raw ? unit() - Schedule::kQueryAPanels : unit();
                const auto &matrix = raw ? exact.rawKV : exact.queryA;
                held_panel::hold<2>(matrix.codes + std::size_t(number) * held_panel::kBytes, held_panel::kRows, panel);
                const unsigned exponent = held_panel::factor<4096>(matrix, 16u * number);
                const unsigned block = (raw ? RowInputs::kRawKV : RowInputs::kQueryA) + number / RowsSchedule::kHolders;
                if (const unsigned r = number % RowsSchedule::kHolders; r < rows)
                {
                    all.phase(r).await(Hidden, residual::kWorkers);
                    publishHiddenInputs(args.read, banks[r].residual, exponent, table.inputs[r], block, all.tag(r), panel);
                }
                projectRows(all, block, held_panel::kRows, [&](unsigned r, const RowInputs::Arrival &from) { frame.inverse[r] = from.inverse; },
                    [&](unsigned r, float y) { if (threadIdx.x < 16u) all[r].normal[raw ? 1 : 0][16u * number + threadIdx.x] = y; }, panel);
                all.common().arrive(raw ? RawState : QueryA); // Joins the block.
            }
            if (const StateMatrices<Selected> matrices{args}; matrices.count())
            {
                __syncthreads();
                held::planTeams(matrices, teams, unit(), Schedule::kRowBlocks);
                held::preloadTeams<8>(matrices, teams);
                static_assert(IndexState == IndexWeights + 1 && States == IndexWeights + 2);
                projectTeamsRows<3>(matrices, teams, rows,
                    [&](unsigned r, float2 (&x)[16]) { held::readTeamInput(banks[r].residual.collapsed, args.read.gain, frame.inverse[r], x); },
                    [&](unsigned r, unsigned entry, float sum) { all[r].normal[matrices.index(entry & 15u)][entry >> 16] = sum; },
                    [&](unsigned r, unsigned group) { all.phase(r).arrive(IndexWeights + group); });
            }
        }
        else if (b() == (Selected ? 0u : 1u))
        {
            // ---- raw rows
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
            {
                const auto head = fixedHead<512, true, ActivationQuant::FP8NopeBF16Rope>(headOf(args.rawFinish, all[r], all[r].normal[1]));
                const HeadConstants constants = headConstants(head);
                all.common().await(RawState, Schedule::kRawPanels);
                finishHead(head, 0u, constants, scratch.head);
                all.phase(r).arrive(RawReady);
            }
        }
        else if (Selected && b() < roles().early)
        {
            // ---- index heads, then the scores: held keys serve every row
            auto &bank = *reinterpret_cast<ScoreBank *>(storage);
            const unsigned scorers = roles().early - 1u, own = (b() - 1u) * kKeysPerTask, stride = scorers * kKeysPerTask, most = visibleKeys(rows - 1u);
            unsigned lastEntry = ~0u; // Last row that completes an entry.
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
                if (completes(r)) lastEntry = r;
            const auto stage = [&](unsigned first) {
                // Entries of this forward lie behind (start() + 1) / 4 - 1.
                if (lastEntry != ~0u && first + kKeysPerTask > start() / 4u) all.phase(lastEntry).await(IndexCommit, 1u);
                stageScoreKeys(indexer, most, first, bank);
            };
            const bool early = own < most && own + kKeysPerTask <= start() / 4u;
            if (early) stageScoreKeys(indexer, most, own, bank);
#pragma unroll 1
            for (unsigned r = 0; r < rows; ++r)
            {
                const auto head = headOf(args.indexFinish, all[r], all[r].indexQuery);
                if (!r) all.common().await(IndexQuery, Schedule::kIndexPanels);
                all.phase(r).await(IndexWeights, Schedule::kRowBlocks);
                const IndexRotation rotation(head); // Not before the wait: it would not fit into the registers.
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
        if (holder() < roles().panels())
        {
            // ---- query B, and the index query in front of it
#pragma unroll 1
            for (unsigned n = holder(); n < roles().panels(); n += roles().query)
            {
                const bool index = Selected && n < Schedule::kIndexPanels;
                const unsigned number = Selected && !index ? n - Schedule::kIndexPanels : n;
                const auto &matrix = index ? exact.indexQuery : exact.queryB;
                const auto *const codes = matrix.codes + std::size_t(number) * held_panel::kBytes;
                if (n < roles().query) held_panel::hold<2>(codes, held_panel::kRows, panel);
                else held_panel::hold<8>(codes, held_panel::kRows, panel);
                const unsigned exponent = held_panel::factor<1024>(matrix, 64u * number);
                if (n < roles().query) all.common().await(QueryA, Schedule::kQueryAPanels);
                projectQueryRows(args.queryBottleneck, exponent, rows, [&](unsigned r) { return all[r].normal[0]; },
                    [&](unsigned r) { return (index ? all[r].indexQuery : all[r].query) + 64u * number; }, panel);
                all.common().arrive(index ? IndexQuery : QueryB);
            }
        }
        if (holder() < heads * rows)
        {
            const unsigned row = holder() / heads, task = holder() % heads;
            const auto head = fixedHead<512, true, ActivationQuant::None>(headOf(args.queryFinish, all[row], all[row].query));
            const HeadConstants constants = headConstants(head);
            all.common().await(QueryB, Schedule::kQueryPanels);
            finishHead(head, task, constants, scratch.head);
            splitQueryHead(attentionOf(sparseArgs.attention, all[row]), task, scratch.head);
            all.phase(row).arrive(Heads);
        }
        // ---- work beside the critical path
        const auto doBeside = [&](unsigned job) {
            __syncthreads();
            if (job == Jobs::Late)
            {
#pragma unroll 1
                for (unsigned r = 0; r < rows; ++r)
                {
                    residual::finish(readOf(args, all[r]), banks[r].residual, all.tag(r), all[r].mixes, *reinterpret_cast<float (*)[8][256]>(storage));
                    // Every partial has arrived, so every worker of this row has received its columns.
                    if (all[r].priorSum.endpoints) ::llaminar2::cuda::inline_rank_sum::retire(all[r].priorSum, args.priorFFN.write.hidden);
                    // The readers of the hidden row and of query A normalize them themselves; the declared outputs follow here.
                    all.phase(r).await(Hidden, residual::kWorkers);
                    residual::publishHidden(readOf(args, all[r]), banks[r].residual, scratch.head.sum);
                    all.common().await(QueryB, Schedule::kQueryPanels);
                    if (Selected) all.common().await(IndexQuery, Schedule::kIndexPanels); // One after the other: nobody waits here, and awaitBoth() needs one more register.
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
                    all.phase(r).await(States, Schedule::kRowBlocks);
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
                        all.phase(r).await(IndexState, Schedule::kRowBlocks);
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
                        all.phase(r).await(States, Schedule::kRowBlocks);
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
            const auto awaitRows = [&](const AttentionPlan &plan, unsigned r, int first, int count) {
                const int last = first + count - 1, raw = plan.strip.raw;
                if (first < raw && last >= raw - (Block ? int(rows) : 1 + int(r)))
#pragma unroll 1
                    for (unsigned j = 0; j < (Block ? rows : r + 1u); ++j) all.phase(j).await(RawReady, 1u);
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
            const auto plan = [&] { // Eight numbers, cheaper to compute than to keep.
                AttentionPlan p(sparseArgs.attention, int(start() + now()), sparseArgs.groups);
                if constexpr (Block) planBlock(p, start(), rows);
                return p;
            };
            // Jobs are dealt out over all attention blocks in this order: for every wave the key tasks of all rows, then their value tasks; the merges come last.
            // A job waits for earlier ones only, so blocks that take their jobs in this order never wait for each other in a circle.
            const auto blocks = [&] { return roles().attention; };
            const auto wave = [&] { return Selected ? 0 : int(parked(frame.wave)); }; // A layer with a shortlist has one wave.
            const auto turn = [&](unsigned firstJob) { return (b() + blocks() - firstJob % blocks()) % blocks(); }; // First task of this block, if the row has that many.
            const auto scored = [&] { // Key tasks of this row up to this wave.
                const auto p = plan();
                unsigned n = p.tasks(0);
#pragma unroll 1
                for (int w = 1; w <= wave(); ++w) n += p.tasks(10 * w);
                return n;
            };
            if constexpr (!Selected)
            {
                put(frame.row, flow::again(rows) - 1u);
                put(frame.waves, unsigned(plan().waves())); // No row has more than the last one.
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
                        fetchRowSlots<Selected, Block>(plan().strip, Block ? rows : now(), plan().position, tile * 16, 16, banks[now()].shortlist, all.tag(now()), slots);
                        stageKeys(sparseArgs.attention, all, slots[threadIdx.x & 15u], bank.keys[threadIdx.x >> 5]);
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
                    if (task() >= plan().strip.pv || wave() >= plan().waves()) continue;
                    auto &bank = *reinterpret_cast<ValueBank *>(storage);
                    auto &kept = reinterpret_cast<KeptValues *>(storage + kKeptAt)[parked(frame.kept)];
                    float m = 0.f, l = 0.f, o[4] = {};
                    awaitRows(plan(), now(), 0, plan().strip.live);
                    stageValueRows<Selected, Block>(sparseArgs.attention, all, now(), plan(), task(), 10 * wave(), bank);
                    all.phase(now()).await(Logits, scored());
                    if (!Selected && wave()) kept.load(m, l, o);
                    multiplyValues(operands(), plan(), task(), 10 * wave(), bank, scores(), m, l, o, Results{banks[now()].discarded, true});
                    if (!Selected && wave() + 1 < plan().waves()) kept.store(m, l, o);
                    all.phase(now()).arrive(Values);
                    put(frame.kept, parked(frame.kept) + 1u);
                }
            }
#pragma unroll 1
            for (put(frame.row, 0u); now() < rows; put(frame.row, now() + 1u))
            {
                const auto half = [&] { return turn(parked(frame.values) + rows * kValueBlocks + now() * halves); };
                if (half() >= halves) continue;
                const float2 rotation = outputRotation(operands(), plan().position, half());
                all.phase(now()).await(Values, unsigned(plan().waves()) * plan().strip.pv);
                mergeHalf(operands(), plan().chunks, half(), rotation);
                all.phase(now()).arrive(Merged);
            }
        }
        else
        {
            if (const unsigned job = b() - roles().firstJob(); job < Jobs::kEnd) doBeside(job); // huge for output blocks in front of the first one
            // ---- low-rank output projection: one panel, all rows
            const unsigned number = b() - roles().attention, block = RowInputs::kOutputA + number / RowsSchedule::kHolders; // sixteen columns each
            held_panel::hold<2>(exact.outputA.codes + std::size_t(number) * held_panel::kBytes, held_panel::kRows, panel);
            const unsigned exponent = held_panel::factor<4096>(exact.outputA, 16u * number);
            if (const unsigned r = number % RowsSchedule::kHolders; r < rows)
            {
                all.phase(r).await(Merged, halves);
                publishStoredInputs(all[r].attention + (number >> 6) * 4096u, exponent, table.inputs[r], block, all.tag(r), panel); // the eight heads of this group
            }
            projectRows(all, block, held_panel::kRows, [](unsigned, const RowInputs::Arrival &) {},
                [&](unsigned r, float y) { if (threadIdx.x < 16u) all[r].low[16u * number + threadIdx.x] = y; }, panel);
            all.common().arrive(LowRank);
        }
        // ---- output projection
        if (const auto own = roles().outputColumns(b()); own.count)
        {
            __syncthreads();
            const unsigned codeRows = 4u * own.count, column = own.first + min(threadIdx.x, own.count - 1u);
            const auto *const codes = exact.outputB.codes + std::size_t(own.first) * 4096u;
            if (b() < roles().attention) held_panel::hold<4>(codes, codeRows, panel);
            else held_panel::hold<8>(codes, codeRows, panel);
            const unsigned exponent = held_panel::factor<4096>(exact.outputB, own.first);
            const unsigned block = RowInputs::kOutputB + own.first / 128u;
            if (const unsigned r = RowsSchedule::outputProducer(roles(), b()); r < rows)
            {
                all.common().await(LowRank, kOutputBlocks);
                publishStoredInputs(all[r].low, exponent, table.inputs[r], block, all.tag(r), panel);
            }
            projectRows(all, block, codeRows, [](unsigned, const RowInputs::Arrival &) {}, [&](unsigned r, float y) {
                if (threadIdx.x < own.count)
                {
                    const auto &to = all[r].outputSum;
                    all[r].output[column] = y;
                    if (to.endpoints) ::llaminar2::cuda::inline_rank_sum::send(to, column, y, ::llaminar2::cuda::inline_rank_sum::epochOf(to, column));
                }
            }, panel);
            __syncthreads();
        }
        // ---- the ring, behind its last reader: every row is merged before LowRank
        if (!Block && b() == roles().firstJob() + Jobs::RawRing)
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

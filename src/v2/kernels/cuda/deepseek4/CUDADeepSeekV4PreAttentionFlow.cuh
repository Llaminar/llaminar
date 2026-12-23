/** @file CUDADeepSeekV4PreAttentionFlow.cuh
 * @brief The whole pre-attention kernel of one decode row as a dataflow, without a barrier of the whole grid.
 *
 * Only a quarter of the projected columns is on the critical path. With a barrier after each phase everything waits for all of them.
 * Here each block has a fixed list of jobs and waits for exactly the events it needs:
 *
 *   early blocks   residual streams (32), one ring of query columns, index heads, scores, raw row, selection
 *   row stream     columns that read the normalized row (K = 4096): query A first, then the state of the shortlist
 *   query stream   columns that read query A (K = 1024): index query first, then query B; then the query heads
 *   attention      key blocks and value blocks. The value side reads its keys while the scores are still being computed
 *   output         the last 256 blocks hold the first weights of the low-rank output projection while the attention runs
 *
 * Weights whose turn is known are in shared memory before their input exists. Streams keep few bytes in flight: that already saturates HBM,
 * and a longer queue would delay every short dependent request. Every value is computed by the chains and folds of the program with phases
 * (CUDADeepSeekV4DecodePreSum.inc), so all results keep their bits.
 *
 * Requires what DeepSeekV4DecodePreSum.h admits for DecodeAttentionLayout::HopperFlow: SM90, prepared FP8 planes, E4M3 index keys, four output
 * groups and three resident blocks on enough SMs. Included after the ingress, output and sparse operand definitions.
 */
#pragma once
#include "CUDADeepSeekV4FlowShortlist.cuh"
#include "CUDADeepSeekV4FlowSignals.cuh"
#include "CUDADeepSeekV4FlowColumns.cuh"
#include "CUDADeepSeekV4FlowResidual.cuh"
#include "CUDADeepSeekV4PreSumDevice.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 // The attention leaves exist in this device pass only.
namespace llaminar2::deepseek4::cuda::pre_attention_flow
{
    namespace held = held_columns;
    namespace sparse = cuda_detail::pre_sum;
    enum Event : unsigned
    {
        Hidden, QueryA, IndexState, RawState, States, IndexCommit, IndexQuery, IndexHeads, Scores, QueryB, Heads, Fold,
        RawReady, Picking, EntryReady, Logits, Values, Merged, LowRank, EventCount
    };
    static_assert(EventCount <= flow::Signals::kEvents);
    using Schedule = decode_flow::PreAttentionSchedule;
    using Bank = decode_flow::PreAttentionBank;
    constexpr unsigned kOutputBlocks = Schedule::kOutputBlocks, kValueBlocks = Schedule::kValueBlocks, kRawBlocks = Schedule::kRawBlocks;
    using Weights = decode_flow::PreAttentionWeights;
    using held::issueWord;

    // ---------------------------------------------------------------------------------------------- projections of the normalized row
    /** @brief They come in the order in which somebody waits for them: query A, state of the shortlist, raw row, states of the compressors. */
    template <bool Selected> struct RowMatrices
    {
        const DecodeIngressArgs &args;
        const Weights &exact;
        __device__ __forceinline__ unsigned index(unsigned m) const { return Selected ? 0x3216540u >> 4u * m & 15u : m; }
        __device__ __forceinline__ unsigned count() const { return args.normalized.count; }
        __device__ __forceinline__ unsigned columns(unsigned m) const { return unsigned(args.normalized.projections[index(m)].columns); }
        __device__ __forceinline__ bool isExact(unsigned m) const { return index(m) < 2u; }
        __device__ __forceinline__ unsigned group(unsigned m) const { return Selected ? (m < 1u ? 0u : m < 4u ? 1u : m < 5u ? 2u : 3u) : (m < 1u ? 0u : m < 2u ? 2u : 3u); }
        __device__ __forceinline__ held::Matrix operator()(unsigned m) const
        {
            const unsigned j = index(m);
            const auto &p = args.normalized.projections[j];
            const auto &e = j ? exact.rawKV : exact.queryA;
            return {j < 2u ? e.codes : static_cast<const std::uint8_t *>(p.floatingWeights), j < 2u ? e.exponents : nullptr, p.output, unsigned(p.columns)};
        }
    };
    /** @brief The output projection is one matrix. */
    struct OutputMatrix
    {
        const Weights &exact;
        __device__ __forceinline__ unsigned count() const { return 1u; }
        __device__ __forceinline__ unsigned columns(unsigned) const { return 4096u; }
        __device__ __forceinline__ bool isExact(unsigned) const { return true; }
        __device__ __forceinline__ unsigned group(unsigned) const { return 0u; }
        __device__ __forceinline__ held::Matrix operator()(unsigned) const { return {exact.outputB.codes, exact.outputB.exponents, nullptr, 4096u}; }
    };

    // ---------------------------------------------------------------------------------------------- query columns
    // K = 1024: one warp projects one column at a time.
    struct QueryBank
    {
        static constexpr unsigned kSlots = 8; ///< Columns per warp that wait. Without a shortlist that is the whole share, with one it is at least the index query.
        unsigned char ring[8][kSlots][1024];
        float row[1024]; ///< Normalized query A.
        float sum[256];
        struct Share
        {
            decode_flow::ColumnRange lead, main;
        } share[8]; ///< What each warp projects.
    };
    /**
     * @brief Write down the columns of every warp: neighbours of the index query, then neighbours of query B. The shortlist runs while query B is
     * still being projected.
     */
    __device__ __forceinline__ void planQuery(const DecodeIngressArgs &args, const Schedule &roles, unsigned holder, QueryBank &s)
    {
        const unsigned owner = holder * 8u + (threadIdx.x >> 5), owners = roles.holders() * 8u;
        const auto &p = args.bottleneck;
        QueryBank::Share own;
        if (p.count == 2u) own.lead = decode_flow::ownColumns(owner, owners, unsigned(p.projections[1].columns));
        own.main = decode_flow::ownColumns(owner, owners, unsigned(p.projections[0].columns));
        if (!(threadIdx.x & 31u)) s.share[threadIdx.x >> 5] = own;
        __syncwarp();
    }
    struct QueryColumn
    {
        const std::uint8_t *codes, *factors;
        float *output;
    };
    /** @return Column number @p n of a share. */
    __device__ __forceinline__ QueryColumn queryColumn(const DecodeIngressArgs &args, const Weights &exact, const QueryBank::Share &own, unsigned n)
    {
        const bool lead = n < own.lead.count;
        const auto &m = lead ? exact.indexQuery : exact.queryB;
        const unsigned column = lead ? own.lead.first + n : own.main.first + n - own.lead.count;
        return {m.codes + std::size_t(column) * 1024u, m.exponents + (column >> 7) * 8u, args.bottleneck.projections[lead ? 1 : 0].output + column};
    }
    __device__ __forceinline__ void issueQuery(const DecodeIngressArgs &args, const Weights &exact, QueryBank &s, unsigned n)
    {
        const unsigned lane = held::thread() & 31u, warp = held::thread() >> 5;
        const auto &own = s.share[warp];
        if (n < own.lead.count + own.main.count)
        {
            const std::uint8_t *from = queryColumn(args, exact, own, n).codes + lane * 16u;
#pragma unroll
            for (unsigned q = 0; q < 2; ++q) held::copy16(s.ring[warp][n % QueryBank::kSlots] + q * 512u + lane * 16u, from + q * 512u);
        }
        held::closeGroup();
    }
    /** @brief Load the first columns while the grid still waits for query A. */
    __device__ __forceinline__ void holdQuery(const DecodeIngressArgs &args, const Weights &exact, QueryBank &s)
    {
#pragma unroll 1
        for (unsigned n = 0; n < QueryBank::kSlots; ++n)
        {
            issueQuery(args, exact, s, n);
            if (n + 1u < QueryBank::kSlots) held::awaitAllBut<1>();
        }
    }
    /** @brief Query A in shared memory, normalized by every reader itself: cheaper than one more trip through a single block. */
    __device__ __forceinline__ void normalizeBottleneck(const HeadNormRopeArgs &a, QueryBank &s)
    {
        const unsigned t = threadIdx.x;
        if (a.headDim != 1024 || a.rope.ropeDim || a.quant != ActivationQuant::None) cuda_detail::invalidDeviceState();
        float x[4], gain[4];
#pragma unroll
        for (unsigned k = 0; k < 4; ++k)
        {
            x[k] = a.data[t + 256u * k];
            gain[k] = a.gain ? a.gain[t + 256u * k] : 1.0f;
        }
        if (a.normalize)
        {
            float partial = 0.f;
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) partial = fmaf(x[k], x[k], partial);
            const float inv = cuda_detail::originalRMSInverse(cuda_detail::reduce256(partial, s.sum), a.headDim, a.eps);
#pragma unroll
            for (unsigned k = 0; k < 4; ++k) x[k] = x[k] * inv * gain[k];
        }
#pragma unroll
        for (unsigned k = 0; k < 4; ++k) s.row[t + 256u * k] = x[k];
        __syncthreads();
    }
    /** Four chains per lane and half of one column. */
    struct QueryChains
    {
        float even[4], odd[4];
        /** @brief Add step @p k. @param codes Its two codes in bits 0 to 15. @param x Input values, already multiplied by the factor of the block. */
        __device__ __forceinline__ void add(unsigned k, unsigned codes, float2 x)
        {
            const float2 w = held::decodeCodes(codes);
            even[k & 3u] = fmaf(x.x, w.x, even[k & 3u]);
            odd[k & 3u] = fmaf(x.y, w.y, odd[k & 3u]);
        }
        /** @return Both halves of this lane. */
        __device__ __forceinline__ float2 join() const
        {
            return make_float2((even[0] + even[2]) + (even[1] + even[3]), (odd[0] + odd[2]) + (odd[1] + odd[3]));
        }
        /** @return Sum of the column in lane zero. @param v join() of every lane. */
        __device__ __forceinline__ static float fold(float2 v)
        {
#pragma unroll
            for (int stride = 16; stride; stride >>= 1)
            {
                v.x += __shfl_down_sync(0xffffffffu, v.x, stride);
                v.y += __shfl_down_sync(0xffffffffu, v.y, stride);
            }
            return v.x + v.y;
        }
    };
    /**
     * @brief Project all columns of this holder: its ring, then the stream. @p indexed runs once all warps have left the index query.
     * Input values stay in registers. With the row in shared memory each column would read four times as many bytes of input as of weights.
     * Everything else about a column follows from its number. State kept between columns would not fit beside the input.
     */
    template <class Milestone>
    __device__ __forceinline__ void projectQuery(const DecodeIngressArgs &args, const Weights &exact, QueryBank &s, const Milestone &indexed)
    {
        const unsigned lane = held::thread() & 31u, warp = held::thread() >> 5;
        float2 x[16];
        const auto *row = reinterpret_cast<const float2 *>(s.row) + lane;
#pragma unroll
        for (unsigned k = 0; k < 16; ++k) x[k] = row[k * 32u];
#pragma unroll 1
        for (unsigned n = 0;; ++n)
        {
            const auto &own = s.share[warp];
            if (args.bottleneck.count == 2u && n == own.lead.count) indexed(); // Every warp comes here once, whatever the size of its share.
            if (n == own.lead.count + own.main.count) break;
            const std::uint8_t *const now = n ? queryColumn(args, exact, own, n - 1u).factors : nullptr, *const next = queryColumn(args, exact, own, n).factors;
            if (next != now)
                held::moveInput<8>(now, next, 0u, [&](unsigned k, float f) {
                    x[k].x *= f;
                    x[k].y *= f;
                });
            // Column n + kAhead leaves as soon as column n is used up, once the first filling of the ring reaches so far.
            const unsigned refill = n + held::kAhead;
            held::awaitAllBut(max(QueryBank::kSlots, refill) - 1u - n);
            __syncwarp();
            const unsigned char *codes = s.ring[warp][n % QueryBank::kSlots] + 2u * lane;
            QueryChains chains = {};
#pragma unroll
            for (unsigned k = 0; k < 16; ++k) chains.add(k, *reinterpret_cast<const unsigned short *>(codes + 64u * k), x[k]);
            const float2 halves = chains.join(); // Eight registers become two before the refill needs some.
            __syncwarp();
            if (refill >= QueryBank::kSlots) issueQuery(args, exact, s, refill);
            const float sum = QueryChains::fold(halves);
            if (!lane) *queryColumn(args, exact, own, n).output = sum;
        }
    }

    // ---------------------------------------------------------------------------------------------- heads
    /** @brief Everything a head transform needs besides the head. Read and computed before the head exists. */
    struct HeadConstants
    {
        float gain[2] = {1.0f, 1.0f}, cosine = 1.f, sine = 0.f;
    };
    __device__ __forceinline__ HeadConstants headConstants(const HeadNormRopeArgs &a)
    {
        HeadConstants c;
        const int t = threadIdx.x;
        if (a.gain && t < a.headDim) c.gain[0] = a.gain[t];
        if (a.gain && t + 256 < a.headDim) c.gain[1] = a.gain[t + 256];
        if (t < a.rope.ropeDim / 2)
        {
            const float angle = static_cast<float>(a.positions[0]) * math::ropeFrequency(a.rope, t);
            c.cosine = cosf(angle);
            c.sine = a.inverse ? -sinf(angle) : sinf(angle);
        }
        return c;
    }
    constexpr float kHadamard128 = 0.08838834764831845f; ///< hadamardScale(128). At run time that is a double-precision root and a division.
    /** @brief hadamardShared() for a power of two, two stages per join and without divisions. Each value goes through the same additions. */
    __device__ __forceinline__ void hadamard(float *vec, int n)
    {
        const int t = threadIdx.x;
        int h = 1;
#pragma unroll 1
        for (; 2 * h < n; h *= 4)
        {
            if (t < n / 4)
            {
                const int low = t & (h - 1), i = ((t - low) << 2) + low;
                const float a = vec[i], b = vec[i + h], c = vec[i + 2 * h], d = vec[i + 3 * h];
                const float ab = qat::addRn(a, b), ba = qat::subRn(a, b), cd = qat::addRn(c, d), dc = qat::subRn(c, d);
                vec[i] = qat::addRn(ab, cd);
                vec[i + h] = qat::addRn(ba, dc);
                vec[i + 2 * h] = qat::subRn(ab, cd);
                vec[i + 3 * h] = qat::subRn(ba, dc);
            }
            __syncthreads();
        }
        if (h < n)
        {
            for (int k = t; k < n / 2; k += 256)
            {
                const float x = vec[k], y = vec[k + h];
                vec[k] = qat::addRn(x, y);
                vec[k + h] = qat::subRn(x, y);
            }
            __syncthreads();
        }
        const float scale = n == 128 ? kHadamard128 : qat::hadamardScale(n);
        for (int c = t; c < n; c += 256) vec[c] = qat::mulRn(vec[c], scale);
        __syncthreads();
    }
    /**
     * @brief The same description with the fields that this call site fixes as constants. Checked at run time, folded at compile time.
     * Without this every call site carries the code of all quantizations. Each of those pieces runs once per launch, and a jump over
     * a hundred kilobytes of code that never runs waits for memory while the weight streams keep it busy.
     */
    template <int Dim, bool Normalize, ActivationQuant Quant> __device__ __forceinline__ HeadNormRopeArgs fixedHead(const HeadNormRopeArgs &a)
    {
        if (a.headDim != Dim || a.normalize != Normalize || a.quant != Quant) cuda_detail::invalidDeviceState();
        HeadNormRopeArgs b = a;
        b.headDim = Dim;
        b.normalize = Normalize;
        b.quant = Quant;
        return b;
    }
    template <int Ratio, int Dim, CompressedStream Stream, IndexerStorage Storage>
    __device__ __forceinline__ IngressCompactStateBinding fixedState(const IngressCompactStateBinding &a)
    {
        const auto &g = a.pool.geometry;
        if (g.ratio != Ratio || g.headDim != Dim || g.stream != Stream || (Stream == CompressedStream::Indexer && g.indexerStorage != Storage)) cuda_detail::invalidDeviceState();
        IngressCompactStateBinding b = a;
        b.pool.geometry.ratio = Ratio;
        b.pool.geometry.headDim = Dim;
        b.pool.geometry.stream = Stream;
        b.pool.geometry.indexerStorage = Storage;
        return b;
    }
    /** @brief executeHeadNormRopeTile() with its constants at hand. The finished head stays in scratch.head. */
    __device__ __forceinline__ void finishHead(const HeadNormRopeArgs &a, unsigned task, const HeadConstants &c,
                                               cuda_detail::HeadNormRopeTileScratch &s)
    {
        const int t = threadIdx.x, dim = a.headDim;
        if (dim > 512 || a.rope.ropeDim > 512) cuda_detail::invalidDeviceState();
        float *v = a.data + std::size_t(task) * dim;
        const bool first = t < dim, second = t + 256 < dim;
        float x0 = first ? v[t] : 0.f, x1 = second ? v[t + 256] : 0.f;
        if (a.normalize)
        {
            float partial = 0.f;
            if (first) partial = fmaf(x0, x0, partial);
            if (second) partial = fmaf(x1, x1, partial);
            const float inv = cuda_detail::originalRMSInverse(cuda_detail::reduce256(partial, s.sum), dim, a.eps);
            x0 = x0 * inv * c.gain[0];
            x1 = x1 * inv * c.gain[1];
        }
        if (first) s.head[t] = x0;
        if (second) s.head[t + 256] = x1;
        __syncthreads();
        if (a.rope.ropeDim > 0)
        {
            float *tail = s.head + (dim - a.rope.ropeDim);
            if (t < a.rope.ropeDim / 2)
            {
                const float y0 = tail[2 * t], y1 = tail[2 * t + 1];
                tail[2 * t] = y0 * c.cosine - y1 * c.sine;
                tail[2 * t + 1] = y0 * c.sine + y1 * c.cosine;
            }
            __syncthreads();
        }
        if (a.quant == ActivationQuant::HadamardE4M3) hadamard(s.head, dim);
        else cuda_detail::quantizeShared(a.quant, s.head, dim, a.rope.ropeDim, s.exponents);
        float *const out = a.data + std::size_t(flow::again(task)) * dim;
        if (first) out[t] = s.head[t];
        if (second) out[t + 256] = s.head[t + 256];
        __syncthreads();
    }
    /**
     * @brief Where the results of a program go: to their readers, or in a rehearsal to a place that nobody reads.
     *
     * Most programs of this kernel run once per launch, behind a long wait, and the weights of a layer have pushed their code out of all caches.
     * Fetching it from the busy HBM can take longer than the work itself. A block that has to wait therefore runs its program once on
     * finished rows of earlier steps. An address instead of a branch keeps the computation in front of the store: behind a branch the
     * compiler would skip it, and its code would stay cold.
     */
    struct Results
    {
        std::uint64_t *discarded;
        bool publish;
        template <class T> __device__ __forceinline__ T &operator()(T *to) const { return *(publish ? to : reinterpret_cast<T *>(discarded + threadIdx.x)); }
    };

    /**
     * @brief finishHead() and packIndexHead() of one 128-channel E4M3 head in the registers of one warp: channel lane + 32 r is x[r].
     * The transform goes through the same additions in the same order. Without shared memory there is no barrier left, and barriers are
     * slow while two other blocks of the SM stream weights.
     */
    struct IndexRotation
    {
        float cosine[2], sine[2];
        __device__ __forceinline__ explicit IndexRotation(const HeadNormRopeArgs &a)
        {
#pragma unroll
            for (int r = 0; r < 2; ++r)
            {
                const float angle = static_cast<float>(a.positions[0]) * math::ropeFrequency(a.rope, r * 16 + (int(threadIdx.x) & 31) / 2);
                cosine[r] = cosf(angle);
                sine[r] = a.inverse ? -sinf(angle) : sinf(angle);
            }
        }
    };
    __device__ __forceinline__ void finishIndexHead(const HeadNormRopeArgs &a, unsigned head, const IndexRotation &rotation, float *partial, bool pack)
    {
        constexpr unsigned full = 0xffffffffu;
        const unsigned lane = threadIdx.x & 31u;
        if (a.headDim != 128 || a.rope.ropeDim != 64 || a.normalize || a.quant != ActivationQuant::HadamardE4M3) cuda_detail::invalidDeviceState();
        float *const v = a.data + std::size_t(head) * 128u;
        float x[4];
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) x[r] = v[lane + 32u * r];
#pragma unroll
        for (unsigned r = 0; r < 2; ++r)
        {
            const float own = x[2u + r], mate = __shfl_xor_sync(full, own, 1), c = rotation.cosine[r], s = rotation.sine[r];
            x[2u + r] = lane & 1u ? fmaf(mate, s, own * c) : fmaf(own, c, -(mate * s)); // Which product is fused decides the last bit.
        }
#pragma unroll
        for (unsigned h = 1; h < 32; h *= 2)
#pragma unroll
            for (unsigned r = 0; r < 4; ++r)
            {
                const float mate = __shfl_xor_sync(full, x[r], h);
                x[r] = lane & h ? qat::subRn(mate, x[r]) : qat::addRn(x[r], mate);
            }
        const float a0 = qat::addRn(x[0], x[1]), a1 = qat::subRn(x[0], x[1]), b0 = qat::addRn(x[2], x[3]), b1 = qat::subRn(x[2], x[3]);
        x[0] = qat::mulRn(qat::addRn(a0, b0), kHadamard128);
        x[1] = qat::mulRn(qat::addRn(a1, b1), kHadamard128);
        x[2] = qat::mulRn(qat::subRn(a0, b0), kHadamard128);
        x[3] = qat::mulRn(qat::subRn(a1, b1), kHadamard128);
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) v[lane + 32u * r] = x[r];
        if (!pack) return;
        float peak = 0.f;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r)
        {
            x[r] = qat::decodeBF16(qat::encodeBF16(x[r]));
            peak = fmaxf(peak, fabsf(x[r]));
        }
#pragma unroll
        for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(full, peak, d));
        const float scale = qat::exp2i(qat::fp8ScaleExponent(peak));
        if (!lane) partial[sparse::kQueryScales + head] = scale;
        auto *const bytes = reinterpret_cast<std::uint8_t *>(partial + sparse::kQueryCodes + head * 32u);
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) bytes[lane + 32u * r] = qat::encodeE4M3(x[r] / scale);
    }
    /** @brief Split one finished query head into the exact BF16 fragments of the key products. */
    __device__ __forceinline__ void splitQueryHead(const SparseAttentionArgs &a, unsigned task, const cuda_detail::HeadNormRopeTileScratch &s)
    {
        const unsigned pair = threadIdx.x, stripe = pair >> 5, k = (pair >> 3) & 3;
        const unsigned lane = (task & 7) * 4 + (pair & 3), i = ((task >> 3) & 1) + 2 * ((pair >> 2) & 1);
        std::uint32_t limb[3];
        cuda_detail::splitBF16(s.head[2 * pair], s.head[2 * pair + 1], limb);
        float *dst = a.partial + sparse::kFragments + ((task >> 4) * 8 + stripe) * 1536 + k * 384 + i * 32 + lane;
#pragma unroll
        for (unsigned z = 0; z < 3; z++)
        {
            dst[z * 128] = __uint_as_float(limb[z]);
            // A final half tile has no second set of eight heads. Initialize only the private MMA lanes.
            if ((task & 8u) == 0 && task + 8 >= unsigned(a.heads)) dst[z * 128 + 32] = 0.f;
        }
    }

    /**
     * @brief commitCompressorSingleRow() for ratio 4 with the eight history rows requested together.
     * Every fourth position completes a pool entry. Read one after another, as the shared program does, its rows cost sixteen round trips.
     */
    template <int Ratio, int Dim, CompressedStream Kind, IndexerStorage Storage>
    __device__ __forceinline__ void commitRow(const IngressCompactStateBinding &binding, int position, cuda_detail::CompressorIntervalScratch &bank)
    {
        const IngressCompactStateBinding state = fixedState<Ratio, Dim, Kind, Storage>(binding);
        const auto &a = state.pool;
        const auto &g = a.geometry;
        static_assert(Ratio == 4 && Dim <= 512);
        const int d = g.headDim, width = g.projectionWidth(), block = position / 4, t = threadIdx.x;
        if (position < 0 || block >= g.poolRows) cuda_detail::invalidDeviceState();
        if (position % 4 == 3)
        {
            float sq = 0.0f;
#pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                const int c = t + 256 * half;
                if (c >= d) continue;
                float score[8], kv[8];
#pragma unroll
                for (int e = 0; e < 8; ++e)
                {
                    // Entries 0..3 belong to the previous interval, 4..7 to the one that ends here.
                    const int p = position - 7 + e, channel = e < 4 ? c : d + c;
                    const std::size_t at = std::size_t(p < 0 ? 0 : p % 8) * width + channel;
                    score[e] = e == 7 ? a.score[channel] : a.stateScore[at];
                    kv[e] = e == 7 ? a.kv[channel] : a.stateKV[at];
                }
                score[7] = score[7] + a.ape[std::size_t(position % 4) * width + d + c];
                float m = -FLT_MAX;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (position - 7 + e >= 0) m = fmaxf(m, score[e]);
                float sum = 0.0f, acc = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    if (position - 7 + e >= 0)
                    {
                        const float w = expf(score[e] - m);
                        sum += w;
                        acc = fmaf(w, kv[e], acc);
                    }
                const float value = acc / sum;
                bank.vec[c] = value;
                sq = fmaf(value, value, sq);
            }
            cuda_detail::finishCompletedCompressorInterval(a, block, sq, bank);
            __syncthreads();
        }
        cuda_detail::writeCompressorCurrentCarry(a, state.stateKV, state.stateScore, position);
    }

    // ---------------------------------------------------------------------------------------------- shortlist
    constexpr unsigned kKeysPerTask = 160u;
    struct ScoreBank
    {
        float dots[64][163]; // the same for the stores of the products
        // The products read eight keys, and eight query heads, at once. Rows of 128 bytes would lie in the same banks of shared memory and serve
        // one lane at a time; four more words per row spread them.
        unsigned key[160][36], query[64][36];
        float weights[64], scales[64], keys[160];
    };
    __device__ __forceinline__ const std::uint8_t *indexKeyRow(const IndexerTopKArgs &i, unsigned visible, unsigned k)
    {
        return i.pool + std::size_t(k < visible ? k : 0u) * 132; // a dead row reads row zero and is masked
    }
    /** @brief Load the 160 keys of one task with their scales. They exist before this launch does. */
    __device__ __forceinline__ void stageScoreKeys(const IndexerTopKArgs &i, unsigned visible, unsigned first, ScoreBank &s)
    {
        const unsigned tid = flow::again(threadIdx.x); // Every call computes its addresses itself; kept from an earlier one, they would occupy registers.
        unsigned word[20];
#pragma unroll
        for (unsigned k = 0; k < 20; ++k) word[k] = issueWord(indexKeyRow(i, visible, first + ((tid + 256u * k) >> 5)) + (tid & 31u) * 4u);
        const unsigned scale = issueWord(indexKeyRow(i, visible, first + (tid < 160u ? tid : 0u)) + 128);
#pragma unroll
        for (unsigned k = 0; k < 20; ++k) s.key[(tid + 256u * k) >> 5][tid & 31u] = word[k];
        if (tid < 160u) s.keys[tid] = __uint_as_float(scale);
        __syncthreads();
    }
    /** @brief The scores of 160 staged keys: a score is one serial chain over 64 heads, so more keys cost hardly more time. */
    __device__ __forceinline__ void scoreWide(const IndexerTopKArgs &i, const float *partial, unsigned visible, unsigned first, ScoreBank &s)
    {
        const unsigned tid = flow::again(threadIdx.x), warp = tid >> 5, g = (tid >> 2) & 7u, t = tid & 3u, head = (warp >> 1) * 16 + g;
        {
            unsigned code[8];
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) code[k] = issueWord(partial + sparse::kQueryCodes + tid + 256u * k);
            // The weights of the heads are projections of this step, like the query. See the wait for IndexState.
            const unsigned factor = issueWord((tid & 64u ? i.weights : partial + sparse::kQueryScales) + (tid & 63u));
#pragma unroll
            for (unsigned k = 0; k < 8; ++k) s.query[(tid + 256u * k) >> 5][tid & 31u] = code[k];
            if (tid < 64u) s.scales[tid] = __uint_as_float(factor);
            else if (tid < 128u) s.weights[tid - 64u] = __uint_as_float(factor);
            __syncthreads();
        }
#pragma unroll 1
        for (unsigned tile = warp & 1u; tile < 20u; tile += 2u)
        {
            const unsigned base = tile * 8u, *kb = s.key[base + g] + t;
            const bool live = first + base + g < visible;
            float dot[4] = {};
#pragma unroll
            for (unsigned b = 0; b < 4; ++b)
            {
                const unsigned *q = s.query[head] + b * 8u + t;
                const unsigned b0 = live ? kb[b * 8u] : 0u, b1 = live ? kb[b * 8u + 4u] : 0u;
                asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                    : "r"(q[0]), "r"(q[8 * 36]), "r"(q[4]), "r"(q[8 * 36 + 4]), "r"(b0), "r"(b1));
            }
#pragma unroll
            for (unsigned j = 0; j < 2; ++j)
            {
                s.dots[head][base + t * 2 + j] = dot[j];
                s.dots[head + 8][base + t * 2 + j] = dot[2 + j];
            }
        }
        __syncthreads();
        if (tid < 160)
        {
            const unsigned own = first + tid;
            if (own < visible)
            {
                float score = 0.f;
#pragma unroll 16
                for (unsigned h = 0; h < 64; ++h)
                    score = qat::indexerAccumulate(score, s.dots[h][tid] * (s.keys[tid] * s.scales[h]), s.weights[h], i.weightScale);
                i.scores[own] = score;
            }
        }
        __syncthreads();
    }
    // ---------------------------------------------------------------------------------------------- attention
    /** @brief The live row, its partitions and its waves of at most ten key tiles per partition. */
    struct AttentionPlan
    {
        int position, chunks;
        sparse::StripPlan strip;
        __device__ __forceinline__ static int count(const SparseAttentionArgs &a, int position)
        {
            const int raw = min(position + 1, 128);
            const bool selected = a.access == CompressedAccess::Selected;
            const int compact = selected ? min(512, (position + 1) / 4) : a.access == CompressedAccess::None ? 0 : (position + 1) / 128;
            const int per = (raw + (selected ? 512 : compact) + 63) / 64;
            return 1 + (raw + compact - 1) / (16 * per);
        }
        __device__ __forceinline__ AttentionPlan(const SparseAttentionArgs &a, int at, unsigned groups)
            : position(at), chunks(count(a, at)), strip(a, at, count(a, at), int(groups)) {}
        __device__ __forceinline__ int waves() const { return (strip.per + 9) / 10; }
        __device__ __forceinline__ int width(int base) const { return min(10, strip.per - base); }
        /** @return Key tasks of the wave that starts at tile @p base of every partition. */
        __device__ __forceinline__ unsigned tasks(int base) const
        {
            const int last = min(width(base), max(0, strip.tiles - (chunks - 1) * strip.per - base));
            return unsigned(((chunks - 1) * width(base) + last) * strip.groups);
        }
        /** @return Global key task of one job of the wave. */
        __device__ __forceinline__ unsigned task(unsigned job, int base) const
        {
            const unsigned chunk = job / unsigned(width(base) * strip.groups);
            return job + (chunk * unsigned(strip.per - width(base)) + base) * strip.groups;
        }
    };
    /** @brief Products of one tile of sixteen staged keys with one group of sixteen heads: the second half of qkStrip(). */
    __device__ __forceinline__ void multiplyKeys(const SparseAttentionArgs &a, const sparse::StripPlan &plan, unsigned task,
                                                 cuda_detail::SparsePartitionScratch &s, const sparse::QKWave &wave, unsigned job, const Results &result)
    {
        const int lane = threadIdx.x & 31, w = threadIdx.x / 32, g = lane / 4, t = lane % 4;
        const int group = task % plan.groups;
        const auto *fragments = a.partial + sparse::kFragments + (group * 8 + w) * 1536 + lane;
        float score[2][4] = {};
#pragma unroll 1
        for (int first = 0; first < 4; first += 2)
        {
            unsigned af[2][3][4];
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int z = 0; z < 3; ++z)
#pragma unroll
                    for (int i = 0; i < 4; ++i) af[k][z][i] = issueWord(fragments + (first + k) * 384 + z * 128 + i * 32);
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int z = 0; z < 3; ++z)
#pragma unroll
                    for (int n = 0; n < 2; ++n)
                    {
                        const auto *b = reinterpret_cast<unsigned *>(s.keys[w][n * 8 + g]) + (first + k) * 8 + t;
                        cuda_detail::mmaBF16(score[n], af[k][z], b[0], b[4]);
                    }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
        {
            *reinterpret_cast<float2 *>(&s.partial[w][g][n * 8 + t * 2]) = make_float2(score[n][0], score[n][1]);
            *reinterpret_cast<float2 *>(&s.partial[w][g + 8][n * 8 + t * 2]) = make_float2(score[n][2], score[n][3]);
        }
        __syncthreads();
        float sum = 0.f;
#pragma unroll
        for (int z = 0; z < 8; ++z) sum += s.partial[z][threadIdx.x / 16][lane & 15];
        if (wave.live(group, threadIdx.x)) result(wave.tile(job / plan.groups, group) + threadIdx.x) = sum * a.scale;
    }

    /** @brief Four key rows per lane. All of them leave before the first is needed: rows come from unrelated
     * pool entries, so one row at a time costs one full memory round trip per row. */
    template <class Rows>
    __device__ __forceinline__ void stageKeyRows(const SparseAttentionArgs &a, int slot, Rows &rows)
    {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int offset = 8 * (lane & 7), d = 64 * warp + offset;
        const bool exact = warp == 7; // The rotary stripe is stored as BF16, the others as FP8 with a scale byte.
        int id[4];
        unsigned w[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            id[k] = __shfl_sync(0xffffffffu, slot, k * 4 + (lane >> 3));
            const bool stored = id[k] != INT_MAX && id[k] != INT_MIN;
            const std::uint8_t *e = a.rawRing;
            if (stored) e = id[k] < 0 ? a.rawRing + static_cast<std::size_t>(~id[k]) * 584
                                      : a.pool + static_cast<std::size_t>(id[k]) * 584;
            const std::uint8_t *codes = e + (exact ? 448 + 2 * offset : d);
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
            if (id[k] == INT_MIN) v = {};
            if (id[k] == INT_MAX)
            {
                unsigned a0[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    a0[i] = unsigned(cuda_detail::exactKeyBF16(a.chunkKV[d + 2 * i], true)) |
                            (unsigned(cuda_detail::exactKeyBF16(a.chunkKV[d + 2 * i + 1], true)) << 16);
                v = make_uint4(a0[0], a0[1], a0[2], a0[3]);
            }
            *reinterpret_cast<uint4 *>(rows[k * 4 + (lane >> 3)] + offset) = v;
        }
    }
    /**
     * Shared memory of a value block. Lanes of one warp read or write different rows at the same column. The odd row lengths put those rows
     * in different banks; with 16 and 4 words per row up to 16 lanes would wait for the same bank.
     */
    struct alignas(16) ValueBank
    {
        unsigned short key[10][16][64];
        unsigned pairs[10][3][32][5];
        float corr[10][16], logits[10][16][17];
        float top[10][16], sum[10][16], carry[2][16]; ///< Per tile and head; carry = running maximum and denominator.
        int slot[10][16];                             ///< Where the rows of the keys are.
    };
    /**
     * @brief StripPlan::slot() of @p count (at most 256) consecutive keys, one per thread, into shared memory.
     * A shortlisted identifier comes from its packet: the wait for the shortlist and the read are one trip.
     */
    template <bool Selected>
    __device__ __forceinline__ void fetchSlots(const SparseAttentionArgs &a, const sparse::StripPlan &strip, int position, int first, int count, const flow::Packet *shortlist, unsigned tag, int *slots, bool live)
    {
        const int t = threadIdx.x, index = first + t;
        if (t < count)
        {
            int slot;
            // A rehearsal runs before the shortlist and the raw row of this step exist. It takes finished rows of earlier steps instead: whoever
            // reads the new raw row checks that it is exact in BF16, and stops the kernel if it is not.
            if (!live) slot = index >= strip.live ? INT_MIN : ~(index & 127);
            else if (Selected && index >= strip.raw && index < strip.live)
            {
                slot = int(flow::collectWord(shortlist + (index - strip.raw), tag));
                if (slot < 0 || slot >= (position + 1) / 4) cuda_detail::invalidDeviceState();
            }
            else slot = index >= strip.live ? INT_MIN : index < strip.raw ? (index == strip.raw - 1 ? INT_MAX : ~((position + 1 - strip.raw + index) & 127)) : index - strip.raw;
            slots[t] = slot;
        }
        __syncthreads();
    }
    /** @brief Load this block's 64 channels of up to ten key tiles: identifiers in one batch, then the rows they name. */
    template <bool Selected>
    __device__ __forceinline__ void stageValues(const SparseAttentionArgs &a, const AttentionPlan &p, unsigned task, int base, const flow::Packet *shortlist, unsigned tag, ValueBank &s, bool live)
    {
        const int slice = task & 7, chunk = task / (8 * p.strip.groups);
        const int first = chunk * p.strip.per + base, count = min(10, min(p.strip.per - base, p.strip.tiles - first));
        const int i = threadIdx.x / 16, j = threadIdx.x & 15, d = slice * 64 + 4 * j;
        fetchSlots<Selected>(a, p.strip, p.position, first * 16, count * 16, shortlist, tag, s.slot[0], live);
#pragma unroll 1
        for (int from = 0; from < count; from += 5)
        {
            int id[5];
            unsigned word[5][2];
#pragma unroll
            for (int k = 0; k < 5; ++k)
            {
                id[k] = from + k < count ? s.slot[from + k][i] : INT_MIN;
                const std::uint8_t *e = a.rawRing;
                if (id[k] != INT_MAX && id[k] != INT_MIN)
                    e = id[k] < 0 ? a.rawRing + static_cast<std::size_t>(~id[k]) * 584 : a.pool + static_cast<std::size_t>(id[k]) * 584;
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
                    if (id[k] == INT_MIN) lo = hi = 0u;
                    if (id[k] == INT_MAX)
                    {
                        lo = unsigned(cuda_detail::exactKeyBF16(a.chunkKV[d], true)) | (unsigned(cuda_detail::exactKeyBF16(a.chunkKV[d + 1], true)) << 16);
                        hi = unsigned(cuda_detail::exactKeyBF16(a.chunkKV[d + 2], true)) | (unsigned(cuda_detail::exactKeyBF16(a.chunkKV[d + 3], true)) << 16);
                    }
                    *reinterpret_cast<uint2 *>(s.key[from + k][i] + ((4 * j) ^ ((i & 7) * 8))) = make_uint2(lo, hi);
                }
        }
    }
    /**
     * @brief Softmax and value products of one wave on staged keys: the second half of pvStrip().
     * One thread owns one tile of one head and evaluates its sixteen weights, so the maximum and the sum need no shuffles and all
     * tiles run side by side. The additions of a tile keep the 8, 4, 2, 1 tree, the running denominator its order over the tiles.
     */
    __device__ __forceinline__ void multiplyValues(const SparseAttentionArgs &a, const AttentionPlan &p, unsigned task, int base, ValueBank &s,
                                                   const sparse::QKWave &wave, float &m, float &l, float (&o)[4], const Results &result)
    {
        const int slice = task & 7, group = (task / 8) % p.strip.groups, chunk = task / (8 * p.strip.groups);
        const int first = chunk * p.strip.per + base, count = min(10, min(p.strip.per - base, p.strip.tiles - first)), width = p.width(base);
        const int w = threadIdx.x / 32, lane = threadIdx.x & 31, i = threadIdx.x / 16, j = threadIdx.x & 15;
        const bool liveHead = wave.live(group, threadIdx.x);
        if (!base)
        {
            // Preserve the standalone split header, including the zero-logit identity rows of the final half-filled MMA tile.
            m = liveHead ? (chunk == 0 ? a.sinks[group * 16 + i] : -FLT_MAX) : 0.f;
            l = chunk == 0 ? 1.f : 0.f;
        }
        {
            float x[10];
#pragma unroll
            for (int k = 0; k < 10; ++k)
            {
                // One base and small offsets. Ten complete addresses would need twenty registers at the tightest place of this kernel.
                // A tile that does not exist reads the first one; its values are masked below.
                const unsigned tile = k < count ? unsigned(chunk * width + k) : 0u;
                const float *const bank = tile < 32u ? wave.attention : wave.lowRank;
                x[k] = __uint_as_float(issueWord(bank + (((tile & 31u) * wave.heads + (liveHead ? unsigned(group) : 0u) * 16u) * 16u + threadIdx.x)));
            }
#pragma unroll
            for (int k = 0; k < 10; ++k) s.logits[k][i][j] = liveHead ? x[k] : 0.f;
            if (!j)
            {
                s.carry[0][i] = m;
                s.carry[1][i] = l;
            }
            __syncthreads();
        }
        const int tile = threadIdx.x >> 4, head = threadIdx.x & 15, alive = p.strip.live - (first + tile) * 16; // identifiers of this tile below the live count
        if (tile < count)
        {
            float x[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) x[k] = k < alive ? s.logits[tile][head][k] : -FLT_MAX;
#pragma unroll
            for (int k = 0; k < 8; ++k) x[k] = fmaxf(x[k], x[k + 8]);
#pragma unroll
            for (int k = 0; k < 4; ++k) x[k] = fmaxf(x[k], x[k + 4]);
#pragma unroll
            for (int k = 0; k < 2; ++k) x[k] = fmaxf(x[k], x[k + 2]);
#pragma unroll
            for (int k = 0; k < 1; ++k) x[k] = fmaxf(x[k], x[k + 1]);
            s.top[tile][head] = x[0];
        }
        __syncthreads();
        if (tile < count)
        {
            float before = s.carry[0][head];
#pragma unroll
            for (int k = 0; k < 9; ++k)
                if (k < tile) before = fmaxf(before, s.top[k][head]);
            const float now = fmaxf(before, s.top[tile][head]);
            float e[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) e[k] = k < alive ? expf(s.logits[tile][head][k] - now) : 0.f;
#pragma unroll
            for (int k = 0; k < 16; k += 2)
            {
                const int target = (head & 7) * 4 + (k & 7) / 2, reg = (head >> 3) + 2 * (k >> 3);
                unsigned parts[3];
                cuda_detail::splitBF16(e[k], e[k + 1], parts);
#pragma unroll
                for (int z = 0; z < 3; ++z) s.pairs[tile][z][target][reg] = parts[z];
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) e[k] += e[k + 8];
#pragma unroll
            for (int k = 0; k < 4; ++k) e[k] += e[k + 4];
#pragma unroll
            for (int k = 0; k < 2; ++k) e[k] += e[k + 2];
#pragma unroll
            for (int k = 0; k < 1; ++k) e[k] += e[k + 1];
            s.sum[tile][head] = e[0];
            s.corr[tile][head] = expf(before - now);
        }
        __syncthreads();
        if (threadIdx.x < 16)
        {
            float top = s.carry[0][head], denominator = s.carry[1][head];
#pragma unroll
            for (int k = 0; k < 10; ++k)
                if (k < count)
                {
                    top = fmaxf(top, s.top[k][head]);
                    denominator = denominator * s.corr[k][head] + s.sum[k][head];
                }
            s.carry[0][head] = top;
            s.carry[1][head] = denominator;
        }
        __syncthreads();
        m = s.carry[0][i];
        l = s.carry[1][i];
        const int g = lane / 4, t = lane % 4;
#pragma unroll 1
        for (int k = 0; k < count; ++k)
        {
            const float c0 = s.corr[k][g], c1 = s.corr[k][g + 8];
            o[0] *= c0;
            o[1] *= c0;
            o[2] *= c1;
            o[3] *= c1;
            unsigned b0, b1;
            const auto addr = static_cast<unsigned>(__cvta_generic_to_shared(&s.key[k][lane & 15][8 * (w ^ (lane & 7))]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
#pragma unroll
            for (int z = 0; z < 3; ++z) cuda_detail::mmaBF16(o, *reinterpret_cast<unsigned (*)[4]>(s.pairs[k][z][lane]), b0, b1);
        }
        if (base + 10 < p.strip.per) return; // Earlier partial values stay in registers.
        float *out = a.partial + (group * 4 + chunk) * 16 * 514;
        if (!slice && !j)
        {
            result(out + i) = m;
            result(out + 16 + i) = l;
        }
#pragma unroll
        for (int half = 0; half < 2; ++half)
        {
            if (group * 16 + g + 8 * half >= a.heads) continue;
            const int offset = 32 + (g + 8 * half) * 512 + slice * 64 + 8 * w + 2 * t;
            result(out + offset) = o[half * 2];
            result(out + offset + 1) = o[half * 2 + 1];
        }
    }
    /** @brief Rotation of the merged output, computed before the partials exist. */
    __device__ __forceinline__ float2 outputRotation(const SparseAttentionArgs &a, int position, unsigned tile)
    {
        const int d = (tile & 1u) * 256 + threadIdx.x;
        if (d < 448) return make_float2(1.f, 0.f);
        const float angle = static_cast<float>(position) * math::ropeFrequency(a.rope, (d - 448) / 2);
        return make_float2(cosf(angle), -sinf(angle));
    }
    /** @brief mergeHalfHead() with all partials requested at once and the rotation at hand. */
    __device__ __forceinline__ void mergeHalf(const SparseAttentionArgs &a, int chunks, unsigned tile, float2 rotation)
    {
        constexpr int stride = 16 * (512 + 2);
        const int h = tile / 2, si = h % 16, d = (tile & 1u) * 256 + threadIdx.x;
        const float *base = a.partial + static_cast<std::size_t>(h / 16) * kDeepSeekV4SparseAttentionChunks * stride;
        float top[4], weight[4], part[4];
#pragma unroll
        for (int c = 0; c < kDeepSeekV4SparseAttentionChunks; ++c)
        {
            const float *p = base + (c < chunks ? c : 0) * stride;
            top[c] = __uint_as_float(issueWord(p + si));
            weight[c] = __uint_as_float(issueWord(p + 16 + si));
            part[c] = __uint_as_float(issueWord(p + 32 + si * 512 + d));
        }
        float m = -FLT_MAX;
#pragma unroll
        for (int c = 0; c < kDeepSeekV4SparseAttentionChunks; ++c)
            if (c < chunks) m = fmaxf(m, top[c]);
        float denom = 0.f, value = 0.f;
#pragma unroll
        for (int c = 0; c < kDeepSeekV4SparseAttentionChunks; ++c)
            if (c < chunks)
            {
                const float e = expf(top[c] - m);
                denom += weight[c] * e;
                value += part[c] * e;
            }
        value /= denom;
        if (d >= 448)
        {
            const float mate = __shfl_xor_sync(0xffffffffu, value, 1);
            const float x0 = (d & 1) ? mate : value, x1 = (d & 1) ? value : mate;
            // Which product is fused decides the last bit. These are the choices of the shared program, whose compiler sees the sign of the sine.
            const float y0 = fmaf(x0, rotation.x, -(x1 * rotation.y)), y1 = fmaf(x1, rotation.x, x0 * rotation.y);
            value = (d & 1) ? y1 : y0;
        }
        a.output[static_cast<std::size_t>(h) * 512 + d] = value;
    }

    // ---------------------------------------------------------------------------------------------- work beside the critical path
    constexpr unsigned kNobody = ~0u;
    /** Single jobs of the first output blocks. The last output block publishes the late results. */
    struct Beside
    {
        static constexpr unsigned State = 0, IndexState = 1, RawRing = 2, Selection = 3, FirstFold = 4, Jobs = FirstFold + 128;
        static_assert(Jobs < kOutputBlocks);
    };
    /** @brief Results that only later kernels read. One block does this, and nobody waits for it. */
    __device__ __forceinline__ void publishLate(const DecodeIngressArgs &args, Bank &memory, unsigned tag, unsigned holders, std::uint8_t *storage)
    {
        const flow::Phase phase{memory.signals, tag};
        residual::finish(args.read, memory.residual, tag, args.mix.projections[0].output, *reinterpret_cast<float (*)[8][256]>(storage));
        // Every partial sum has arrived, so every worker has received its columns.
        if (args.priorFFN.write.output && args.priorFFN.sum.endpoints)
            ::llaminar2::cuda::inline_rank_sum::retire(args.priorFFN.sum, args.priorFFN.write.hidden);
        __syncthreads();
        phase.await(Hidden, residual::kWorkers); // Its readers normalize the hidden row and query A themselves; the declared outputs follow here.
        residual::publishHidden(args.read, memory.residual, reinterpret_cast<IngressScratch *>(storage)->head.sum);
        phase.await(QueryB, holders);
        cuda_detail::executeHeadNormRopeTile(args.queryBottleneck, 0, reinterpret_cast<IngressScratch *>(storage)->head);
    }
    // Layers with one entry per 128 positions. Every step stores its row in the carry, and the last step of an interval folds all 128 rows into an entry.
    constexpr unsigned kFoldChannels = decode_flow::PreAttentionBank::kFoldChannels;
    __device__ __forceinline__ auto intervalPool(const IngressCompactStateBinding &state) { return fixedState<128, int(kFoldChannels), CompressedStream::Attention, IndexerStorage::MXFP4>(state).pool; }
    /** @brief One share of the fold. */
    __device__ __forceinline__ void foldShare(const IngressCompactStateBinding &state, unsigned position, unsigned share, unsigned shares, float (&scratch)[hca_seam::kTileWords],
                                              float (&folded)[kFoldChannels])
    {
#pragma unroll 1
        for (unsigned tile = share; tile < kFoldChannels / hca_seam::kTileChannels; tile += shares)
            hca_seam::foldTile(intervalPool(state), int(position), tile, scratch, folded);
    }
    /** @brief Normalize and pack the entry of a completed interval. */
    __device__ __forceinline__ void finishInterval(const IngressCompactStateBinding &state, unsigned position, const float (&folded)[kFoldChannels],
                                                   cuda_detail::CompressorIntervalScratch &bank)
    {
        static_assert(kFoldChannels == 2u * decode_flow::kThreads);
        const unsigned t = threadIdx.x;
        const float low = folded[t], high = folded[t + 256u];
        bank.vec[t] = low;
        bank.vec[t + 256u] = high;
        cuda_detail::finishCompletedCompressorInterval(intervalPool(state), int(position / 128u), fmaf(high, high, low * low), bank);
        __syncthreads();
    }

    // ---------------------------------------------------------------------------------------------- the kernel
    /** @tparam Selected Whether the layer reads a shortlist of its compressed pool. */
    template <bool Selected>
    __device__ __forceinline__ void execute(const DecodeIngressArgs &args, const ResidentSparseDecode &sparseArgs, const DecodeOutputArgs &after,
                                            const Weights &exact, Bank &memory, std::uint8_t *storage)
    {
        const auto &a = sparseArgs.attention;
        auto &scratch = *reinterpret_cast<IngressScratch *>(storage);
        auto &teams = *reinterpret_cast<held::TeamScratch *>(storage);
        auto &queries = *reinterpret_cast<QueryBank *>(storage);
        static_assert(sizeof(teams) <= decode_flow::kSharedBytes && sizeof(queries) <= decode_flow::kSharedBytes &&
                      sizeof(residual::Scratch) <= decode_flow::kSharedBytes && sizeof(ScoreBank) <= decode_flow::kSharedBytes &&
                      sizeof(held::OutputHold) <= decode_flow::kSharedBytes && sizeof(shortlist::LeaderBank) <= decode_flow::kSharedBytes &&
                      sizeof(ValueBank) <= decode_flow::kSharedBytes && sizeof(cuda_detail::IndexerShortlistScratch) <= decode_flow::kSharedBytes);
        const unsigned tag = flow::launchTag(memory.signals);
        const flow::Phase phase{memory.signals, tag};
        const unsigned G = gridDim.x;
        unsigned b = decode_flow::logicalBlock(blockIdx.x, G);
        // Constants of this program, so that most of its schedule is known to the compiler.
        constexpr unsigned indexHeads = Selected ? 64u : 0u, queryRank = 1024u;
        const unsigned queryHeads = unsigned(a.heads);
        const auto schedule = [](unsigned grid) { return Schedule::of(grid, indexHeads, queryRank); };
        Schedule roles = schedule(G);
        if (args.normalized.projections[0].columns != int(queryRank) || (Selected && args.indexFinish.heads != int(indexHeads)) || !roles.admits(queryHeads) || after.a.groups != int(Schedule::kGroups) || after.columns != 4096 ||
            !held::carriesOutput(kOutputBlocks, after.a.groups)) cuda_detail::invalidDeviceState();
        const auto &state = args.compressedAttention;
        const auto &indexer = sparseArgs.shortlist.indexer;
        const auto positionNow = [&] { return unsigned(*args.queryFinish.positions); };
        // A compressed entry appears at every fourth (or 128th) position only. The other steps just save their state for later.
        const auto completes = [&](unsigned position) { return (Selected || state.pool.pool) && (position + 1u) % (Selected ? 4u : 128u) == 0u; };

        // Keys that compete for the shortlist, and the blocks that score them.
        const auto visibleKeys = [&](unsigned position) {
            return position >= sparseArgs.shortlist.firstCompetitivePosition ? min((position + 1u) / 4u, static_cast<unsigned>(indexer.poolRows)) : 0u;
        };
        const auto busyScorers = [&](unsigned visible) { return min(roles.early - 1u, (visible + kKeysPerTask - 1u) / kKeysPerTask); };

        unsigned position = 0u; // Early blocks load it at once and need it again and again.
        // The launch fetches the first 64 KB of a kernel. Behind that every first jump waits for memory, up to a microsecond while the weights stream.
        // The compiler turns comparisons round as it likes, but not a flag that it cannot see through: its branch is laid out in front of the other.
        // With a shortlist the critical sections do not fit anyway, and the flag would cost registers.
        const auto inFront = [](bool critical) { return Selected ? critical : flow::again(unsigned(critical)) != 0u; };
        // For if/else the assembler lays out the else branch first, and sections in a row stay in their order. So what the grid waits for comes first,
        // and the output blocks, which are idle until the heads are merged, do the rest behind it.
        // Number of a block among those that hold query columns.
        const auto holderOf = [&](unsigned b) {
            if (b >= roles.early + roles.row) return b + 1u < G ? b - roles.early - roles.row : kNobody;
            return Selected || b >= roles.early || b == 1u ? kNobody : roles.holder(b);
        };
        if (b >= roles.early && b < roles.early + roles.row)
        {
            // ---- row stream
            const RowMatrices<Selected> matrices{args, exact};
            held::planTeams(matrices, teams, b - roles.early, roles.row);
            held::preloadTeams(matrices, teams);
            const held::HeldGain gain(args.read.gain, teams);
            phase.await(Hidden, residual::kWorkers);
            float2 x[16];
            held::readTeamInput(memory.residual.collapsed, x);
            gain.apply(x, residual::inverseRMS(args.read, x, teams.parts[0], teams.inverse), teams);
            static_assert(IndexState == QueryA + 1 && RawState == QueryA + 2 && States == QueryA + 3);
            held::projectTeams<4>(matrices, [&](unsigned entry, float sum) { matrices(entry & 15u).output[entry >> 16] = sum; }, x, teams,
                                  [&](unsigned group) { phase.arrive(QueryA + group); });
        }
        else if (b < roles.early)
        {
            // ---- early blocks
            position = positionNow();
            if (b < residual::kWorkers)
            {
                auto &bank = *reinterpret_cast<residual::Scratch *>(storage);
                const auto *weights = static_cast<const float *>(args.mix.projections[0].floatingWeights);
                if (args.priorFFN.write.output) residual::update(args.priorFFN.write, weights, b, bank, residual::arrivingFFN(args.priorFFN));
                else residual::loadStreams(args.read.trunk, weights, b, bank);
                residual::mix(memory.residual, tag, b, bank);
                residual::collapse(args.read, memory.residual, tag, b, bank);
                phase.arrive(Hidden);
            }
            // One early block holds no query columns and finishes the raw row. With a shortlist this is its leader, which has nothing to do before
            // the scores exist: every other block owns an index head that all scorers wait for.
            if (b == (Selected ? 0u : 1u))
            {
                const HeadConstants constants = headConstants(args.rawFinish);
                phase.await(RawState, roles.row);
                finishHead(fixedHead<512, true, ActivationQuant::FP8NopeBF16Rope>(args.rawFinish), 0u, constants, scratch.head);
                phase.arrive(RawReady);
            }
            if constexpr (Selected)
            {
                const unsigned visible = visibleKeys(position), scorers = roles.early - 1u, keys = kKeysPerTask;
                if (b)
                {
                    const unsigned own = (b - 1u) * keys; // first key of this scorer's first task
                    // Only the last key can be new in this step. Its scorer loads after the commit, all others while they wait for the query.
                    const bool fresh = completes(position) && visible && visible - 1u >= own && (visible - 1u - own) % (scorers * keys) < keys;
                    auto &bank = *reinterpret_cast<ScoreBank *>(storage);
                    if (own < visible && !fresh) stageScoreKeys(indexer, visible, own, bank);
                    const IndexRotation rotation(args.indexFinish);
                    phase.await(IndexState, roles.row); // The scores need the head weights. They are ready before the query, so this wait costs nothing.
                    phase.await(IndexQuery, roles.holders());
                    if (threadIdx.x < 32u) finishIndexHead(args.indexFinish, b - 1u, rotation, a.partial, visible != 0u);
                    if (visible) phase.arrive(IndexHeads);
                    if (own < visible)
                    {
                        if (fresh)
                        {
                            phase.await(IndexCommit, 1u);
                            stageScoreKeys(indexer, visible, flow::again(own), bank);
                        }
                        phase.await(IndexHeads, indexHeads);
#pragma unroll 1
                        for (unsigned first = own; first < visible; first += scorers * keys)
                        {
                            if (first != own) stageScoreKeys(indexer, visible, first, bank);
                            scoreWide(indexer, a.partial, visible, first, bank);
                        }
                        phase.arrive(Scores);
                    }
                }
                else if (visible > unsigned(indexer.topK) && visible <= shortlist::kMaxKeys)
                {
                    // ---- shortlist. Readers wait for this arrival with one thread per block. Then all their threads poll the identifiers themselves.
                    auto &bank = *reinterpret_cast<shortlist::LeaderBank *>(storage);
                    shortlist::prepare(bank);
                    phase.await(Scores, busyScorers(visible));
                    shortlist::choose(visible, unsigned(indexer.topK), tag, indexer.scores, indexer.selected, memory.shortlist, bank,
                                      [](float v) { return cuda_detail::orderedKey(v); }, [&] { phase.arrive(Picking); });
                }
            }
        }
        if (const unsigned holder = holderOf(b); holder != kNobody)
        {
            // ---- query stream
            planQuery(args, roles, holder, queries);
            holdQuery(args, exact, queries);
            phase.await(QueryA, roles.row);
            normalizeBottleneck(args.queryBottleneck, queries);
            projectQuery(args, exact, queries, [&] { phase.arrive(IndexQuery); });
            phase.arrive(QueryB);
            // Block and schedule numbers, computed again. Kept, they would occupy registers while the projection needs every one of them.
            b = decode_flow::logicalBlock(flow::again(blockIdx.x), flow::again(gridDim.x));
            roles = schedule(flow::again(gridDim.x));
            if (const unsigned first = b - roles.early - roles.row; first < queryHeads) // The first query blocks also finish one head each.
            {
                const HeadConstants constants = headConstants(args.queryFinish);
                phase.await(QueryB, roles.holders());
#pragma unroll 1
                for (unsigned task = first; task < queryHeads; task += roles.query)
                {
                    finishHead(fixedHead<512, true, ActivationQuant::None>(args.queryFinish), task, constants, scratch.head);
                    splitQueryHead(a, task, scratch.head);
                    __syncthreads();
                }
                phase.arrive(Heads);
            }
        }
        const sparse::QKWave wave{a.output, after.a.output, queryHeads};
        const unsigned heads = min(roles.query, queryHeads), halves = 2u * queryHeads;
        // Work of single output blocks beside the critical path.
        const auto doBeside = [&](unsigned job) {
            __syncthreads();
            position = positionNow();
            if (b == G - 1u) publishLate(args, memory, tag, roles.holders(), storage);
            else if (job >= Beside::FirstFold)
            {
                if (!Selected && completes(position))
                {
                    phase.await(States, roles.row);
                    foldShare(state, position, job - Beside::FirstFold, Beside::Jobs - Beside::FirstFold, scratch.seamTile, memory.folded);
                    phase.arrive(Fold);
                }
            }
            else if (job == Beside::RawRing)
            {
                // The attention of this step reads the new raw row from the projection, never from the slot that is replaced here.
                phase.await(RawReady, 1u);
                cuda_detail::packRawRingRow(after.raw, 0, cuda_detail::contiguousStart(after.raw.positions, 0), reinterpret_cast<PreSumOutputScratch *>(storage)->raw);
            }
            else if (job == Beside::State)
            {
                if (Selected || state.pool.pool)
                {
                    const bool complete = completes(position);
                    phase.await(States, roles.row);
                    if constexpr (Selected) commitRow<4, 512, CompressedStream::Attention, IndexerStorage::MXFP4>(state, int(position), scratch.compressor);
                    else
                    {
                        if (position / 128u >= unsigned(state.pool.geometry.poolRows)) cuda_detail::invalidDeviceState();
                        if (complete)
                        {
                            phase.await(Fold, Beside::Jobs - Beside::FirstFold); // It has read the whole carry.
                            finishInterval(state, position, memory.folded, scratch.compressor);
                        }
                        cuda_detail::writeCompressorCurrentCarry(intervalPool(state), state.stateKV, state.stateScore, int(position));
                    }
                    if (complete) phase.arrive(EntryReady); // Only then does this step read what was written here.
                }
            }
            else if constexpr (Selected)
            {
                if (job == Beside::IndexState)
                {
                    phase.await(IndexState, roles.row);
                    commitRow<4, 128, CompressedStream::Indexer, IndexerStorage::HopperE4M3>(args.compressedIndexer, int(position), scratch.compressor);
                    phase.arrive(IndexCommit);
                }
                else if (const unsigned visible = visibleKeys(position); visible <= unsigned(indexer.topK) || visible > shortlist::kMaxKeys)
                {
                    // Rows that the shortlist holds completely and very long rows use the general selection.
                    if (visible) phase.await(Scores, busyScorers(visible));
                    cuda_detail::publishIndexerShortlistRow<IndexerTopKArgs, false, true>(indexer, 0, 0,
                        static_cast<int>(min((position + 1u) / 4u, static_cast<unsigned>(indexer.poolRows))), true,
                        *reinterpret_cast<cuda_detail::IndexerShortlistScratch *>(storage));
                    phase.arrive(Picking);
#pragma unroll 1
                    for (unsigned k = threadIdx.x; k < unsigned(indexer.topK); k += 256u) flow::sendWord(memory.shortlist + k, tag, unsigned(indexer.selected[k]));
                }
            }
            __syncthreads();
        };
        // ---- low-rank output projection
        const auto projectLowRank = [&] {
            const auto share = held::outputShare(after.a, exact.outputA, b - roles.attention);
            auto &hold = *reinterpret_cast<held::OutputHold *>(storage);
            held::preloadOutput(share, hold);
            phase.await(Merged, halves);
            held::projectOutput(share, hold);
        };
        if (inFront(b < roles.attention))
        {
            const unsigned keyBlocks = roles.keyBlocks();
            const AttentionPlan plan(a, int(!Selected && b < roles.early ? position : positionNow()), sparseArgs.groups); // With a shortlist there is time to load it again.
            if ((Selected && (plan.position >= sparseArgs.admittedContext || plan.waves() != 1)) || plan.strip.pv > kValueBlocks) cuda_detail::invalidDeviceState();
            const auto waves = [&] { return Selected ? 1 : plan.waves(); };
            // Almost every row was written by an earlier step. Three kinds are new: the raw row of this position, the shortlist, and now and then a
            // compressed entry, which is the last one of its pool. Who holds none of them can load while they are still being made.
            const auto awaitRows = [&](int first, int count) {
                const int last = first + count - 1, raw = plan.strip.raw;
                if (first < raw && last >= raw - 1) phase.await(RawReady, 1u);
                if (Selected && last >= raw) phase.await(Picking, 1u);
                if (completes(unsigned(plan.position)) && (Selected ? last >= raw : last >= plan.strip.live - 1)) phase.await(EntryReady, 1u);
            };
            if (b < keyBlocks)
            {
                // ---- key blocks, then the merge
                auto &bank = *reinterpret_cast<cuda_detail::SparsePartitionScratch *>(storage);
                bool ready = false;
                // Full tiles of raw keys need no shortlist. The last key blocks, which have no selected tile, finish them while it is being made.
                const unsigned rawJobs = Selected ? min(unsigned(plan.strip.raw / 16 * plan.strip.groups), kRawBlocks) : 0u;
                bool raw = b >= keyBlocks - kRawBlocks && b - (keyBlocks - kRawBlocks) < rawJobs;
#pragma unroll 1
                for (int w = 0; w < waves(); ++w)
                {
                    const int base = 10 * w;
                    const unsigned tasks = plan.tasks(base);
#pragma unroll 1
                    for (unsigned job = raw ? b - (keyBlocks - kRawBlocks) : rawJobs + b; job < tasks;)
                    {
                        const unsigned task = plan.task(job, base);
                        const int tile = task / plan.strip.groups;
                        int *const slots = reinterpret_cast<int *>(storage + decode_flow::kSharedBytes) - 16;
                        static_assert(sizeof(bank) + 64 <= decode_flow::kSharedBytes);
                        // A tile with selected rows waits for the shortlist. The leader has no time left to rehearse.
#pragma unroll 1
                        for (unsigned take = Selected && b && !ready && tile * 16 + 15 >= plan.strip.raw ? 0u : 1u; take < 2u; ++take)
                        {
                            const bool live = flow::again(take) != 0u;
                            if (live) awaitRows(tile * 16, 16);
                            fetchSlots<Selected>(a, plan.strip, plan.position, tile * 16, 16, memory.shortlist, tag, slots, live);
                            stageKeyRows(a, slots[flow::again(threadIdx.x) & 15u], bank.keys[threadIdx.x >> 5]);
                            __syncthreads();
                            if (live && !ready)
                            {
                                phase.await(Heads, heads);
                                ready = true;
                            }
                            multiplyKeys(a, plan.strip, task, bank, wave, job, Results{memory.discarded, live});
                            if (live) phase.arrive(Logits);
                            else __syncthreads();
                        }
                        job = raw ? rawJobs + b : job + keyBlocks;
                        raw = false;
                    }
                    // The next wave overwrites the scores of this one.
                    if (w + 1 < waves()) phase.await(Values, unsigned(w + 1) * kValueBlocks);
                }
                if (b < halves)
                {
                    const float2 rotation = outputRotation(a, plan.position, b); // The values are still being computed. Earlier, it would occupy registers of the key products.
                    phase.await(Values, unsigned(waves()) * kValueBlocks);
                    mergeHalf(a, plan.chunks, b, rotation);
                    phase.arrive(Merged);
                }
            }
            else
            {
                // ---- value blocks
                auto &bank = *reinterpret_cast<ValueBank *>(storage);
                const unsigned task = b - keyBlocks;
                float m = 0.f, l = 0.f, o[4] = {};
                unsigned expected = 0;
                bool rehearsal = Selected && flow::again(1u) != 0u; // The whole program, before the shortlist exists.
#pragma unroll 1
                for (int w = 0; w < waves();)
                {
                    if (!w && !rehearsal) awaitRows(0, plan.strip.live); // Every value block reads one slice of all rows of its partition.
                    if (task < plan.strip.pv) stageValues<Selected>(a, plan, task, 10 * w, memory.shortlist, tag, bank, !rehearsal);
                    if (!rehearsal)
                    {
                        expected += plan.tasks(10 * w);
                        phase.await(Logits, expected);
                    }
                    else __syncthreads();
                    if (task < plan.strip.pv) multiplyValues(a, plan, task, 10 * w, bank, wave, m, l, o, Results{memory.discarded, !rehearsal});
                    if (rehearsal)
                    {
                        __syncthreads();
                        m = l = o[0] = o[1] = o[2] = o[3] = 0.f;
                        rehearsal = false;
                        continue;
                    }
                    phase.arrive(Values);
                    ++w;
                }
            }
        }
        else
        {
            const unsigned job = b - roles.attention;
            const bool alone = job >= Beside::Jobs && b != G - 1u; // Nothing to do beside the projection.
            if (!Selected && inFront(alone)) projectLowRank();
            else
            {
                if (!alone) doBeside(job);
                projectLowRank();
            }
        }
        // ---- output projection, on every block
        phase.arrive(LowRank);
        const OutputMatrix matrix{exact};
        held::planTeams(matrix, teams, b, G);
        held::preloadTeams(matrix, teams);
        phase.await(LowRank, G);
        float2 x[16];
        held::readTeamInput(after.a.output, x);
        held::projectTeams<1>(matrix, [&](unsigned entry, float sum) {
            const unsigned column = entry >> 16, epoch = after.openSum(column);
            after.publish(column, sum, epoch);
        }, x, teams);
        if (!b) phase.close(); // Every block has arrived at LowRank, so every block has read the launch number.
    }
}
#endif

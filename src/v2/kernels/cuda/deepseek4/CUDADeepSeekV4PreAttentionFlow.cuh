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
#include "CUDADeepSeekV4FlowPanel.cuh"
#include "CUDADeepSeekV4FlowResidual.cuh"
#include "CUDADeepSeekV4PreSumDevice.cuh"

// Contracts of a launch. The host proves them for the very arguments that it records, and one block of the grid tests them once more.
namespace llaminar2::deepseek4::cuda::pre_attention_flow
{
    /** @return Whether the operands have the shapes and edges that the program computes. */
    template <bool Selected>
    __host__ __device__ __forceinline__ bool admitsOperands(const DecodeIngressArgs &before, const ResidentSparseDecode &a, const DecodeOutputArgs &after)
    {
        const auto &read = before.read;
        const auto &sparse = a.attention;
        return !(read.hc != 4 || read.hidden != 4096 || read.head || read.mixed || !read.gain ||
            before.mix.projections[0].kind != ingress_projection::DecodeKind::F32 || before.queryFinish.heads != sparse.heads ||
            before.queryFinish.headDim != 512 || before.queryFinish.data != sparse.query || !sparse.partial || sparse.format.headDim != 512 ||
            sparse.format.ropeDim != 64 || sparse.rope.ropeDim != 64 || sparse.heads != after.a.groups * 8 ||
            a.groups != (unsigned(sparse.heads) + 15u) / 16u || sparse.window != 128 ||
            ((reinterpret_cast<std::uintptr_t>(sparse.rawRing) | reinterpret_cast<std::uintptr_t>(sparse.pool)) & 3u) ||
            (reinterpret_cast<std::uintptr_t>(after.a.output) & 7u) ||
            (Selected ? (sparse.access != CompressedAccess::Selected || sparse.ratio != 4 || sparse.topK != 512)
                      : !(sparse.access == CompressedAccess::None || (sparse.access == CompressedAccess::All && sparse.ratio == 128))));
    }
    /** @return Whether the shortlist has the shape that the program scores. */
    __host__ __device__ __forceinline__ bool admitsShortlist(const ResidentSparseDecode &a)
    {
        const auto &i = a.shortlist.indexer;
        return !(a.admittedContext <= 0 || i.heads != 64 || i.format.headDim != 128 || !i.format.fp8() || i.topK != 512 ||
                a.shortlist.work.interval != 4u);
    }
    /** @return Whether the projections have the widths of the schedule @p roles, and every job a block. */
    template <bool Selected>
    __host__ __device__ __forceinline__ bool admitsSchedule(const DecodeIngressArgs &args, const DecodeOutputArgs &after, const decode_flow::PreAttentionSchedule &roles, unsigned queryHeads)
    {
        return !(args.normalized.projections[0].columns != 1024 || args.normalized.projections[1].columns != 512 ||
            args.bottleneck.projections[0].columns != 16384 || (Selected && (args.indexFinish.heads != 64 || args.bottleneck.projections[1].columns != 8192)) ||
            !roles.admits(queryHeads) || after.a.groups != int(decode_flow::PreAttentionSchedule::kGroups) || after.columns != 4096);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900 // The attention leaves exist in this device pass only.
namespace llaminar2::deepseek4::cuda::pre_attention_flow
{
    namespace held = held_columns;
    namespace sparse = cuda_detail::pre_sum;
    enum Event : unsigned
    {
        Hidden, QueryA, RawState, IndexWeights, IndexState, States, IndexCommit, IndexQuery, IndexHeads, Scores, QueryB, Heads, Fold,
        RawReady, Picking, EntryReady, Logits, Values, Merged, LowRank, Streams, EventCount
    };
    static_assert(EventCount <= flow::Signals::kEvents);
    using Schedule = decode_flow::PreAttentionSchedule;
    using Bank = decode_flow::PreAttentionBank;
    constexpr unsigned kOutputBlocks = Schedule::kOutputBlocks, kValueBlocks = Schedule::kValueBlocks, kRawBlocks = Schedule::kRawBlocks;
    using Weights = decode_flow::PreAttentionWeights;
    using held::issueWord;

    // ---------------------------------------------------------------------------------------------- projections
    using held_panel::Panel;
    /** @brief The matrices of the compressors and of the shortlist weights exist as BF16 only. They come in the order in which somebody waits for them. */
    template <bool Selected> struct StateMatrices
    {
        const DecodeIngressArgs &args;
        __device__ __forceinline__ unsigned index(unsigned m) const { return Selected ? 0x32654u >> 4u * m & 15u : m + 2u; }
        __device__ __forceinline__ unsigned count() const { return args.normalized.count - 2u; }
        __device__ __forceinline__ unsigned columns(unsigned m) const { return unsigned(args.normalized.projections[index(m)].columns); }
        __device__ __forceinline__ unsigned group(unsigned m) const { return Selected ? (m + 1u) >> 1 : 2u; } // weights, state of the shortlist, state of the entries
        __device__ __forceinline__ held::Matrix operator()(unsigned m) const
        {
            const auto &p = args.normalized.projections[index(m)];
            return {static_cast<const std::uint8_t *>(p.floatingWeights), p.output};
        }
    };
    /**
     * @brief One panel of query A or of the raw row: sixteen columns.
     * @param received Runs behind the loads that need no input.
     * @return Factor that normalizes the hidden row.
     */
    template <class Received>
    __device__ __forceinline__ float projectHidden(const HCReadArgs &read, const residual::Packets &packets, const decode_flow::ExactMatrix &m, unsigned number, float *output,
                                                   Panel &s, const Received &received)
    {
        const unsigned t = threadIdx.x, column = 16u * number;
        held_panel::hold<2>(m.codes + std::size_t(number) * held_panel::kBytes, held_panel::kRows, s);
        const unsigned exponent = held_panel::factor<4096>(m, column);
        float gain[16], v[16];
        held_panel::loadInputs(read.gain, gain);
        received();
        const float chain = packets.square[t];
        held_panel::loadInputs(packets.collapsed, v);
        const float inverse = residual::inverseRMS(read, chain, s.sum);
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) v[i] = v[i] * inverse * gain[i];
        const float y = held_panel::project<4096>(v, exponent, held_panel::kRows, s);
        if (t < 16u) output[column + t] = y;
        return inverse;
    }
    /** @brief Query A in shared memory, normalized by every reader itself: cheaper than one more trip through a single block. */
    __device__ __forceinline__ void normalizeBottleneck(const HeadNormRopeArgs &a, Panel &s)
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
        for (unsigned k = 0; k < 4; ++k) s.row()[t + 256u * k] = x[k];
        __syncthreads();
    }
    /** @brief One panel of query B or of the index query: 64 columns of the row that normalizeBottleneck() has left. */
    __device__ __forceinline__ void projectQuery(const decode_flow::ExactMatrix &m, unsigned number, unsigned exponent, float *output, Panel &s)
    {
        const unsigned t = threadIdx.x;
        float v[16];
#pragma unroll
        for (unsigned i = 0; i < 16; ++i) v[i] = s.row()[(16u * t + i) & 1023u];
        const float y = held_panel::project<1024>(v, exponent, held_panel::kRows, s);
        if (t < 64u) output[64u * number + t] = y;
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
     * @brief Fold the eight history rows of the ratio-4 interval that ends at @p position into @p vec. All of them are requested together.
     * @param read Loads (position, channel, score, value) with the bias of the position in the score. Entries 0..3 belong to the previous interval.
     * @return Share of this thread in the sum of squares.
     */
    template <class Read>
    __device__ __forceinline__ float foldHistory(int position, int d, const Read &read, float *vec)
    {
        const int t = threadIdx.x;
        float sq = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half)
        {
            const int c = t + 256 * half;
            if (c >= d) continue;
            float score[8], kv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) read(position - 7 + e, e < 4 ? c : d + c, score[e], kv[e]);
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
            vec[c] = value;
            sq = fmaf(value, value, sq);
        }
        return sq;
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
        const int d = g.headDim, width = g.projectionWidth(), block = position / 4;
        if (position < 0 || block >= g.poolRows) cuda_detail::invalidDeviceState();
        if (position % 4 == 3)
        {
            const float sq = foldHistory(position, d, [&](int p, int channel, float &score, float &kv) {
                const std::size_t at = std::size_t(p < 0 ? 0 : p % 8) * width + channel;
                score = p == position ? a.score[channel] : a.stateScore[at];
                kv = p == position ? a.kv[channel] : a.stateKV[at];
                if (p == position) score = score + a.ape[std::size_t(position % 4) * width + channel];
            }, bank.vec);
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
    template <class Key> __device__ __forceinline__ void stageScoreKeys(const Key &key, unsigned first, ScoreBank &s);
    /** @brief Load the 160 keys of one task with their scales. They exist before this launch does. */
    __device__ __forceinline__ void stageScoreKeys(const IndexerTopKArgs &i, unsigned visible, unsigned first, ScoreBank &s)
    {
        stageScoreKeys([&](unsigned k) { return indexKeyRow(i, visible, k); }, first, s);
    }
    /** @param key Address of a key; for one that is not visible, that of any readable key. */
    template <class Key> __device__ __forceinline__ void stageScoreKeys(const Key &key, unsigned first, ScoreBank &s)
    {
        const unsigned tid = flow::again(threadIdx.x); // Every call computes its addresses itself; kept from an earlier one, they would occupy registers.
        unsigned word[20];
#pragma unroll
        for (unsigned k = 0; k < 20; ++k) word[k] = issueWord(key(first + ((tid + 256u * k) >> 5)) + (tid & 31u) * 4u);
        const unsigned scale = issueWord(key(first + (tid < 160u ? tid : 0u)) + 128);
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
            : position(at), chunks(count(a, at)), strip(a, at, chunks, int(groups)) {}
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
     * @param whole False for a rehearsal of the softmax alone, on whatever the bank holds. It leaves the staged keys and all results as they are.
     */
    __device__ __forceinline__ void multiplyValues(const SparseAttentionArgs &a, const AttentionPlan &p, unsigned task, int base, ValueBank &s,
                                                   const sparse::QKWave &wave, float &m, float &l, float (&o)[4], const Results &result, bool whole = true)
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
        if (whole)
        {
            // 256-thread warp-parallel softmax (16 heads x 16 keys): 16x parallel expf, 8x parallel splitBF16,
            // zero s.logits/s.top/s.sum/s.carry SMEM round-trips, 1 barrier total (vs 4), exact 0-ULP tree order!
            const auto fetchLogit = [&](int kIdx) __attribute__((always_inline)) -> float {
                const unsigned tile = unsigned(chunk * width + kIdx);
                const float *const bank = tile < 32u ? wave.attention : wave.lowRank;
                const float raw = __uint_as_float(issueWord(bank + (((tile & 31u) * wave.heads + (liveHead ? unsigned(group) : 0u) * 16u) * 16u + threadIdx.x)));
                return liveHead ? raw : 0.f;
            };
            float curLogit = count > 0 ? fetchLogit(0) : 0.f;
#pragma unroll 1
            for (int k = 0; k < count; ++k)
            {
                const float nextLogit = (k + 1 < count) ? fetchLogit(k + 1) : 0.f;
                const int alive = p.strip.live - (first + k) * 16;
                float top = (j < alive) ? curLogit : -FLT_MAX;
#pragma unroll
                for (int stride = 8; stride; stride >>= 1)
                    top = fmaxf(top, __shfl_down_sync(0xffffffffu, top, stride, 16));
                top = __shfl_sync(0xffffffffu, top, 0, 16);
                const float now = fmaxf(m, top);
                const float eVal = (j < alive) ? expf(curLogit - now) : 0.f;
                const float eNext = __shfl_down_sync(0xffffffffu, eVal, 1, 16);
                if (!(j & 1))
                {
                    const int target = (i & 7) * 4 + (j & 7) / 2, reg = (i >> 3) + 2 * (j >> 3);
                    unsigned parts[3];
                    cuda_detail::splitBF16(eVal, eNext, parts);
#pragma unroll
                    for (int z = 0; z < 3; ++z) s.pairs[k][z][target][reg] = parts[z];
                }
                float eSum = eVal;
#pragma unroll
                for (int stride = 8; stride; stride >>= 1)
                    eSum += __shfl_down_sync(0xffffffffu, eSum, stride, 16);
                eSum = __shfl_sync(0xffffffffu, eSum, 0, 16);
                const float corr = expf(m - now);
                if (!j) s.corr[k][i] = corr;
                m = now;
                l = l * corr + eSum;
                curLogit = nextLogit;
            }
            __syncthreads();
        }
        else
        {
            const int tile = threadIdx.x >> 4, head = threadIdx.x & 15, alive = p.strip.live - (first + tile) * 16;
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
            return;
        }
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
    /** @brief Full-head merge (512 dims = 2 floats/thread): bit-exact to 2x mergeHalf with half the atomics/expfs/loop overhead. */
    __device__ __forceinline__ void mergeFullHead(const SparseAttentionArgs &a, int chunks, unsigned h, float2 rotation)
    {
        constexpr int stride = 16 * (512 + 2);
        const int si = int(h & 15u), d0 = threadIdx.x, d1 = 256 + threadIdx.x;
        const float *base = a.partial + static_cast<std::size_t>(h >> 4) * kDeepSeekV4SparseAttentionChunks * stride;
        float top[4], weight[4], p0[4], p1[4];
#pragma unroll
        for (int c = 0; c < kDeepSeekV4SparseAttentionChunks; ++c)
        {
            const float *p = base + (c < chunks ? c : 0) * stride;
            top[c] = __uint_as_float(issueWord(p + si));
            weight[c] = __uint_as_float(issueWord(p + 16 + si));
            p0[c] = __uint_as_float(issueWord(p + 32 + si * 512 + d0));
            p1[c] = __uint_as_float(issueWord(p + 32 + si * 512 + d1));
        }
        float m = -FLT_MAX;
#pragma unroll
        for (int c = 0; c < kDeepSeekV4SparseAttentionChunks; ++c)
            if (c < chunks) m = fmaxf(m, top[c]);
        float denom = 0.f, v0 = 0.f, v1 = 0.f;
#pragma unroll
        for (int c = 0; c < kDeepSeekV4SparseAttentionChunks; ++c)
            if (c < chunks)
            {
                const float e = expf(top[c] - m);
                denom += weight[c] * e;
                v0 += p0[c] * e;
                v1 += p1[c] * e;
            }
        v0 /= denom;
        v1 /= denom;
        if (d1 >= 448)
        {
            const float mate = __shfl_xor_sync(0xffffffffu, v1, 1);
            const float x0 = (d1 & 1) ? mate : v1, x1 = (d1 & 1) ? v1 : mate;
            const float y0 = fmaf(x0, rotation.x, -(x1 * rotation.y)), y1 = fmaf(x1, rotation.x, x0 * rotation.y);
            v1 = (d1 & 1) ? y1 : y0;
        }
        float *const out = a.output + static_cast<std::size_t>(h) * 512;
        out[d0] = v0;
        out[d1] = v1;
    }

    // ---------------------------------------------------------------------------------------------- work beside the critical path
    /** Jobs of single output blocks, see PreAttentionSchedule::firstJob(). */
    struct Beside
    {
        static constexpr unsigned State = 0, IndexState = 1, RawRing = 2, Selection = 3, Late = 4, FirstFold = 5, Jobs = Schedule::kJobs;
    };
    /** @brief Results that only later kernels read. One block does this, and nobody waits for it. */
    __device__ __forceinline__ void publishLate(const DecodeIngressArgs &args, Bank &memory, unsigned tag, std::uint8_t *storage)
    {
        const flow::Phase phase{memory.signals, tag};
        residual::finish(args.read, memory.residual, tag, args.mix.projections[0].output, *reinterpret_cast<float (*)[8][256]>(storage));
        // Every partial sum has arrived, so every worker has received its columns.
        if (args.priorFFN.write.output && args.priorFFN.sum.endpoints)
            ::llaminar2::cuda::inline_rank_sum::retire(args.priorFFN.sum, args.priorFFN.write.hidden);
        __syncthreads();
        phase.await(Hidden, residual::kWorkers); // Its readers normalize the hidden row and query A themselves; the declared outputs follow here.
        residual::publishHidden(args.read, memory.residual, reinterpret_cast<IngressScratch *>(storage)->head.sum);
        phase.awaitBoth(QueryB, Schedule::kQueryPanels, IndexQuery, args.bottleneck.count == 2u ? Schedule::kIndexPanels : 0u); // They read query A as it was.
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
        auto &panel = *reinterpret_cast<Panel *>(storage);
        static_assert(sizeof(teams) <= decode_flow::kSharedBytes && sizeof(panel) <= decode_flow::kSharedBytes &&
                      sizeof(residual::Scratch) <= decode_flow::kSharedBytes && sizeof(ScoreBank) <= decode_flow::kSharedBytes &&
                      sizeof(shortlist::LeaderBank) <= decode_flow::kSharedBytes && sizeof(ValueBank) <= decode_flow::kSharedBytes &&
                      sizeof(cuda_detail::IndexerShortlistScratch) <= decode_flow::kSharedBytes);
        const unsigned tag = flow::launchTag(memory.signals);
        const flow::Phase phase{memory.signals, tag};
        const unsigned G = gridDim.x;
        unsigned b = decode_flow::logicalBlock(blockIdx.x, G);
        // Constants of this program, so that most of its schedule is known to the compiler.
        constexpr unsigned indexHeads = Selected ? 64u : 0u;
        const unsigned queryHeads = unsigned(a.heads);
        Schedule roles = Schedule::of(G, indexHeads);
        flow::require([&] { return admitsSchedule<Selected>(args, after, roles, queryHeads); });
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
        // The holders of the query panels need their weights only after query A. They ask for them when the residual streams have arrived, so the few
        // requests that the whole chain waits for do not compete with theirs. The panels of query A and of the raw row are part of that chain.
        if (b >= roles.early + Schedule::kRowBlocks) phase.await(Streams, residual::kWorkers);
        // For if/else the assembler lays out the else branch first, and sections in a row stay in their order. So what the grid waits for comes first,
        // and the output blocks, which are idle until the heads are merged, do the rest behind it.
        if (b >= roles.early && b < roles.early + Schedule::kRowBlocks)
        {
            // ---- query A and the raw row, then the matrices without an FP8 form
            const unsigned unit = b - roles.early;
            const bool raw = unit >= Schedule::kQueryAPanels;
            const float inverse = projectHidden(args.read, memory.residual, raw ? exact.rawKV : exact.queryA, raw ? unit - Schedule::kQueryAPanels : unit,
                                                args.normalized.projections[raw ? 1 : 0].output, panel, [&] { phase.await(Hidden, residual::kWorkers); });
            phase.arrive(raw ? RawState : QueryA);
            if constexpr (!Selected)
            {
                if (b == roles.lateBlock())
                {
                    __syncthreads(); // The panel is done.
                    publishLate(args, memory, tag, storage);
                }
            }
            else
            {
                const StateMatrices<Selected> matrices{args};
                __syncthreads();
                held::planTeams(matrices, teams, unit, Schedule::kRowBlocks);
                held::preloadTeams<8>(matrices, teams); // The panel is done and nothing short runs in this block: the whole ring travels at once.
                static_assert(IndexState == IndexWeights + 1 && States == IndexWeights + 2);
                held::projectTeamsTC<3>(matrices, teams, 1u, [&](unsigned) { return memory.residual.collapsed; }, args.read.gain,
                                        [&](unsigned) { return inverse; },
                                        [&](unsigned, unsigned entry, float sum) { matrices(entry & 15u).output[entry >> 16] = sum; },
                                        [&](unsigned, unsigned group) { phase.arrive(IndexWeights + group); });
                held::awaitAllBut<0>();
            }
        }
        else if (b < roles.early)
        {
            // ---- early blocks
            position = positionNow();
            if (b < residual::kWorkers)
            {
                auto &bank = *reinterpret_cast<residual::Scratch *>(storage);
                const auto *weights = static_cast<const float *>(args.mix.projections[0].floatingWeights);
                if (args.priorFFN.write.output) residual::update(args.priorFFN.write, weights, b, bank, residual::arrivingFFN(args.priorFFN), [&] { phase.hint(Streams); });
                else residual::loadStreams(args.read.trunk, weights, b, bank, [&] { phase.hint(Streams); });
                residual::mix(memory.residual, tag, b, bank);
                residual::collapse(args.read, memory.residual, tag, b, bank);
                phase.arrive(Hidden);
            }
            // One early block holds no query columns and finishes the raw row. With a shortlist this is its leader, which has nothing to do before
            // the scores exist: every other block owns an index head that all scorers wait for.
            if (b == (Selected ? 0u : 1u))
            {
                const HeadConstants constants = headConstants(args.rawFinish);
                phase.await(RawState, Schedule::kRawPanels);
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
                    phase.awaitBoth(IndexWeights, Schedule::kRowBlocks, IndexQuery, Schedule::kIndexPanels); // The scores need the head weights, too.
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
        if (b >= roles.early + Schedule::kRowBlocks && roles.holder(b) < roles.panels())
        {
            // ---- query B, and the index query in front of it
            const unsigned holder = roles.holder(b);
#pragma unroll 1
            for (unsigned n = holder; n < roles.panels(); n += roles.query)
            {
                const bool index = Selected && n < Schedule::kIndexPanels;
                const unsigned number = Selected && !index ? n - Schedule::kIndexPanels : n;
                const auto &matrix = index ? exact.indexQuery : exact.queryB;
                const auto *codes = matrix.codes + std::size_t(number) * held_panel::kBytes;
                if (n == holder) held_panel::hold<2>(codes, held_panel::kRows, panel);
                else held_panel::hold<8>(codes, held_panel::kRows, panel);
                const unsigned exponent = held_panel::factor<1024>(matrix, 64u * number);
                if (n == holder)
                {
                    phase.await(QueryA, Schedule::kQueryAPanels);
                    normalizeBottleneck(args.queryBottleneck, panel);
                }
                projectQuery(matrix, number, exponent, args.bottleneck.projections[index ? 1 : 0].output, panel);
                phase.arrive(index ? IndexQuery : QueryB); // Joins the block. The next panel overwrites this one.
            }
            if (holder < queryHeads)
            {
                const HeadConstants constants = headConstants(args.queryFinish);
                phase.await(QueryB, Schedule::kQueryPanels);
                finishHead(fixedHead<512, true, ActivationQuant::None>(args.queryFinish), holder, constants, scratch.head);
                splitQueryHead(a, holder, scratch.head);
                phase.arrive(Heads);
            }
        }
        // The same numbers, computed again. Kept from the start, they would occupy registers in every section above.
        b = decode_flow::logicalBlock(flow::again(blockIdx.x), flow::again(gridDim.x));
        roles = Schedule::of(flow::again(gridDim.x), indexHeads);
        if constexpr (Selected) b = roles.attentionBlock(b);
        const sparse::QKWave wave{a.output, after.a.output, queryHeads};
        const unsigned halves = 2u * queryHeads;
        // Work of single output blocks beside the critical path.
        constexpr unsigned stateBlocks = Selected ? Schedule::kRowBlocks : Schedule::kStateBlocks;
        // Without a shortlist, only the last step of an interval needs its state at once. In all others the last key block stores it after the attention:
        // it merges no heads (see PreAttentionSchedule::admits()), while an output block would come late to its share of the low-rank row.
        const auto storesLater = [&](unsigned position) { return !Selected && !completes(position); };
        const auto doBeside = [&](unsigned job) {
            __syncthreads();
            position = positionNow();
            if (job == Beside::Late)
            {
                if constexpr (Selected) publishLate(args, memory, tag, storage); // Otherwise a row block has done it.
            }
            else if (job >= Beside::FirstFold)
            {
                if (!Selected && completes(position))
                {
                    phase.await(States, stateBlocks);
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
                if (Selected || (state.pool.pool && !storesLater(position)))
                {
                    const bool complete = completes(position);
                    phase.await(States, stateBlocks);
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
                    phase.await(IndexState, Schedule::kRowBlocks);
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
        // ---- state of the compressors in layers without a shortlist
        const auto projectStates = [&](unsigned unit) {
            const StateMatrices<Selected> matrices{args};
            if (!matrices.count()) return;
            __syncthreads();
            const float inverse = residual::inverseRMS(args.read, memory.residual.square[threadIdx.x], panel.sum); // The hidden row is long complete.
            held::planTeams(matrices, teams, unit, Schedule::kStateBlocks);
            held::preloadTeams<8>(matrices, teams);
            held::projectTeamsTC<3>(matrices, teams, 1u, [&](unsigned) { return memory.residual.collapsed; }, args.read.gain,
                                    [&](unsigned) { return inverse; },
                                    [&](unsigned, unsigned entry, float sum) { matrices(entry & 15u).output[entry >> 16] = sum; },
                                    [&](unsigned, unsigned group) { if (group == 2u) phase.arrive(States); });
            held::awaitAllBut<0>();
            __syncthreads();
        };
        // ---- low-rank output projection
        const auto projectLowRank = [&] {
            const unsigned t = threadIdx.x, number = b - roles.attention; // sixteen columns each
            held_panel::hold<2>(exact.outputA.codes + std::size_t(number) * held_panel::kBytes, held_panel::kRows, panel);
            const unsigned exponent = held_panel::factor<4096>(exact.outputA, 16u * number);
            phase.await(Merged, halves);
            const float *const input = after.a.input + (number >> 6) * 4096u; // the eight heads of this group
            float v[16];
            held_panel::loadInputs(input, v);
            const float y = held_panel::project<4096>(v, exponent, held_panel::kRows, panel);
            if (t < 16u) after.a.output[16u * number + t] = y;
        };
        if (inFront(b < roles.attention))
        {
            const unsigned keyBlocks = roles.keyBlocks();
            const AttentionPlan plan(a, int(positionNow()), sparseArgs.groups); // Loaded again: kept from the start, it would occupy a register in every section above.
            __builtin_assume(plan.strip.per > 0); // There is at least the row of this step.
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
                bool raw = false;
                if constexpr (Selected) raw = b >= keyBlocks - kRawBlocks && b - (keyBlocks - kRawBlocks) < rawJobs;
                // The leader of the shortlist is the last key block that is free for a tile with selected rows. It takes the last place, which stays
                // empty unless every other key block has such a tile.
                const unsigned place = Selected ? (b ? b - 1u : keyBlocks - 1u) : b;
#pragma unroll 1
                for (int w = 0; w < waves(); ++w)
                {
                    const int base = 10 * w;
                    const unsigned tasks = plan.tasks(base);
#pragma unroll 1
                    for (unsigned job = raw ? b - (keyBlocks - kRawBlocks) : rawJobs + place; job < tasks;)
                    {
                        const unsigned task = plan.task(job, base);
                        const int tile = task / plan.strip.groups;
                        int *const slots = reinterpret_cast<int *>(storage + decode_flow::kSharedBytes) - 16;
                        static_assert(sizeof(bank) + 64 <= decode_flow::kSharedBytes);
                        // A tile with selected rows waits for the shortlist. The leader has no time left to rehearse.
                        // Without a shortlist the rows are there long before the heads: load them once, then rehearse only the product.
#pragma unroll 1
                        for (unsigned take = (Selected ? b && !ready && tile * 16 + 15 >= plan.strip.raw : !ready) ? 0u : 1u; take < 2u; ++take)
                        {
                            const bool live = flow::again(take) != 0u;
                            if (Selected || !live || ready)
                            {
                                if (!Selected || live) awaitRows(tile * 16, 16);
                                fetchSlots<Selected>(a, plan.strip, plan.position, tile * 16, 16, memory.shortlist, tag, slots, !Selected || live);
                                stageKeyRows(a, slots[flow::again(threadIdx.x) & 15u], bank.keys[threadIdx.x >> 5]);
                                __syncthreads();
                            }
                            if (live && !ready)
                            {
                                phase.await(Heads, queryHeads);
                                ready = true;
                            }
                            multiplyKeys(a, plan.strip, task, bank, wave, job, Results{memory.discarded, live});
                            if (live) phase.arrive(Logits);
                            else __syncthreads();
                        }
                        job = raw ? rawJobs + place : job + keyBlocks;
                        raw = false;
                    }
                    // The next wave overwrites the scores of this one.
                    if (w + 1 < waves()) phase.await(Values, unsigned(w + 1) * kValueBlocks);
                }
                if (b < halves)
                {
                    const float2 rotation = outputRotation(a, plan.position, b); // The values are still being computed. Earlier, it would occupy registers of the key products.
                    phase.await(Values, unsigned(waves()) * kValueBlocks);
                    mergeHalf(a, AttentionPlan::count(a, int(flow::again(unsigned(plan.position)))), b, rotation); // Not kept during the key products.
                    phase.arrive(Merged);
                }
                else if (!Selected && b + 1u == keyBlocks && state.pool.pool)
                {
                    const unsigned at = positionNow();
                    if (storesLater(at))
                    {
                        phase.await(States, stateBlocks);
                        cuda_detail::writeCompressorCurrentCarry(intervalPool(state), state.stateKV, state.stateScore, int(at));
                    }
                }
            }
            else
            {
                // ---- value blocks
                auto &bank = *reinterpret_cast<ValueBank *>(storage);
                const unsigned task = b - keyBlocks;
                float m = 0.f, l = 0.f, o[4] = {};
                unsigned expected = 0;
                // The first pass runs early and its results go nowhere: afterwards the code is in the caches. With a shortlist it is the whole program
                // on old rows. Without one the rows of this step are loaded once, and only the softmax runs twice: its cold code
                // took longer than its arithmetic, and rehearsing the products as well would end long after the scores have arrived.
                bool rehearsal = flow::again(1u) != 0u;
#pragma unroll 1
                for (int w = 0; w < waves();)
                {
                    if (Selected || rehearsal || w)
                    {
                        if (!w && !(Selected && rehearsal)) awaitRows(0, plan.strip.live); // Every value block reads one slice of all rows of its partition.
                        if (task < plan.strip.pv) stageValues<Selected>(a, plan, task, 10 * w, memory.shortlist, tag, bank, !(Selected && rehearsal));
                    }
                    if (!rehearsal)
                    {
                        expected += plan.tasks(10 * w);
                        phase.await(Logits, expected);
                    }
                    else __syncthreads();
                    if (task < plan.strip.pv) multiplyValues(a, plan, task, 10 * w, bank, wave, m, l, o, Results{memory.discarded, !rehearsal}, Selected || !rehearsal);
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
            const unsigned job = b - roles.firstJob(); // huge for output blocks in front of the first one
            if (!Selected && inFront(job >= Beside::Jobs))
            {
                if constexpr (!Selected) projectStates(job - Beside::Jobs);
                projectLowRank();
            }
            else
            {
                if (job < Beside::Jobs) doBeside(job);
                projectLowRank();
            }
        }
        // ---- output projection
        phase.arrive(LowRank);
        if (const auto own = roles.outputColumns(b); own.count)
        {
            const unsigned t = threadIdx.x, rows = 4u * own.count, column = own.first + min(t, own.count - 1u);
            const auto *const codes = exact.outputB.codes + std::size_t(own.first) * 4096u;
            if (b < roles.attention) held_panel::hold<4>(codes, rows, panel); // The others still need the memory for the merged heads.
            else held_panel::hold<8>(codes, rows, panel);
            const unsigned exponent = held_panel::factor<4096>(exact.outputB, own.first);
            phase.await(LowRank, G);
            float v[16];
            held_panel::loadInputs(after.a.output, v);
            const unsigned epoch = after.openSum(column); // In the same trip. The block that retires the previous sum has arrived, too.
            const float y = held_panel::project<4096>(v, exponent, rows, panel);
            if (t < own.count) after.publish(column, y, epoch);
        }
        else if (!b) phase.await(LowRank, G);
        if (!b) phase.close(); // Every block has arrived at LowRank, so every block has read the launch number.
    }
}
#endif

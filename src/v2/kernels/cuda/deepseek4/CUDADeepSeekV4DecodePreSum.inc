/** @file CUDADeepSeekV4DecodePreSum.inc
 * @brief Fixed TP pre-sum body, including the previous mapped return collective when declared.
 * Included after the primitive, output, ingress and sparse operand definitions.
 */
#include "CUDADeepSeekV4PreSumDevice.cuh"

namespace llaminar2::deepseek4::cuda
{
    static_assert(sizeof(IngressScratch) <= sizeof(cuda_detail::SparsePartitionScratch));
    static_assert(sizeof(PreSumOutputScratch) <= sizeof(cuda_detail::SparsePartitionScratch));
    static_assert(alignof(IngressScratch) <= 16 && alignof(PreSumOutputScratch) <= 16);
    static_assert(sizeof(DecodeIngressArgs) + sizeof(ResidentSparseDecode) + sizeof(DecodeOutputArgs) + 16 < 32764);
    /** @brief The physical key format fixes the score arithmetic at cold binding.
 * The integer path consumes the original post-Hadamard FP4 queries, never
 * re-encodes them as E4M3, and keeps the original per-block accumulation.
 */
    enum class PreSumKeys
    {
        None,
        E4M3,
        MXFP4
    };
    // Admission uses this loaded entry, not component occupancy.
    // Keep numerical partitions but release QK scratch in waves of ten tiles.
    template <PreSumKeys Keys>
    __device__ __forceinline__ void executePreSum(const DecodeIngressArgs &before, const ResidentSparseDecode &a,
                                                  const DecodeOutputArgs &after, unsigned resident,
                                                  std::uint8_t *storage)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        constexpr bool Selected = Keys != PreSumKeys::None;
        {
            const auto &args = before;
            {
                auto &scratch = *reinterpret_cast<IngressScratch *>(storage);
                const auto grid = cooperative_groups::this_grid();
                if (args.read.hc != 4 || args.read.hidden != 4096 || args.read.head || args.read.mixed ||
                    !args.read.gain)
                    cuda_detail::invalidDeviceState();
                const auto &mix = args.mix.projections[0];
                if (mix.kind != ingress_projection::DecodeKind::F32) cuda_detail::invalidDeviceState();
                // Rotate the 24 mixers past the 16 trunk publishers. Prologue weights
                // are immutable; no read of trunk or recycled HC banks before the join.
                static_assert(cuda_detail::kThreads == 256);
                const unsigned rotate = args.priorFFN.write.output ? min(16u, gridDim.x) : 0u;
                const unsigned first = (blockIdx.x + gridDim.x - rotate) % gridDim.x;
                const auto *weights = static_cast<const float *>(mix.floatingWeights);
                float lead[16];
                if (first < 24u)
                {
#pragma unroll
                    for (unsigned k = 0; k < 16; ++k)
                        lead[k] = weights[first * 16384u + k * 256u + threadIdx.x];
                }
                if (args.priorFFN.write.output)
                {
                    visitDecodeFFNColumns(args.priorFFN, args.priorFFN.write.hidden, [&](unsigned col, float value) {
                        cuda_detail::publishHCColumn(args.priorFFN.write, 0u, static_cast<int>(col), value);
                    });
                    grid.sync();
                    retireDecodeFFNSum(args.priorFFN, args.priorFFN.write.hidden);
                }
                if (blockIdx.x == gridDim.x - 1)
                {
                    cuda_detail::ingressRMS(args.read, scratch.hc);
                    __syncthreads();
                }
                {
                    // Every one of the original 256 lanes executes a single ascending
                    // chain. The CTA fold matches the floating projection exactly.
                    for (unsigned col = first; col < 24u; col += gridDim.x)
                    {
                        float acc = 0.f;
#pragma unroll 1
                        for (unsigned base = 0; base < 64; base += 16)
                        {
                            if (base || col != first)
                            {
#pragma unroll
                                for (unsigned k = 0; k < 16; ++k)
                                    lead[k] = weights[col * 16384u + (base + k) * 256u + threadIdx.x];
                            }
#pragma unroll
                            for (unsigned k = 0; k < 16; ++k)
                                acc = fmaf(args.read.trunk[(base + k) * 256u + threadIdx.x], lead[k], acc);
                        }
                        const float val = cuda_detail::reduce256(acc, scratch.hc.sum);
                        if (!threadIdx.x) mix.output[col] = val;
                    }
                    grid.sync();
                }
                if (!blockIdx.x) cuda_detail::ingressRead(args.read, scratch.hc);
                grid.sync();
                // Every normalized role is a K4096 BF16 matrix. One warp per
                // column; the original row stays live through the last tile.
                const auto &wave = args.normalized;
                for (unsigned tile = blockIdx.x; tile < wave.tiles; tile += gridDim.x)
                {
                    unsigned remaining = tile, projection = 0;
                    while (projection < wave.count && remaining >= wave.projections[projection].tiles)
                        remaining -= wave.projections[projection++].tiles;
                    if (projection >= wave.count) cuda_detail::invalidDeviceState();
                    const auto &operand = wave.projections[projection];
                    const unsigned col = remaining * 8 + (threadIdx.x >> 5);
                    if (col < static_cast<unsigned>(operand.columns))
                        bottleneck_lookahead::twinColumn<4096>(
                            wave.input, static_cast<const unsigned short *>(operand.floatingWeights), operand.output,
                            col);
                }
                grid.sync();
                // Each compact bank owns one CTA reading the joined projection and its
                // own old carry. The head transforms use disjoint operands in the same
                // wave, so attention observes both commitments at the original exit.
                const auto &attention = args.compressedAttention;
                const int position = args.hcaSeam.bound() ? *attention.pool.positions : 0;
                const bool completesLoan = args.hcaSeam.bound() && position >= 127 && (position & 127) == 127;
                if (completesLoan)
                {
                    const int block = position / 128;
                    if (block >= attention.pool.geometry.poolRows) cuda_detail::invalidDeviceState();
                    for (auto job = blockIdx.x; job < 2u; job += gridDim.x)
                    {
                        cuda_detail::executeHeadNormRopeTile(job == 0u ? args.queryBottleneck : args.rawFinish, 0,
                                                             scratch.head);
                        __syncthreads();
                    }
                    // Rotate the seam tiles past the two norm owners so the normal
                    // projection publication does not delay a fold when there is room.
                    const unsigned offset = min(2u, gridDim.x);
                    const unsigned first = (blockIdx.x + gridDim.x - offset) % gridDim.x;
                    const auto tiles =
                        (args.hcaSeam.channels() + hca_seam::kTileChannels - 1u) / hca_seam::kTileChannels;
                    auto *const folded = args.hcaSeam.folded();
                    for (auto tile = first; tile < tiles; tile += gridDim.x)
                        hca_seam::foldTile(attention.pool, position, tile, scratch.seamTile, folded);
                    grid.sync(); // the completion frontier; every old carry reader has retired
                    if (blockIdx.x == 0u)
                    {
                        auto &bank = scratch.compressor;
                        float sq = 0.0f;
                        for (auto c = threadIdx.x; c < args.hcaSeam.channels(); c += blockDim.x)
                        {
                            const float value = folded[c];
                            bank.vec[c] = value;
                            sq = fmaf(value, value, sq);
                        }
                        cuda_detail::finishCompletedCompressorInterval(attention.pool, block, sq, bank);
                        __syncthreads();
                        cuda_detail::writeCompressorCurrentCarry(attention.pool, attention.stateKV,
                                                                 attention.stateScore, position);
                    }
                }
                else if (!blockIdx.x)
                    cuda_detail::executeHeadNormRopeTile(args.queryBottleneck, 0, scratch.head);
                grid.sync();
                {
                    // Loan completion still has exclusive Query-B-prefix ownership through its original join.
                    const unsigned carry = completesLoan
                                               ? 0u
                                               : 1u + unsigned(args.compressedAttention.pool.pool != nullptr) +
                                                     unsigned(args.compressedIndexer.pool.pool != nullptr);
                    const unsigned jobs = carry + 1u;
                    for (unsigned task = blockIdx.x; task < jobs; task += gridDim.x)
                    {
                        if (task == carry)
                            cuda_detail::finishFour(args.read);
                        else if (!task)
                            cuda_detail::executeHeadNormRopeTile(args.rawFinish, 0, scratch.head);
                        else
                        {
                            const auto &state = task == 1u ? args.compressedAttention : args.compressedIndexer;
                            cuda_detail::commitCompressorSingleRow(state.pool, state.stateKV, state.stateScore,
                                                                   scratch.compressor);
                        }
                        __syncthreads();
                    }
                    const unsigned reserved = min(gridDim.x - 1u, jobs);
                    if (blockIdx.x >= reserved)
                        bottleneck_lookahead::projectColumns(args.bottleneck, reserved, gridDim.x - reserved);
                    grid.sync();
                }
                if (args.queryFinish.heads != a.attention.heads || args.queryFinish.headDim != 512 ||
                    args.queryFinish.data != a.attention.query || !a.attention.partial)
                    backend::invalidDeviceState();
                const unsigned primaryHeads = unsigned(a.attention.heads);
                static_assert(kDeepSeekV4SparseAttentionChunks == 4);
                const auto heads = primaryHeads + static_cast<unsigned>(args.indexFinish.heads);
                for (auto task = blockIdx.x; task < heads; task += gridDim.x)
                {
                    const bool primary = task < primaryHeads;
                    cuda_detail::executeHeadNormRopeTile(primary ? args.queryFinish : args.indexFinish,
                                                         static_cast<int>(primary ? task : task - primaryHeads),
                                                         scratch.head);
                    __syncthreads();
                    if constexpr (Keys == PreSumKeys::E4M3)
                    {
                        // Match the indexer read of the just-published post-QAT row.
                        // The first warp packs one head and must retire before a
                        // striding CTA reuses scratch.head for its next task.
                        if (!primary && unsigned(*args.indexFinish.positions) >= a.shortlist.firstCompetitivePosition)
                        {
                            const unsigned h = task - primaryHeads;
                            if (threadIdx.x < 32)
                            {
                                float *words = a.attention.partial;
                                backend::packHopperIndexerHead(
                                    scratch.head.head,
                                    reinterpret_cast<std::uint8_t *>(words + backend::pre_sum::kQueryCodes + h * 32),
                                    words + backend::pre_sum::kQueryScales + h);
                            }
                            __syncthreads();
                        }
                    }
                    else if constexpr (Keys == PreSumKeys::MXFP4)
                    {
                        if (!primary && unsigned(*args.indexFinish.positions) >= a.shortlist.firstCompetitivePosition)
                        {
                            backend::pre_sum::packIntegerHead(scratch.head.head, a.attention.partial,
                                                              task - primaryHeads);
                            __syncthreads(); // All four readers retire before the CTA reuses scratch.head.
                        }
                    }
                    // Read the same post-QAT words as the FP32 publication. No
                    // speculative packed load: both bindings require only 4B alignment.
                    if (primary)
                    {
                        const unsigned pair = threadIdx.x, stripe = pair >> 5, k = (pair >> 3) & 3;
                        const unsigned lane = (task & 7) * 4 + (pair & 3),
                                       i = ((task >> 3) & 1) + 2 * ((pair >> 2) & 1);
                        std::uint32_t limb[3];
                        backend::splitBF16(scratch.head.head[2 * pair], scratch.head.head[2 * pair + 1], limb);
                        float *dst = a.attention.partial + backend::pre_sum::kFragments +
                                     ((task >> 4) * 8 + stripe) * 1536 + k * 384 + i * 32 + lane;
#pragma unroll
                        for (unsigned z = 0; z < 3; z++)
                        {
                            dst[z * 128] = __uint_as_float(limb[z]);
                            // A physical final half-tile has no second set of
                            // eight heads. Initialize only the private MMA lanes.
                            if ((task & 8u) == 0 && task + 8 >= primaryHeads) dst[z * 128 + 32] = 0.f;
                        }
                        __syncthreads();
                    }
                }
            }
        }
        cooperative_groups::this_grid().sync();
        {
            const auto start = checkedStart(a.attention.positions, 1u);
            static_assert(backend::kThreads == 256);
            if (gridDim.x != resident || resident > 512 || a.attention.format.headDim != 512 ||
                a.attention.format.ropeDim != 64 || a.attention.rope.ropeDim != 64 ||
                a.attention.heads != after.a.groups * 8 || a.groups != (unsigned(a.attention.heads) + 15u) / 16u)
                backend::invalidDeviceState();
            const auto grid = cooperative_groups::this_grid();
            auto *scratch = storage;

            if (resident < 64 || a.attention.window != 128 ||
                ((reinterpret_cast<std::uintptr_t>(a.attention.rawRing) |
                  reinterpret_cast<std::uintptr_t>(a.attention.pool)) &
                 3u) ||
                (Selected ? (a.attention.access != CompressedAccess::Selected || a.attention.ratio != 4 ||
                             a.attention.topK != 512)
                          : !(a.attention.access == CompressedAccess::None ||
                              (a.attention.access == CompressedAccess::All && a.attention.ratio == 128))))
                backend::invalidDeviceState();

            const backend::pre_sum::QKWave wave{a.attention.output, after.a.output, unsigned(a.attention.heads)};
            unsigned completedRaw = 0;
            if constexpr (Selected)
            {
                const auto &s = a.shortlist;
                const auto &i = s.indexer;
                if (a.admittedContext <= 0 || start >= unsigned(a.admittedContext) || i.heads != 64 ||
                    i.format.headDim != 128 || i.format.fp8() != (Keys == PreSumKeys::E4M3) || i.topK != 512 ||
                    s.work.interval != 4u)
                    backend::invalidDeviceState();
                const auto span = OrderedVisibleTileSpan::atOrAfter(start, 1, s.firstCompetitivePosition);
                const auto tiles = s.work.count(span);
                const auto visible = min((start + 1u) / s.work.interval, static_cast<unsigned>(i.poolRows));
                // All score readers retire before any raw QK or PV image
                // can reuse this stripe. Last partial tile stores live keys only.
                if constexpr (Keys == PreSumKeys::MXFP4)
                {
                    if (tiles)
                    {
                        auto &dots = *reinterpret_cast<backend::pre_sum::IntegerScores *>(scratch);
                        for (unsigned first = 16u * blockIdx.x; first < visible; first += 16u * gridDim.x)
                        {
                            backend::pre_sum::scoreInteger16(i, a.attention.partial, visible, first, dots);
                            __syncthreads();
                        }
                    }
                }
                else if (tiles)
                {
                    auto &dots = *reinterpret_cast<backend::pre_sum::Score32 *>(scratch);
                    for (unsigned first = 32u * blockIdx.x; first < visible; first += 32u * gridDim.x)
                    {
                        backend::pre_sum::score32(i, a.attention.partial, visible, first, dots);
                        __syncthreads();
                    }
                }
                if (tiles) grid.sync();
                // Complete 16-key raw tiles (including the current chunk key) do
                // not consume selected IDs. Use the unpublished output banks; CTA0
                // retains the score prefix and exclusively publishes the shortlist.
                if (tiles)
                {
                    const backend::pre_sum::StripPlan strip(a.attention, start, 1, a.groups);
                    completedRaw = min(gridDim.x - 1u, static_cast<unsigned>(strip.raw / 16) * a.groups);
                    if (blockIdx.x && blockIdx.x <= completedRaw)
                        backend::pre_sum::qkStrip(a.attention, start, strip, blockIdx.x - 1u,
                                                  *reinterpret_cast<backend::SparsePartitionScratch *>(scratch), wave,
                                                  blockIdx.x - 1u);
                }
                if (!blockIdx.x)
                {
                    if (visible > static_cast<unsigned>(i.topK) && visible <= 9216u)
                        backend::pre_sum::cachedThreshold(i, static_cast<int>(visible),
                                                          *reinterpret_cast<backend::pre_sum::CachedRadix *>(scratch));
                    else
                        backend::publishIndexerShortlistRow<IndexerTopKArgs, false, true>(
                            i, 0, 0, static_cast<int>(visible), true,
                            *reinterpret_cast<backend::IndexerShortlistScratch *>(scratch));
                }
                grid.sync();
            }
            const int position = checkedStart(a.attention.positions, 1u);
            const int liveRaw = min(position + 1, 128);
            const int compact = Selected                                       ? min(512, (position + 1) / 4)
                                : a.attention.access == CompressedAccess::None ? 0
                                                                               : (position + 1) / 128;
            const int per = (liveRaw + (Selected ? 512 : compact) + 63) / 64;
            const unsigned chunks = 1 + (unsigned(liveRaw + compact) - 1) / (16 * per);
            const backend::pre_sum::StripPlan strip(a.attention, position, chunks, a.groups);
            if (position != int(start) || strip.pv > resident || strip.per != per || (Selected && per > 10))
                backend::invalidDeviceState();
            const backend::ResidentSparseDecodeRow row{static_cast<int>(start), static_cast<int>(chunks)};
            float m = 0.f, l = 0.f, o[4] = {};
            // Each rotating partial slot stays owned by the original (group,chunk).
            // A shorter last chunk may have zero keys this round; its CTA still
            // joins before final publication and never re-seeds the recurrence.
#pragma unroll 1
            for (int base = 0; base < (Selected ? 1 : strip.per); base += 10)
            {
                const int width = Selected ? strip.per : min(10, strip.per - base);
                const int last = min(width, max(0, strip.tiles - (int(chunks) - 1) * strip.per - base));
                const unsigned tasks = Selected ? strip.qk : ((int(chunks) - 1) * width + last) * a.groups;
                for (unsigned job = completedRaw + blockIdx.x; job < tasks; job += gridDim.x)
                {
                    const int chunk = job / (width * a.groups);
                    const unsigned task = Selected ? job : job + (chunk * (strip.per - width) + base) * a.groups;
                    backend::pre_sum::qkStrip(a.attention, position, strip, task,
                                              *reinterpret_cast<backend::SparsePartitionScratch *>(scratch), wave, job);
                    __syncthreads();
                }
                grid.sync();
                backend::pre_sum::pvStrip<Selected>(a.attention, row, strip,
                                                    *reinterpret_cast<backend::pre_sum::StripPV *>(scratch), wave, base,
                                                    m, l, o);
                // Exactly one grid release between waves. Retire both the
                // shared bank and all global QK readers before reusing them.
                if constexpr (!Selected)
                    if (base + 10 < strip.per) grid.sync();
            }
            grid.sync(); // The ordered combine reads only this position's issued partitions.
            for (unsigned tile = blockIdx.x; tile < 2u * static_cast<unsigned>(a.attention.heads); tile += gridDim.x)
                backend::pre_sum::mergeHalfHead(a.attention, row, tile);
        }
        cooperative_groups::this_grid().sync(); // All merged heads precede Wo-A.
        projectPairsA(after);
        cooperative_groups::this_grid().sync(); // Every Wo-B CTA reads all local low-rank outputs.
        auto &scratch = *reinterpret_cast<PreSumOutputScratch *>(storage);
        projectFan16(after, scratch.pairs);
        // The last CTA has released its pair bank and every raw reader has
        // retired. The collective cannot see either publication until exit.
        if (blockIdx.x == gridDim.x - 1u)
            cuda_detail::packRawRingRow(after.raw, 0, cuda_detail::contiguousStart(after.raw.positions, 0),
                                        scratch.raw);
#else
        backend::invalidDeviceState();
#endif
    }

    extern "C" __global__ __launch_bounds__(256, 3) void deepSeekV4PreSumCSA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a,
        const __grid_constant__ DecodeOutputArgs after, unsigned resident)
    {
        extern __shared__ __align__(16) std::uint8_t slab[];
        executePreSum<PreSumKeys::E4M3>(before, a, after, resident, slab);
    }

    extern "C" __global__ __launch_bounds__(256, 3) void deepSeekV4PreSumCSAMXFP4(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a,
        const __grid_constant__ DecodeOutputArgs after, unsigned resident)
    {
        extern __shared__ __align__(16) std::uint8_t slab[];
        executePreSum<PreSumKeys::MXFP4>(before, a, after, resident, slab);
    }

    extern "C" __global__ __launch_bounds__(256, 3) void deepSeekV4PreSumWindowOrHCA(
        const __grid_constant__ DecodeIngressArgs before, const __grid_constant__ ResidentSparseDecode a,
        const __grid_constant__ DecodeOutputArgs after, unsigned resident)
    {
        extern __shared__ __align__(16) std::uint8_t slab[];
        executePreSum<PreSumKeys::None>(before, a, after, resident, slab);
    }
}

namespace llaminar2::deepseek4::cuda
{
    namespace
    {
        /** @brief Bind the fixed one-row TP pre-sum cut. The peer sum stays outside this program.
 *
 * The original three operand validators own all shape checks. Only the combined entry is
 * admitted; subregions borrow the same scratch after a full cooperative completion edge.
 * The grid has at least 64 Wo owners. The 16-column waves have 256 tiles;
 * the wider Q-B wave uses all admitted CTAs. Sparse regions stride the live query tiles, never the capacity.
 */
        struct PreSumArguments
        {
            DecodeIngressArgs ingress;
            DecodeOutputArgs output;
        };

        void validatePreSumBanks(const NativeAttentionBinding &, const AttentionOutputPartialBinding &, int poolRows);

        static PreSumArguments bindPreSum(DeviceId device, const DecodeIngressBinding &first,
                                          const NativeAttentionBinding &binding,
                                          const AttentionOutputPartialBinding &last, NativeAttentionDecodeMode mode)
        {
            auto in = prepareIngressOperands(device, first);
            const auto out = prepareDecodePartial(device, last);
            auto &h = in.args;
            for (unsigned j = 0; j < h.normalized.count; ++j)
            {
                auto &op = h.normalized.projections[j];
                if (op.kind != Program::BF16 || op.reduction != 4096 || !op.tiles ||
                    op.tiles != static_cast<unsigned>(op.columns))
                    throw std::invalid_argument("DeepSeek-V4 pre-sum requires normalized BF16 columns of width 4096");
                const unsigned tiles = 1u + (op.tiles - 1u) / 8u;
                h.normalized.tiles -= op.tiles - tiles;
                op.tiles = tiles;
            }
            const auto &a = binding.attention;
            const auto &w = out.arguments;
            const auto &pool = h.compressedAttention.pool;
            const auto &index = h.compressedIndexer.pool;
            const bool selected = a.access == CompressedAccess::Selected;
            const bool compressed = selected || a.access == CompressedAccess::All;
            if (!in.lookahead || in.general || h.read.hidden != 4096 || h.read.hc != 4 || h.read.mixed ||
                h.mix.projections[0].kind != Program::F32 || h.queryFinish.heads != a.heads ||
                h.queryFinish.headDim != 512 || h.queryFinish.positions != a.positions ||
                h.queryFinish.data != a.query || h.rawFinish.data != a.chunkKV || h.rawFinish.headDim != 512 ||
                h.rawFinish.positions != a.positions || h.rawFinish.quant != ActivationQuant::FP8NopeBF16Rope ||
                a.heads < 8 || (a.heads % 8) || a.format.headDim != 512 || a.format.ropeDim != 64 || a.window != 128 ||
                a.ratio != (selected     ? 4
                            : compressed ? 128
                                         : 0) ||
                (!compressed && a.access != CompressedAccess::None) || first.compressor.has_value() != compressed ||
                first.indexer.has_value() != selected ||
                (compressed && (!pool.pool || pool.pool != a.pool || pool.geometry.ratio != a.ratio ||
                                pool.geometry.headDim != 512 || pool.geometry.ropeDim != 64)) ||
                (reinterpret_cast<std::uintptr_t>(a.rawRing) | reinterpret_cast<std::uintptr_t>(a.pool)) % 4u)
                throw std::invalid_argument(
                    "DeepSeek-V4 pre-sum requires the original Hopper projection, head and compact owners");
            if (selected)
            {
                const auto &i = *binding.indexer;
                if ((mode != NativeAttentionDecodeMode::PreSum && mode != NativeAttentionDecodeMode::Flow) || binding.admittedContext <= 0 || i.heads != 64 ||
                    i.format.storage != index.geometry.indexerStorage || index.geometry.headDim != 128 ||
                    i.format.headDim != 128 || i.topK != 512 || i.stripeDegree || h.indexFinish.heads != 64 ||
                    h.indexFinish.headDim != 128 ||
                    h.indexFinish.quant !=
                        (i.format.fp8() ? ActivationQuant::HadamardE4M3 : ActivationQuant::HadamardFP4) ||
                    i.query != h.indexFinish.data || h.indexFinish.positions != a.positions ||
                    i.weights != first.indexer->weights.output || first.indexer->weights.columns != 64 ||
                    i.pool != index.pool || i.poolRows != index.geometry.poolRows ||
                    i.poolRows != pool.geometry.poolRows || i.poolRows < 1 + (binding.admittedContext - 1) / 4 ||
                    reinterpret_cast<std::uintptr_t>(i.pool) % alignof(float))
                    throw std::invalid_argument(
                        "DeepSeek-V4 pre-sum requires original Hopper CSA keys, weights and score row");
            }
            if (out.arithmetic != Program::BF16 || w.columns != 4096 || w.a.format != WeightFormat::BF16 ||
                w.a.groups != a.heads / 8 || w.a.rank != 1024 || w.a.groupWidth != 4096 || w.a.input != a.output ||
                w.raw.ring != a.rawRing || w.raw.kv != a.chunkKV || w.raw.positions != a.positions ||
                w.raw.window != 128 || w.raw.format.headDim != 512 || w.raw.format.ropeDim != 64)
                throw std::invalid_argument(
                    "DeepSeek-V4 pre-sum requires a local FP32 Wo partial and the matching raw-ring retirement");
            validatePreSumBanks(binding, last, pool.geometry.poolRows);
            return {h, w};
        }

        /** @brief Require separate original split, attention and Wo-A banks for
         * both fixed programs. Query and key readers may overlap publication;
         * no shifted subview of a protected operand may borrow these banks. */
        void validatePreSumBanks(const NativeAttentionBinding &binding, const AttentionOutputPartialBinding &last, int poolRows)
        {
            const auto &a = binding.attention;
            const auto &wo = last.lowRank;
            const auto headBytes = std::size_t(a.format.headDim) * sizeof(float);
            const auto low = std::size_t(wo.groups) * wo.rank;
            struct Bank
            {
                const void *ptr;
                std::size_t bytes;
            };
            const Bank banks[] = {{a.partial, deepSeekV4SparseAttentionPartialElements(a.heads, a.format.headDim) * sizeof(float)},
                                  {a.output, a.heads * headBytes}, {wo.output, low * sizeof(float)}};
            const auto exclude = [](Bank x, Bank y) {
                const auto p = reinterpret_cast<std::uintptr_t>(x.ptr);
                const auto q = reinterpret_cast<std::uintptr_t>(y.ptr);
                if (!p || !q || (p <= q ? q - p < x.bytes : p - q < y.bytes))
                    throw std::invalid_argument("DeepSeek-V4 pre-sum transient banks alias a live reader or writer");
            };
            exclude(banks[0], banks[1]);
            exclude(banks[0], banks[2]);
            exclude(banks[1], banks[2]);
            const auto disjoint = [&](const void *ptr, std::size_t n) {
                for (auto bank : banks)
                    exclude(bank, {ptr, n});
            };
            const auto elements = low * wo.groupWidth;
            disjoint(wo.weight, wo.format == WeightFormat::Q8_0 ? elements / 32u * math::kQ8BlockBytes :
                elements * (wo.format == WeightFormat::FP32 ? sizeof(float) : sizeof(std::uint16_t)));
            if (const auto *w = std::get_if<FloatingDecodeProjection>(&last.outputWeights))
                disjoint(w->weights, low * last.columns * (w->encoding == FloatingDecodeProjection::Encoding::FP32
                    ? sizeof(float) : sizeof(std::uint16_t)));
            else
            {
                // Immutable native planes belong to the prepared weight store;
                // only the two pack views participate in scratch reuse.
                disjoint(last.codes.data(), last.codes.size_bytes());
                disjoint(last.scales.data(), last.scales.size_bytes());
            }
            disjoint(last.partial.data(), last.partial.size_bytes());
            disjoint(a.query, a.heads * headBytes);
            disjoint(a.chunkKV, headBytes);
            disjoint(a.sinks, std::size_t(a.heads) * sizeof(float));
            disjoint(a.positions, sizeof(std::int32_t));
            disjoint(a.rawRing, std::size_t(a.window) * a.format.entryBytes());
            if (a.access != CompressedAccess::None && !binding.paged) disjoint(a.pool, std::size_t(poolRows) * a.format.entryBytes());
            if (binding.indexer)
            {
                const auto &i = *binding.indexer;
                disjoint(i.scores, std::size_t(i.poolRows) * i.scoreRows * sizeof(float));
                disjoint(i.query, std::size_t(i.heads) * i.format.headDim * sizeof(float));
                disjoint(i.weights, std::size_t(i.heads) * sizeof(float));
                if (!binding.paged) disjoint(i.pool, std::size_t(i.poolRows) * i.format.entryBytes());
                disjoint(i.selected, std::size_t(i.topK) * sizeof(std::int32_t));
            }
        }

    }
}

/** @file CUDADeepSeekV4GeneralPreSum.inc
 * @brief Complete fixed-row TP program for arbitrary admitted projection encodings.
 * Included after the original ingress, projection and sparse phase definitions.
 * The native partition schedules are those of the separate prepared matrices;
 * no intermediate is repacked, widened or handed to another compute launch.
 */
namespace llaminar2::deepseek4::cuda
{
namespace
{
    /** @brief Wo-B borrows its original K32 workspace only after the joined Wo-A wave. */
    struct GeneralPreSumArguments
    {
        DecodeIngressArgs ingress;
        GroupedProjectionArgs lowRank;
        IngressProjectionWave<1> output;
        std::int8_t *codes;
        float *scales;
        NativeAttentionDecodeMode mode;
        bool lookahead;
        PeerPushBinding sum; ///< Declared inline: this kernel pushes the finished partial, because the collective stage launches nothing.
        bool codebooks; ///< Some matrix is neither Q8_0 nor floating and needs the dispatch over all codebooks.
    };
    static_assert(sizeof(GeneralPreSumArguments) + sizeof(ResidentSparseDecode) + 16u < 32764u);

    /** @brief Every submitted CTA owns work in a compulsory projection wave.
     * Sparse tasks stride the same grid at the actual device position. No sparse
     * position, score count or assignment is read by the host at record time.
     * @tparam Codebooks Whether every K32 block dispatches over all codebooks. Without it, packed matrices are Q8_0 and use its coalesced
     * tile. Both compute the same block contributions and add them in the same order, so the results are identical. */
    template <bool Codebooks>
    __device__ __forceinline__ void executeGeneralPreSum(const GeneralPreSumArguments &args, const ResidentSparseDecode &a)
    {
        visitGrid<GridRegion::PreSum>(a.visit, 1);
        extern __shared__ __align__(16) std::uint8_t preSumScratch[];
        auto *const scratch = preSumScratch;
        const auto grid = cooperative_groups::this_grid();
        auto &bank = *reinterpret_cast<IngressScratch *>(scratch);
        // On SM80 the warp gather spills across the full program's Q/K and
        // PV live ranges. Borrow the vacant score row until the first MMA.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
        constexpr auto slots = backend::SparseSlotExchange::ScoreRow;
#else
        constexpr auto slots = backend::SparseSlotExchange::Warp;
#endif
        executeDecodeIngress<Codebooks>(args.ingress, bank, grid, args.lookahead);
        grid.sync(); // Query, current KV and both compact carries precede every sparse read.
        const auto start = checkedStart(a.attention.positions, 1u);
        if (a.attention.access != CompressedAccess::Selected)
            executeResidentSparseDecode<false, false, slots>(a, start, scratch, false);
        else
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
            if (args.mode == NativeAttentionDecodeMode::GeneralSpread)
                executeResidentSparseDecode<true, true>(a, start, scratch, a.shortlist.indexer.format.fp8());
            else
#endif
                executeResidentSparseDecode<true, false, slots>(a, start, scratch, a.shortlist.indexer.format.fp8());
        }
        grid.sync(); // Retire the last reader of the overwritten raw ring slot.
        if (!blockIdx.x)
            backend::packRawRingRow(a.raw, 0, static_cast<int>(start),
                *reinterpret_cast<backend::RawRingPackScratch *>(scratch));
        publishDecodeWoA(args.lowRank);
        grid.sync(); // Wo-A and raw packing both retire before shared scratch and K32 reuse.
        runIngressProjectionWave<Codebooks, IngressProjectionSchedule::TerminalPartial>(args.output, args, bank.projection, grid);
        if (args.sum.endpoints)
        {
            // Any encoding may have written the partial, so push it from the complete row instead of from every projection leaf.
            // The join also makes the epoch that the ingress retired visible to every sender.
            namespace inlined = ::llaminar2::cuda::inline_rank_sum;
            grid.sync();
            const auto &partial = args.output.projections[0];
            for (auto column = blockIdx.x * backend::kThreads + threadIdx.x; column < static_cast<unsigned>(partial.columns);
                 column += gridDim.x * backend::kThreads)
                inlined::send(args.sum, column, partial.output[column], inlined::epochOf(args.sum, column));
        }
    }
    extern "C" __global__ __launch_bounds__(backend::kThreads) void deepSeekV4GeneralPreSum(
        const __grid_constant__ GeneralPreSumArguments args, const __grid_constant__ ResidentSparseDecode a)
    {
        executeGeneralPreSum<true>(args, a);
    }
    /** @brief The same program for Q8_0 and floating matrices only. */
    extern "C" __global__ __launch_bounds__(backend::kThreads) void deepSeekV4GeneralPreSumQ8(
        const __grid_constant__ GeneralPreSumArguments args, const __grid_constant__ ResidentSparseDecode a)
    {
        executeGeneralPreSum<false>(args, a);
    }

    /** @brief Validate cross-phase aliases beyond each operand's own cold checks.
     * The only mutable banks loaned across waves are the original named views.
     * A consumer must not silently read a foreign head, score image or raw slot. */
    GeneralPreSumArguments bindGeneralPreSum(DeviceId device, const DecodeIngressBinding &first,
        const NativeAttentionBinding &binding, const AttentionOutputPartialBinding &last,
        NativeAttentionDecodeMode mode, unsigned &work)
    {
        const auto in = prepareIngressOperands(device, first);
        const auto wo = validateDecodePartial(device, last);
        const auto &h = in.args;
        const auto &a = binding.attention;
        const auto &w = last.lowRank;
        const bool selected = a.access == CompressedAccess::Selected;
        const bool compressed = selected || a.access == CompressedAccess::All;
        const auto &pool = h.compressedAttention.pool;
        if (h.queryFinish.heads != a.heads || h.queryFinish.headDim != a.format.headDim ||
            h.queryFinish.data != a.query || h.queryFinish.positions != a.positions ||
            h.rawFinish.data != a.chunkKV || h.rawFinish.headDim != a.format.headDim ||
            h.rawFinish.positions != a.positions || h.rawFinish.quant != ActivationQuant::FP8NopeBF16Rope ||
            h.rawFinish.rope.ropeDim != a.format.ropeDim || h.read.hidden != last.columns ||
            a.ratio != (selected ? 4 : compressed ? 128 : 0) ||
            (!compressed && a.access != CompressedAccess::None) || first.compressor.has_value() != compressed ||
            first.indexer.has_value() != selected || (compressed && (pool.pool != a.pool ||
                pool.geometry.ratio != a.ratio || pool.geometry.headDim != a.format.headDim ||
                pool.geometry.ropeDim != a.format.ropeDim)) || !last.raw || last.raw->ring != a.rawRing ||
            last.raw->kv != a.chunkKV || last.raw->positions != a.positions || last.raw->window != a.window ||
            last.raw->format.headDim != a.format.headDim || last.raw->format.ropeDim != a.format.ropeDim ||
            w.input != a.output || a.heads % w.groups ||
            std::int64_t(w.groups) * w.groupWidth != std::int64_t(a.heads) * a.format.headDim)
            throw std::invalid_argument("DeepSeek-V4 general pre-sum lost an original query, KV or Wo edge");
        if (selected)
        {
            const auto &i = *binding.indexer;
            const auto &keys = h.compressedIndexer.pool;
            if (binding.admittedContext <= 0 || i.poolRows < 1 + (binding.admittedContext - 1) / i.ratio ||
                i.stripeDegree || i.query != h.indexFinish.data || i.heads != h.indexFinish.heads ||
                i.format.headDim != h.indexFinish.headDim || h.indexFinish.positions != a.positions ||
                i.weights != first.indexer->weights.output || first.indexer->weights.columns != i.heads ||
                keys.pool != i.pool || keys.geometry.poolRows != i.poolRows || pool.geometry.poolRows != i.poolRows ||
                keys.geometry.headDim != i.format.headDim || keys.geometry.indexerStorage != i.format.storage ||
                h.indexFinish.quant != (i.format.fp8() ? ActivationQuant::HadamardE4M3 : ActivationQuant::HadamardFP4))
                throw std::invalid_argument("DeepSeek-V4 general pre-sum requires the original CSA key and query owners");
        }
        validatePreSumBanks(binding, last, pool.geometry.poolRows);
        IngressProjectionWave<1> wave{};
        wave.projections[0] = wo;
        wave.input = w.output;
        wave.count = 1u;
        wave.tiles = wo.tiles;
        wave.packedBlocks = wo.packed() ? wo.native.blocks_per_row : 0u;
        constexpr unsigned warps = backend::kThreads / 32u;
        const unsigned columns = static_cast<unsigned>(w.groups * w.rank);
        work = std::max({ingressLiveBlocks(h, in.packed), (columns + warps - 1u) / warps,
            wave.tiles, (wave.packedBlocks + warps - 1u) / warps});
        return {h, w, wave, last.codes.data(), last.scales.data(), mode, in.lookahead, last.sum,
                in.general || wo.kind == ingress_projection::DecodeKind::Native};
    }
}
}

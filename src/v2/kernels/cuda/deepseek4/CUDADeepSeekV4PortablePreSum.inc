/** @file CUDADeepSeekV4PortablePreSum.inc
 * @brief Counted original-arithmetic dense TP pre-sum. Included with the original
 * ingress and sparse owners so they share the same arithmetic and live work rules.
 *
 * The common projection loop reads the four wave descriptions in place. On
 * large-slab targets explicit phase calls bound operand lifetimes; all other
 * targets share one codebook loop. Neither widens short projection rosters. All lanes
 * traverse every phase; only the tasks owned within each phase vary by CTA.
 */
#include "CUDADeepSeekV4PrefillOutputTiles.cuh"

namespace llaminar2::deepseek4::cuda
{
namespace
{
    /** @brief The SM80 compiler retains loop invariants through the sparse
     * recurrence. A straight-line schedule and a shared Q plane remove those
     * overlapping live ranges. Match the loaded image, including a PTX JIT. */
    __host__ __device__ constexpr bool stagedPortableQuery(unsigned capability)
    { return capability == 80 || capability == 90; }

    /** @brief Non-owning view of a grid-constant projection roster. */
    struct PortableWave
    {
        static constexpr unsigned capacity = 7;
        const wave::ResidentProjection *projections;
        const float *input;
        unsigned count, reduction;
        bool packs;
        static constexpr bool fixedKDouble = false;

        template<unsigned N>
        __device__ __forceinline__ explicit PortableWave(const wave::ResidentProjectionWave<N> &w)
            : projections(w.projections), input(w.input), count(w.count), reduction(w.reduction), packs(w.packs)
        {
            static_assert(N <= capacity);
        }
    };

    /** @brief The score slab and packed sparse records also start at byte zero.
     * Their geometry-dependent requirements participate in cold admission. */
    union PortablePreSumScratch
    {
        PrefillIngressScratch ingress;
        post_attention::PrefillOutputScratch output;
        backend::RawRingPackScratch raw;
    };
    static_assert(alignof(PortablePreSumScratch) <= 16);

    /** @brief One positive grid bound for the original counted operators. Empty
     * chunks read neither positions nor sparse keys and enable no compute work. */
    __device__ __forceinline__ unsigned portablePreSumBlocks(const PrefillIngressArgs &a, const AttentionRows &s,
        const CompetitiveShortlist &index, const post_attention::PrefillProjectionTiles &wo, unsigned resident)
    {
        const unsigned rows = a.rows.activeRows();
        if (!rows) return 0;
        const auto start = checkedStart(s.positions, rows);
        unsigned peak = max(prefillIngressGrid<false>(a, rows, resident), rows * s.groups);
        peak = max(peak, post_attention::prefillProjectionWork(wo, rows));
        if (index.indexer.selected)
            peak = max(peak, countedScoreBlocks(index, start, rows, countedScorePass(index, start, rows), resident));
        return min(resident, peak);
    }

    /** @brief Both schedules finish the same compact publications and sparse
     * recurrence, and retire only the raw rows that survive in the window. */
    template<bool StageQuery>
    __device__ __forceinline__ void portableSparseToLowRank(const PrefillIngressArgs &a, const SparseAttentionArgs &sparse,
        const CompetitiveShortlist &index, const RawStoreArgs &raw, const post_attention::PrefillProjectionTiles &wo,
        unsigned rows, PortablePreSumScratch &scratch, cooperative_groups::grid_group grid)
    {
        finishIngressQueryHeads(a, rows, scratch.ingress.head);
        commitPrefillCompactState(a.compressedAttention, rows, grid);
        commitPrefillCompactState(a.compressedIndexer, rows, grid);
        grid.sync();
        if (index.indexer.selected)
        {
            publishCompetitiveShortlist<true>(index, gridDim.x);
            grid.sync();
        }
        backend::sparseAttentionBody<true, SparseAttentionArgs, backend::SparseFP32Publication, true, false, true, StageQuery>(
            sparse, backend::SparseFP32Publication{});
        grid.sync();
        const unsigned first = rows - min(rows, static_cast<unsigned>(raw.window));
        for (auto r = first + blockIdx.x; r < rows; r += gridDim.x)
        {
            const auto start = backend::contiguousStart(raw.positions, static_cast<int>(r));
            backend::packRawRingRow(raw, static_cast<int>(r), start + static_cast<int>(r), scratch.raw);
            __syncthreads();
        }
        post_attention::publishPrefillLowRank(wo, rows, scratch.output, grid);
    }

    /** @brief A shared projection schedule with topologically ordered joins.
     * The attention body consumes the original FP32 heads and packed ring. Raw
     * retirement and Wo-A are disjoint, and the Wo-A join orders both before
     * Wo-B repacks the same K32 workspace last used by the query wave. */
    extern "C" __global__ __launch_bounds__(backend::kThreads) void deepSeekV4PortablePreSum(
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ SparseAttentionArgs sparse,
        const __grid_constant__ CompetitiveShortlist index, const __grid_constant__ RawStoreArgs raw,
        const __grid_constant__ post_attention::PrefillProjectionTiles wo)
    {
        const unsigned rows = a.rows.activeRows();
        visitGrid<GridRegion::PreSum>(a.visit, rows);
        // Dense TP on SM90 always takes the split entry, which owns its tape. No other member has a preceding sum.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        constexpr bool tape = false;
#else
        constexpr bool tape = true;
#endif
        if (!rows || (!tape && a.priorTape.bank) || a.member != IngressMember::Original || a.bf16Trunk || a.query.fixedKDouble ||
            (sparse.access == CompressedAccess::Selected) != (index.indexer.selected != nullptr))
            backend::invalidDeviceState();
        extern __shared__ __align__(16) std::uint8_t portableBank[];
        auto &scratch = *reinterpret_cast<PortablePreSumScratch *>(portableBank);
        auto grid = cooperative_groups::this_grid();
        publishPriorFFN<tape>(a, rows, grid);
        constexpr auto domain = wave::bk::ResidentBK64TileDomain::AllCodebooks;
        constexpr auto form = wave::ResidentFloatingTileForm::CompactWarpColumn;
#if defined(__CUDA_ARCH__)
        if constexpr (stagedPortableQuery(__CUDA_ARCH__ / 10))
        {
            wave::publishResidentProjectionWave<domain, false, form>(a.mix, a.bank, rows, scratch.ingress.projection, grid);
            hc_warp::publishRows(a.read, rows, scratch.ingress.hcWarp);
            grid.sync();
            // SM90 dense TP uses the split entry. Keep the compact scalar
            // reader in its unused portable image rather than two BF16 bodies.
            constexpr bool vectorRows = __CUDA_ARCH__ == 800;
            wave::publishResidentProjectionWave<domain, false, form>(a.normalized, a.bank, rows, scratch.ingress.projection,
                grid, vectorRows ? normalizedVectorSlots(a) : wave::ResidentRowVectorSlots{});
            finishIngressBottleneckAndRaw(a, rows, scratch.ingress.head);
            grid.sync();
            wave::publishResidentProjectionWave<domain, false, form>(a.query, a.bank, rows, scratch.ingress.projection, grid);
            portableSparseToLowRank<true>(a, sparse, index, raw, wo, rows, scratch, grid);
            wave::publishResidentProjectionWave<domain, false, form>(wo.output, wo.bank, rows, scratch.ingress.projection, grid);
            return;
        }
#endif
        // Keep a single tile loop in the binary, including the affine edge
        // readers, source IQ tables, and original ascending K32 accumulation.
#pragma unroll 1
        for (unsigned phase = 0; phase != 4; ++phase)
        {
            const auto view = phase == 0 ? PortableWave(a.mix) : phase == 1 ? PortableWave(a.normalized) :
                phase == 2 ? PortableWave(a.query) : PortableWave(wo.output);
            const auto bank = phase == 3 ? wo.bank : a.bank;
            if (view.packs) wave::publishResidentDenseK32(view.input, view.reduction, rows, bank, grid);
            const auto vectors = phase == 1 ? normalizedVectorSlots(a) : wave::ResidentRowVectorSlots{};
            wave::publishResidentProjectionWaveTiles<domain, false, form>(view, bank, rows, scratch.ingress.projection, grid,
                [&](unsigned r, unsigned k) { return view.input[std::size_t(r) * view.reduction + k]; }, view.input, vectors);
            if (phase == 0)
            {
                hc_warp::publishRows(a.read, rows, scratch.ingress.hcWarp);
                grid.sync();
            }
            else if (phase == 1)
            {
                finishIngressBottleneckAndRaw(a, rows, scratch.ingress.head);
                grid.sync();
            }
            else if (phase == 2)
                portableSparseToLowRank<false>(a, sparse, index, raw, wo, rows, scratch, grid);
        }
    }

    /** @brief Size one dynamic bank for the four disjoint scratch lifetimes.
     * Preserve the original score order but fit complete eight-warp tiles to
     * the loaded kernel's remaining SMEM, not a standalone scorer's budget. */
    NativeCooperativeKernelAdmission preparePortablePreSum(DeviceId device, const SparseAttentionArgs &sparse,
        std::optional<CompetitiveShortlist> &index, std::uint64_t generation, NativeCoResidencyReservation reserve)
    {
        if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 portable pre-sum must be admitted before capture");
        const auto &hw = cudaHardwareMetadata().at(device.ordinal);
        if (deepSeekV4SplitIngressSelected(PrefillQueryArithmetic::CountedDenseTensorParallel, hw.sm_major, hw.sm_minor))
            throw std::invalid_argument("DeepSeek-V4 portable pre-sum cannot replace a split arithmetic member");
        const auto *entry = reinterpret_cast<const void *>(deepSeekV4PortablePreSum);
        constexpr auto keyRows = sizeof(std::uint16_t) * backend::kWarps * backend::kAttentionKeyTile * backend::kAttentionKeyStride;
        const auto packed = (backend::countedSparsePackedBytes(sparse.format) + 15u) & ~15u;
        cudaFuncAttributes attr{};
        const auto status = cudaFuncGetAttributes(&attr, entry);
        if (status != cudaSuccess) throw std::runtime_error(std::string("DeepSeek-V4 portable pre-sum resources: ") + cudaGetErrorString(status));
        constexpr auto query = sizeof(std::uint32_t) * (backend::kAttentionSliceDims / 16) * backend::kAttentionSplitTerms * 4 * backend::kThreads;
        auto bytes = std::max(sizeof(PortablePreSumScratch), packed + keyRows + (stagedPortableQuery(attr.ptxVersion) ? query : 0u));
        if (index)
        {
            if (hw.shared_memory_optin_per_block <= attr.sharedSizeBytes)
                throw std::invalid_argument("DeepSeek-V4 portable pre-sum has no dynamic score budget");
            const auto limit = hw.shared_memory_optin_per_block - attr.sharedSizeBytes;
            const auto &i = index->indexer;
            auto &tile = index->tile;
            tile = counted_indexer::quoteJoined(i, limit);
            bytes = std::max(bytes, tile.sharedBytes(i.heads, i.format));
        }
        return Native::prepare(device, entry, backend::kThreads, bytes, generation,
            NativeResidentLaunchPolicy::Cooperative, reserve);
    }
}
}

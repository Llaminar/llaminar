/**
 * @file CUDADeepSeekV4PrefillIngress.inc
 * @brief Participant-local cooperative DeepSeek-V4 prefill ingress, with no child kernel submissions.
 *
 * Each wave uses one original FP32 activation prefix: trunk mixer, normalized
 * projection group, then query bottleneck group. Wave joins order workspace
 * reuse. Head transforms retain original reduction trees. Compact interval
 * readers and carry replacement are separate ordered waves in this grid;
 * attention observes only the original completed bank frontiers.
 */
#include "CUDADeepSeekV4PrefillIngress.h"
#include "CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "CUDADeepSeekV4PrefillIngressHopper.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressPlan.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"

#include <cooperative_groups.h>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4::cuda
{
namespace
{
    using namespace ingress;
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;

    /** @brief Every CTA reuses its native scratch only after all previous byte readers have joined. */
    union PrefillIngressScratch
    {
        wave::ResidentProjectionScratch projection;
        cuda_detail::HCReadScratch hc;
        hc_warp::Scratch hcWarp;
        cuda_detail::HeadNormRopeTileScratch head;
        float grouped[cuda_detail::kProjectionRowTile][cuda_detail::kProjectionColumns];
    };

    /** @brief Admit only the original normalized BF16 roles to row-vector staging.
     * @details Exact verifier ingress retains its leading q_a ownership. Counted
     * prefill also stages raw KV and the roles of admitted compact owners: ratio
     * 4 or 128 main compressor and ratio 4 indexer. Binding validated those
     * geometries against the corresponding projection widths and destinations.
     * Neither a particular SM nor an aligned/full global tile is required.
     * Other encodings and the separate query (including counted FP64) are not
     * selected by this slot mask.
     */
    __device__ __forceinline__ wave::ResidentRowVectorSlots normalizedVectorSlots(const PrefillIngressArgs &a)
    {
        const auto bit = [](NormalizedRole role) { return 1u << static_cast<unsigned>(role); };
        auto mask = bit(NormalizedRole::QueryA);
        if (a.queryOwner == QueryFinishOwner::CountedWarp)
        {
            mask |= bit(NormalizedRole::RawKV);
            if (a.compressedAttention.pool.pool)
                mask |= bit(NormalizedRole::CompressorKV) | bit(NormalizedRole::CompressorGate);
            if (a.compressedIndexer.pool.pool)
                mask |= bit(NormalizedRole::IndexKV) | bit(NormalizedRole::IndexGate) | bit(NormalizedRole::IndexWeight);
        }
        return {mask};
    }

    /** @brief Finish the original shared Q/KV wave after the caller's completed HC mixer. */
    __device__ __forceinline__ void publishIngressAfterMix(const PrefillIngressArgs &a, unsigned rows,
        PrefillIngressScratch &scratch, cooperative_groups::grid_group grid, wave::ResidentRowVectorSlots vectors = {})
    {
        hc_warp::publishRows(a.read, rows, scratch.hcWarp);
        grid.sync();
        wave::publishResidentProjectionWave(a.normalized, a.bank, rows, scratch.projection, grid, vectors);
        finishIngressBottleneckAndRaw(a, rows, scratch.head);
        grid.sync();
        wave::publishResidentProjectionWave(a.query, a.bank, rows, scratch.projection, grid);
        finishIngressQueryHeads(a, rows, scratch.head);
    }

    /** @return Number of real grouped mixer column tiles for the original draft. */
    __device__ __host__ unsigned draftMixerTiles(const GroupedProjectionArgs &mix)
    {
        return ::llaminar2::cuda::prefill::residentBK64Tiles(mix.rank, cuda_detail::kProjectionOutputsPerCTA);
    }

    /** @return Peak CTA work of actual fixed draft rows, bounded by native occupancy. */
    __device__ __host__ unsigned draftIngressGrid(const PrefillIngressArgs &a, const GroupedProjectionArgs &mix, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(mix.extent.rows);
        const auto tiles = ::llaminar2::cuda::prefill::residentBK64Tiles(rows, cuda_detail::kProjectionRowTile) * draftMixerTiles(mix);
        const auto projections = prefillIngressGrid(a, rows, resident);
        const auto peak = tiles > projections ? tiles : projections;
        return peak < resident ? peak : resident;
    }

    /** @brief Compute the exact original fixed mixer and Q/KV projections in one cooperative grid. */
    __global__ __launch_bounds__(cuda_detail::kThreads) void draftAttentionIngressKernel(
        const __grid_constant__ PrefillIngressArgs a, const __grid_constant__ GroupedProjectionArgs mix, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(mix.extent.rows);
        if (gridDim.x != draftIngressGrid(a, mix, resident)) cuda_detail::invalidDeviceState();
        __shared__ PrefillIngressScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        const auto cols = draftMixerTiles(mix);
        const auto tiles = ::llaminar2::cuda::prefill::residentBK64Tiles(rows, cuda_detail::kProjectionRowTile) * cols;
        for (auto tile = blockIdx.x; tile < tiles; tile += gridDim.x)
        {
            const auto first = (tile / cols) * cuda_detail::kProjectionRowTile;
            const auto live = min(rows - first, static_cast<unsigned>(cuda_detail::kProjectionRowTile));
            cuda_detail::executeGroupedProjectionTile(mix, static_cast<int>(tile % cols), static_cast<int>(first),
                static_cast<int>(live), scratch.grouped);
            __syncthreads();
        }
        grid.sync(); // Mix columns can be produced by CTAs other than the HC reader.
        publishIngressAfterMix(a, rows, scratch, grid);
    }

    /** @brief Original local attention ingress math and exact compact bank publication in one native program. */
    __global__ __launch_bounds__(cuda_detail::kThreads) void prefillAttentionIngressKernel(
        const __grid_constant__ PrefillIngressArgs a, unsigned resident)
    {
        static_assert(wave::kResidentProjectionThreads == cuda_detail::kThreads);
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (!rows || gridDim.x != prefillIngressGrid(a, rows, resident)) cuda_detail::invalidDeviceState();
        __shared__ PrefillIngressScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        publishPriorFFN(a, rows, grid);
        wave::publishResidentProjectionWave(a.mix, a.bank, rows, scratch.projection, grid);
        publishIngressAfterMix(a, rows, scratch, grid, normalizedVectorSlots(a));
        // Compressor operands were published by earlier completed projection
        // waves. Head transforms and both compact streams are disjoint.
        commitPrefillCompactState(a.compressedAttention, rows, grid);
        commitPrefillCompactState(a.compressedIndexer, rows, grid);
    }

#if CUDART_VERSION >= 13000
    /** @brief Bind the active extent to this exact imported cooperative handle without a host count. */
    __global__ void selectPrefillIngressGrid(cudaGraphDeviceNode_t handle, const __grid_constant__ PrefillIngressArgs a,
        unsigned resident)
    {
        const auto grid = prefillIngressGrid(a, static_cast<unsigned>(a.rows.activeRows()), resident);
        if (grid && cudaGraphKernelNodeSetGridDim(handle, dim3(grid)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, grid != 0u) != cudaSuccess) __trap();
    }
#endif


}

/** @brief Immutable program plus exact compiled register/residency admission. */
struct PrefillIngressProgram::Impl
{
    PrefillIngressArgs arguments;
    NativeCooperativeKernelAdmission native;
    std::optional<GroupedProjectionArgs> draftMixer;
    using SplitOperands = std::variant<std::monostate, HopperIngressMaps, HopperGeneralIngressOperands>;
    SplitOperands splitOperands;

    /** @brief Use the same admitted cap for the shared selector and the cooperative work node. */
    unsigned residentGrid() const noexcept
    {
        return native.maximumGrid();
    }

#if CUDART_VERSION >= 13000
    /** @brief Same work argument image for a stand-alone or dense TP grid selector. */
    template<class Consumer> auto withWork(Consumer &&consume) const
    {
        CUDACapturedKernelWork work{{.func = const_cast<void *>(native.function()), .gridDim = dim3(1),
            .blockDim = dim3(native.threads()), .sharedMemBytes = static_cast<unsigned>(native.dynamicSharedBytes())},
            CUDACapturedKernelGrid::Cooperative};
        auto args = arguments;
        auto resident = residentGrid();
        return std::visit([&](auto operands) {
            if constexpr (std::is_same_v<decltype(operands), std::monostate>)
            {
                void *params[]{&args, &resident};
                work.params.kernelParams = params;
                return consume(work);
            }
            else
            {
                void *params[]{&args, &resident, &operands};
                work.params.kernelParams = params;
                return consume(work);
            }
        }, splitOperands);
    }
#endif
};

PrefillIngressProgram PrefillIngressProgram::prepare(DeviceId device, const PrefillIngressBinding &inv,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    if (!inv.rows.countOwner())
        throw std::invalid_argument("DeepSeek-V4 ordinary prefill ingress requires its original chunk count");
    return seal(device, inv, workspaceGeneration, reserve, nullptr);
}

PrefillIngressProgram PrefillIngressProgram::prepareExactProjections(DeviceId device, const DecodeIngressBinding &inv,
    std::uint64_t workspaceGeneration, const std::optional<DSparkHCTape> &priorTape)
{
    if (inv.read.extent.rows <= 0 || inv.read.extent.liveRows || (priorTape && !inv.priorFFN))
        throw std::invalid_argument("DeepSeek-V4 verifier projections require a positive exact child extent");
    // Do not bind durable publication operands to a verifier executable.
    return seal(device, {.rows = DeviceRowRange::fullyActive(inv.read.extent.rows), .operators = inv,
        .priorFFN = inv.priorFFN, .priorTape = priorTape},
        workspaceGeneration, NativeCoResidencyReservation::none(), nullptr);
}

PrefillIngressProgram PrefillIngressProgram::prepareDraft(DeviceId device, const DecodeIngressBinding &inv,
    const GroupedProjectionArgs &mixer, std::uint64_t workspaceGeneration)
{
    if (inv.read.extent.liveRows || inv.compressor || inv.indexer || inv.priorFFN)
        throw std::invalid_argument("DeepSeek-V4 draft ingress requires its original fixed block without compact-state owners");
    return seal(device, {.rows = DeviceRowRange::fullyActive(inv.read.extent.rows), .operators = inv}, workspaceGeneration,
        NativeCoResidencyReservation::none(), &mixer);
}

PrefillIngressProgram PrefillIngressProgram::seal(DeviceId device, const PrefillIngressBinding &inv,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve, const GroupedProjectionArgs *draftMixer)
{
    const auto rows = static_cast<unsigned>(inv.rows.physicalRows());
    const auto &b = inv.operators;
    const auto extent = inv.rows.captureIdentity();
    const auto same = [&](RowExtent r) { return r.rows == static_cast<int>(rows) && r.liveRows == extent.count; };
    const auto head = [&](const HeadNormRopeArgs &a, const DecodeProjectionOutput &p) {
        return same(a.extent) && a.data == p.output && a.data && a.heads > 0 && a.headDim > 0 &&
            static_cast<std::int64_t>(a.heads) * a.headDim == p.columns && a.rope.ropeDim >= 0 &&
            a.rope.ropeDim <= a.headDim && a.rope.ropeDim % 2 == 0 && (!a.rope.ropeDim || a.positions) &&
            (a.headDim <= kMaxHeadDim || (!a.rope.ropeDim && a.quant == ActivationQuant::None));
    };
    if (!device.is_cuda() || !rows || (draftMixer && extent.count) ||
        (!extent.count && (inv.compressedAttention || inv.compressedIndexer || (inv.priorFFN &&
            (draftMixer || inv.priorFFN->routed || inv.priorFFN->cohort.present())))) ||
        (inv.priorTape && (inv.bf16Trunk || !inv.priorFFN)) ||
        extent.first_physical_row != 0 || extent.repeats_per_row != 1 ||
        extent.count_capacity != static_cast<int>(rows) || !same(b.read.extent) || b.read.head || !b.read.trunk ||
        !b.read.output || !b.read.post || !b.read.comb || !b.read.gain || !b.read.scale || !b.read.base ||
        b.read.hc <= 0 || b.read.hc > 4 || b.read.hidden <= 0 || b.read.mixes != b.mixes.output ||
        b.mixes.columns != (2 + b.read.hc) * b.read.hc || !head(b.queryBottleneck, b.queryA) ||
        !head(b.queryFinish, b.queryB) || !head(b.rawFinish, b.rawKV) ||
        b.queryBottleneck.heads != 1 || b.rawFinish.heads != 1 ||
        (b.indexer && (!b.compressor || !head(b.indexer->queryFinish, b.indexer->query))))
        throw std::invalid_argument("DeepSeek-V4 prefill ingress requires its original exact eligible prefix and operator roles");
    if (extent.count && !counted_query::admits(b.queryFinish))
        throw std::invalid_argument("DeepSeek-V4 counted prefill query requires the original FP32 RMS/RoPE role");
    const bool direct = inv.indexerArithmetic == IndexerArithmetic::HopperDirectQuery;
    if (extent.count && b.indexer && (!counted_index_query::admits(b.indexer->queryFinish) ||
        direct != (b.indexer->queryFinish.quant == ActivationQuant::HadamardE4M3)))
        throw std::invalid_argument("DeepSeek-V4 counted prefill index query requires matching quantization");
    if (inv.indexerArithmetic != IndexerArithmetic::Exact &&
        (!extent.count || !b.indexer || b.indexer->queryFinish.headDim != 128 ||
            b.indexer->queryFinish.heads != 64 || inv.indexerArithmetic != IndexerArithmetic::HopperDirectQuery))
        throw std::invalid_argument("DeepSeek-V4 FP8 index query requires counted 64x128 heads and a matching scorer");
    PrefillIngressArgs a{.rows = inv.rows,
        .mix = {.input = b.read.trunk, .reduction = static_cast<unsigned>(b.read.hc * b.read.hidden)}, .read = b.read,
        .normalized = {.input = b.read.output, .reduction = static_cast<unsigned>(b.read.hidden)},
        .bottleneck = b.queryBottleneck, .rawFinish = b.rawFinish,
        .query = {.input = b.queryA.output, .reduction = static_cast<unsigned>(b.queryA.columns)},
        .queryFinish = b.queryFinish,
        // A standalone head operation defaults to one head. The absent
        // indexer is zero work, not a head with an unbound activation pointer.
        .indexFinish = {.heads = 0},
        .queryOwner = extent.count ? QueryFinishOwner::CountedWarp : QueryFinishOwner::FixedCTA,
        .indexerArithmetic = inv.indexerArithmetic,
        .fusedSparseQuery = inv.fusedSparseQuery,
        .bf16Trunk = inv.bf16Trunk};
    const auto bind = [&](auto &target, const DecodeProjectionOutput &p) {
        wave::bindResidentProjection(target, device, p.weights, p.output, p.columns, rows);
    };
    if (draftMixer)
    {
        const auto &m = *draftMixer;
        if (!same(m.extent) || !m.weight || m.groups != 1 || m.rank != b.mixes.columns ||
            m.groupWidth != b.read.hc * b.read.hidden || m.input != b.read.trunk || m.output != b.read.mixes ||
            (m.format != WeightFormat::Q8_0 && m.format != WeightFormat::BF16 && m.format != WeightFormat::FP32) ||
            (m.format == WeightFormat::Q8_0 && m.groupWidth % 32))
            throw std::invalid_argument("DeepSeek-V4 fixed draft ingress lost its exact original HC mixer");
    }
    else bind(a.mix, b.mixes);
    const auto bindNormalized = [&](NormalizedRole role, const DecodeProjectionOutput &p) {
        if (a.normalized.count != static_cast<unsigned>(role))
            throw std::invalid_argument("DeepSeek-V4 normalized prefill projection is out of role order");
        bind(a.normalized, p);
    };
    bindNormalized(NormalizedRole::QueryA, b.queryA);
    bindNormalized(NormalizedRole::RawKV, b.rawKV);
    bind(a.query, b.queryB);
    if (b.compressor)
    {
        bindNormalized(NormalizedRole::CompressorKV, b.compressor->kv);
        bindNormalized(NormalizedRole::CompressorGate, b.compressor->score);
    }
    if (b.indexer)
    {
        bindNormalized(NormalizedRole::IndexKV, b.indexer->compressor.kv);
        bindNormalized(NormalizedRole::IndexGate, b.indexer->compressor.score);
        bindNormalized(NormalizedRole::IndexWeight, b.indexer->weights);
        bind(a.query, b.indexer->query);
        a.indexFinish = b.indexer->queryFinish;
    }
    std::optional<HopperIngressPlan> splitPlan;
    if (extent.count)
    {
        const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
        if (deepSeekV4SplitIngressSelected(inv.queryArithmetic, hardware.sm_major, hardware.sm_minor))
        {
            using Encoding = wave::ResidentProjectionEncoding;
            using Role = HopperIngressRole;
            const auto planned = [](Encoding e) {
                switch (e)
                {
                case Encoding::BF16: return HopperIngressWeight::BF16;
                case Encoding::F32: return HopperIngressWeight::FP32;
                case Encoding::F16: return HopperIngressWeight::FP16;
                case Encoding::Packed: return HopperIngressWeight::Packed;
                default: return HopperIngressWeight::Unsupported;
                }
            };
            HopperIngressPlan::Formats formats{};
            const auto add = [&](Role role, const auto &p) { formats[static_cast<std::size_t>(role)] = planned(p.kind); };
            constexpr std::array normalized{Role::MainQueryA,Role::RawKV,Role::CompressorKV,Role::CompressorGate,
                Role::IndexerKV,Role::IndexerGate,Role::IndexerWeight};
            add(Role::HCMixer,a.mix.projections[0]);
            for (unsigned i=0u;i<a.normalized.count;++i) add(normalized.at(i),a.normalized.projections[i]);
            add(Role::MainQueryB,a.query.projections[0]);
            if (a.query.count==2u) add(Role::IndexerQueryB,a.query.projections[1]);
            splitPlan.emplace(HopperIngressPlan::resolve(formats));
            a.member = splitPlan->kernel() == HopperIngressKernel::HotBF16
                ? IngressMember::HopperBF16 : IngressMember::HopperGeneral;
        }
        a.query.fixedKDouble = deepSeekV4QueryFixedKSelected(inv.queryArithmetic, hardware.sm_major, hardware.sm_minor);
        if (a.member == IngressMember::Original && !inv.splitPlanes.empty())
            throw std::invalid_argument("DeepSeek-V4 ingress split bank belongs only to the Hopper dense TP family");
    }
    const auto bindState = [&](const std::optional<IngressCompactStateBinding> &state,
        const DecodeCompressorInputs *original, CompressedStream kind)
    {
        if (!state) return IngressCompactStateBinding{};
        const auto &p = state->pool;
        const auto &g = p.geometry;
        const bool format = kind == CompressedStream::Indexer
            ? g.ratio == 4 && PackedIndexerKeyFormat{g.headDim, g.indexerStorage}.valid() &&
                direct == (g.indexerStorage == IndexerStorage::HopperE4M3)
            : (g.ratio == 4 || g.ratio == 128) && g.ropeDim == p.rope.ropeDim &&
                PackedKVEntryFormat{g.headDim, g.ropeDim}.valid();
        if (!original || !same(p.extent) || !p.positions || p.positions != b.rawFinish.positions ||
            p.kv != original->kv.output || p.score != original->score.output || !p.ape || !p.gain || !p.pool ||
            !state->stateKV || !state->stateScore || state->stateKV == state->stateScore ||
            p.stateKV != state->stateKV || p.stateScore != state->stateScore || g.stream != kind ||
            g.headDim <= 0 || g.headDim > kMaxHeadDim || g.poolRows <= 0 || !format ||
            g.projectionWidth() != original->kv.columns || g.projectionWidth() != original->score.columns)
            throw std::invalid_argument("DeepSeek-V4 prefill ingress compact state has foreign original operands");
        return *state;
    };
    a.compressedAttention = bindState(inv.compressedAttention, b.compressor ? &*b.compressor : nullptr,
        CompressedStream::Attention);
    if (direct && !inv.compressedIndexer)
        throw std::invalid_argument("DeepSeek-V4 E4M3 ingress requires its paired persistent compressor");
    a.compressedIndexer = bindState(inv.compressedIndexer, b.indexer ? &b.indexer->compressor : nullptr,
        CompressedStream::Indexer);
    const auto packWidth = std::max({a.mix.packs ? a.mix.reduction : 0u,
        a.normalized.packs ? a.normalized.reduction : 0u, a.query.packs ? a.query.reduction : 0u});
    const auto packElements = static_cast<std::uint64_t>(rows) * packWidth;
    wave::ResidentDenseK32Bank hcK32{};
    if (a.member == IngressMember::HopperGeneral && packWidth)
    {
        if (!b.codes.empty() || !b.scales.empty())
            throw std::invalid_argument("DeepSeek-V4 packed Hopper ingress requires its original split-bank overlay");
        const auto ws = splitPlan->workspace(rows,a.mix.reduction,a.normalized.reduction,
            a.query.reduction,a.mix.projections[0].columns);
        if (!inv.splitPlanes.data() || inv.splitPlanes.size_bytes() < ws.split.bytes() ||
            reinterpret_cast<std::uintptr_t>(inv.splitPlanes.data()) % kIngressSplitAlignment)
            throw std::invalid_argument("DeepSeek-V4 packed Hopper Q lacks its exact aligned split-bank owner");
        auto *base = reinterpret_cast<std::byte *>(inv.splitPlanes.data());
        const auto at = [&](const PrefillIngressK32Overlay &overlay) -> wave::ResidentDenseK32Bank {
            return {reinterpret_cast<std::int8_t *>(base + overlay.codesOffset),
                reinterpret_cast<float *>(base + overlay.scaleOffset)};
        };
        if (ws.hcK32) hcK32 = at(*ws.hcK32);
        if (ws.laterK32) a.bank = at(*ws.laterK32);
    }
    else
    {
        if (packElements > std::numeric_limits<int>::max() || (packElements && (!b.codes.data() || !b.scales.data() ||
            reinterpret_cast<std::uintptr_t>(b.codes.data()) % 16u || b.codes.size() < packElements ||
            b.scales.size() < packElements / 32u)))
            throw std::invalid_argument("DeepSeek-V4 prefill ingress has no admitted K32 arena bank for the active projection waves");
        a.bank = {b.codes.data(), b.scales.data()};
    }
    if (inv.priorFFN)
    {
        const auto &h = inv.priorFFN->write;
        if (!same(h.extent) || h.hc != b.read.hc || h.hidden != b.read.hidden || !inv.priorFFN->validSources() ||
            (inv.bf16Trunk && (inv.priorFFN->routed || inv.priorFFN->cohort.present())) || !h.post || !h.comb ||
            !h.trunk || h.trunk != h.output || h.output != b.read.trunk)
            throw std::invalid_argument("DeepSeek-V4 ingress cannot consume a foreign reduced FFN publication");
        a.priorFFN = *inv.priorFFN;
        if (inv.priorTape) a.priorTape = sealDSparkHCTape(h, *inv.priorTape);
    }
    auto *entry = draftMixer ? reinterpret_cast<const void *>(draftAttentionIngressKernel) :
        reinterpret_cast<const void *>(prefillAttentionIngressKernel);
    unsigned shared = 0;
    Impl::SplitOperands maps;
    if (a.member != IngressMember::Original)
    {
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
        auto base = bindHopperIngressMaps(a, inv.splitPlanes, inv.queryWeights);
        if (a.member == IngressMember::HopperGeneral)
        {
            const auto requiresIQ = [](const auto &roleWave) {
                return std::any_of(roleWave.projections, roleWave.projections + roleWave.count, [](const auto &p) {
                    return p.kind == wave::ResidentProjectionEncoding::Packed &&
                        nativeCodebookUsesSourceIQGrids(p.packed.weights.codebook_id);
                });
            };
            NativeEmbeddingIQTables iq{};
            if ((requiresIQ(a.mix) || requiresIQ(a.normalized) || requiresIQ(a.query)) && !prepareNativeIQGridViewCUDA(device.ordinal, iq))
                throw std::invalid_argument("DeepSeek-V4 Hopper general ingress could not borrow the device's prepared IQ grids");
            maps.emplace<HopperGeneralIngressOperands>(HopperGeneralIngressOperands{std::move(base), {iq}, hcK32});
        }
        else maps.emplace<HopperIngressMaps>(std::move(base));
        shared = a.member == IngressMember::HopperGeneral ? kHopperGeneralIngressDynamicShared : kHopperIngressDynamicShared;
        entry = hopperIngressEntry(a);
#else
        static_assert(!kDeepSeekV4HopperSplitCompiled);
        LLAMINAR_UNREACHABLE("Uncompiled Hopper split ingress was selected");
#endif
    }
    auto admission = Native::prepare(device, entry, cuda_detail::kThreads, shared, workspaceGeneration,
        NativeResidentLaunchPolicy::Cooperative, reserve);
    // The TMA ring and HC/head/compressor overlays are CTA-private. The
    // original live work waves and carry barriers are independent of grid width.
    const auto &resources = admission.resources();
    if (a.member == IngressMember::HopperBF16 && resources.blocks_per_processor != 2u)
        throw std::logic_error("DeepSeek-V4 Hopper BF16 ingress requires two resident cooperative CTAs per SM");
    if (a.member == IngressMember::HopperGeneral &&
        (resources.registers_per_thread > 255u || resources.private_bytes != 0u))
        throw std::logic_error("DeepSeek-V4 Hopper general ingress exceeded its register/private-memory budget");
    return PrefillIngressProgram(std::make_shared<const Impl>(Impl{a, admission,
        draftMixer ? std::optional{*draftMixer} : std::nullopt, std::move(maps)}));
}

void PrefillIngressProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
#if CUDART_VERSION >= 13000
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread || !impl_ ||
        workspaceGeneration != impl_->native.generation())
        throw std::invalid_argument("DeepSeek-V4 prefill ingress requires its exact prepared stream and generation");
    auto arguments = impl_->arguments;
    auto resident = impl_->residentGrid();
    if (impl_->draftMixer)
    {
        auto mixer = *impl_->draftMixer;
        void *args[]{&arguments, &mixer, &resident};
        Native::launch(impl_->native, args, draftIngressGrid(arguments, mixer, resident), stream, workspaceGeneration);
        return;
    }
    if (!arguments.rows.countOwner())
    {
        // The enclosing verifier switch owns the width. There is no mutable
        // count to read or grid-selection node to record inside this child.
        void *args[]{&arguments, &resident};
        Native::launch(impl_->native, args, prefillIngressGrid(arguments, arguments.rows.physicalRows(), resident),
            stream, workspaceGeneration);
        return;
    }
    cudaGraphDeviceNode_t handle{};
    void *controlArgs[]{&handle, &arguments, &resident};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(selectPrefillIngressGrid);
    control.gridDim = control.blockDim = dim3(1u);
    control.kernelParams = controlArgs;
    const auto status = impl_->withWork([&](const CUDACapturedKernelWork &work) {
        return appendCUDADeferredKernelLaunch(native, control, 3u, work.params, work.grid);
    });
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 prefill ingress native recording: ") + cudaGetErrorString(status));
#else
    (void)stream; (void)workspaceGeneration;
    throw std::runtime_error("DeepSeek-V4 counted prefill requires CUDA 13 graph work nodes");
#endif
}
} // namespace llaminar2::deepseek4::cuda

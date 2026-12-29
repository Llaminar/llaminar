/**
 * @file CUDADeepSeekV4DraftPostAttention.inc
 * @brief Retained exact-width output, static experts and final HC publication for a DSpark draft block.
 *
 * Include after the original packed post binder: both use the same prepared
 * projection, distributed expert tiles and ordered route/HC arithmetic. Only
 * ownership differs: the draft has no runtime placement or demand publisher.
 */
#include "CUDADeepSeekV4OrderedLocalRouted.cuh"
#include "kernels/cuda/moe/CUDAMoEBatchInvariantPolicy.h"
#include "kernels/cuda/moe/CUDAOriginalBF16RouterLogits.cuh"
#include "kernels/cuda/moe/CUDAStaticExpertRouteGrouping.cuh"

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace post = post_attention;
    namespace moe = ::llaminar2::cuda::moe;
    using DraftBoundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    struct NativeDraftPost
    {
        post::PrefillOutputTiles attention;
        GroupedProjectionArgs mix;
        HCReadArgs read;
        post::ScoredPostAttentionRoutes routes;
        const __nv_bfloat16 *routerBf16;
        const float *routerFp32;
        moe::StaticExpertRoutePlanes plan;
        post::NativeGroupedPostExperts routed;
        post::NativeDenseSharedPrefill shared;
        post::PreweightedFFNCommit commit;
        PeerPushBinding routedSum;
        std::int8_t *hiddenCodes;
        float *hiddenScales;
        unsigned rows;
    };

    /** @brief Coalesced FP32 router tiles, maintaining the original increasing-K FMA accumulator. */
    struct DraftFP32RouterScratch { float hidden[16][8]; float gate[16][32]; };
    union DraftPostScratch
    {
        post::NativePostAttentionScratch<1024,16> layer;
        moe::ResidentExpertDecodeScratch ordered;
        DraftFP32RouterScratch fp32Router;
        float bf16Router[moe::kBF16RouterRowTile][32];
        device_integer_scan::Scratch<cuda_detail::kThreads> grouping;
    };

    /** @brief Original draft BF16 geometry, independent of the counted prefill router. */
    __device__ __host__ unsigned bf16DraftRouterTiles(unsigned rows, unsigned experts)
    { return post::groupedTilesFor(rows, moe::kBF16RouterRowTile) * experts; }

    /** @brief Physical resident work for the original FP32 router dots; no empty output tiles. */
    __device__ __host__ unsigned fp32RouterTiles(unsigned rows, unsigned experts)
    { return post::groupedTilesFor(rows, 8u) * post::groupedTilesFor(experts, 32u); }

    /** @brief Materialize the precise same FP32 logits as the original tiled prefill router. */
    __device__ __forceinline__ void publishDraftFP32Router(const NativeDraftPost &a, DraftFP32RouterScratch &scratch,
        cooperative_groups::grid_group grid)
    {
        const auto experts = static_cast<unsigned>(a.plan.experts);
        const auto width = static_cast<unsigned>(a.read.hidden);
        const auto expertTiles = post::groupedTilesFor(experts, 32u);
        const auto work = fp32RouterTiles(a.rows, experts);
        const auto tid = threadIdx.x;
        for (auto block = blockIdx.x; block < work; block += gridDim.x)
        {
            const auto firstRow = (block / expertTiles) * 8u;
            const auto firstExpert = (block % expertTiles) * 32u;
            const auto row = firstRow + tid / 32u;
            const auto expert = firstExpert + tid % 32u;
            float value = 0.f;
            for (auto firstK = 0u; firstK < width; firstK += 16u)
            {
                if (tid < 8u * 16u)
                {
                    const auto srcRow = firstRow + tid / 16u;
                    scratch.hidden[tid % 16u][tid / 16u] = srcRow < a.rows
                        ? a.read.output[std::size_t(srcRow) * width + firstK + tid % 16u] : 0.f;
                }
                for (auto part = tid; part < 32u * 16u; part += blockDim.x)
                {
                    const auto srcExpert = firstExpert + part / 16u;
                    scratch.gate[part % 16u][part / 16u] = srcExpert < experts
                        ? a.routerFp32[std::size_t(srcExpert) * width + firstK + part % 16u] : 0.f;
                }
                __syncthreads();
                if (row < a.rows && expert < experts)
#pragma unroll
                    for (int k = 0; k < 16; ++k)
                        value = __fmaf_rn(scratch.hidden[k][tid / 32u], scratch.gate[k][tid % 32u], value);
                __syncthreads();
            }
            if (row < a.rows && expert < experts) a.routes.logits[std::size_t(row) * experts + expert] = value;
            __syncthreads();
        }
        grid.sync();
    }

    /** @brief Largest known live work phase; resident CTAs never size from slot capacity. */
    template<bool Imma>
    __device__ __host__ unsigned draftPostGrid(const NativeDraftPost &a, unsigned resident)
    {
        const auto output = post::prefillOutputWork(a.attention, a.rows);
        const auto mix = cuda_detail::mixerWarpBlocks(a.mix, a.rows);
        const auto router = a.routerFp32 ? fp32RouterTiles(a.rows, a.plan.experts) : bf16DraftRouterTiles(a.rows, static_cast<unsigned>(a.plan.experts));
        auto work = output > mix ? output : mix;
        if (router > work) work = router;
        const auto gateUp = post::wave::residentProjectionWavePeak(a.shared.gateUp, a.rows);
        const auto sharedDown = post::wave::residentProjectionWavePeak(a.shared.down, a.rows);
        if (gateUp > work) work = gateUp;
        if (sharedDown > work) work = sharedDown;
        if constexpr (!Imma)
        {
            const auto width = a.routed.down.columns > a.routed.gateUp.columns ? a.routed.down.columns : a.routed.gateUp.columns;
            const auto expert = a.rows * a.plan.topK * (static_cast<unsigned>(width) / moe::kResidentExpertDecodeColumns);
            if (expert > work) work = expert;
        }
        return work < resident ? work : resident;
    }

    /** @brief Original draft post layer, including the two authored grouped arithmetic families. */
    template<bool Imma, post::tiles::ResidentBK64TileDomain Domain>
    __global__ __launch_bounds__(cuda_detail::kThreads) void nativeDraftPostKernel(
        const __grid_constant__ NativeDraftPost a, unsigned resident)
    {
        __shared__ DraftPostScratch scratch;
        if (gridDim.x != draftPostGrid<Imma>(a, resident)) __trap();
        const auto grid = cooperative_groups::this_grid();
        post::publishPrefillAttentionOutput<Domain>(a.attention, a.rows, scratch.layer.prefix.attention, grid);
        cuda_detail::publishMixerWarps(a.mix, a.rows);
        grid.sync();
        for (auto row = blockIdx.x; row < a.rows; row += gridDim.x)
        {
            cuda_detail::executeHCReadRow(a.read, static_cast<int>(row), scratch.layer.prefix.ffnRead);
            __syncthreads();
        }
        grid.sync();
        if (a.routerFp32)
            publishDraftFP32Router(a, scratch.fp32Router, grid);
        else
        {
            const auto experts = static_cast<unsigned>(a.plan.experts);
            const auto width = static_cast<unsigned>(a.read.hidden);
            const auto work = bf16DraftRouterTiles(a.rows, experts);
            for (auto cell = blockIdx.x; cell < work; cell += gridDim.x)
            {
                const auto row = (cell / experts) * post::routing::kBF16RouterRowTile, expert = cell % experts;
                const auto live = min(a.rows - row, post::routing::kBF16RouterRowTile);
                post::routing::publishOriginalBF16RouterLogitTile(a.read.output + std::size_t(row) * width,
                    a.routerBf16 + std::size_t(expert) * width,
                    a.routes.logits + std::size_t(row) * experts + expert, static_cast<int>(width), experts, live,
                    scratch.bf16Router);
                __syncthreads();
            }
            grid.sync();
        }
        post::publishScoredPostAttentionRoutes(a.routes, a.rows, scratch.layer.prefix.routing, grid);
        moe::publishStaticExpertGroups<cuda_detail::kThreads>(a.plan, a.rows, scratch.grouping, grid);
        post::packResidentExpertHidden(a.read.output, a.hiddenCodes, a.hiddenScales, a.rows,
            static_cast<unsigned>(a.read.hidden), a.plan.originalToGrouped, a.plan.topK, true);
        grid.sync();
        if constexpr (Imma)
            post::publishNativeGroupedPostExperts(a.routed, scratch.layer.experts, grid);
        else
            post::publishOrderedLocalRouted(a.routed, {a.plan.ids, a.plan.groupedSlots, a.plan.originalToGrouped,
                a.plan.experts, a.plan.topK}, a.rows, scratch.ordered, grid);
        post::publishDenseSharedPrefill<Domain>(a.shared, a.rows, scratch.layer.shared, grid);
        if (a.routedSum.endpoints)
        {
            namespace inlined = ::llaminar2::cuda::inline_rank_sum;
            const auto width = static_cast<std::size_t>(a.commit.trunk.hidden);
            const auto routeCapacity = static_cast<std::size_t>(a.rows) * a.commit.topK;
            const auto total = a.rows * width;
            const auto stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
            const auto tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            for (auto i = tid; i < total; i += stride)
            {
                const auto row = i / width, column = i % width;
                const auto *const route = a.plan.originalToGrouped + row * a.commit.topK;
                float routed = 0.0f;
                for (int k = 0; k < a.commit.topK; ++k)
                {
                    const int slot = route[k];
                    if (slot < -1 || (slot >= 0 && static_cast<std::size_t>(slot) >= routeCapacity)) __trap();
                    routed = device_fp32_contract::add(routed,
                        slot < 0 ? 0.0f : a.routed.down.output[static_cast<std::size_t>(slot) * width + column]);
                }
                a.commit.routed[i] = routed;
            }
            grid.sync();
            const auto channelOf = [&](std::size_t row) {
                auto ch = a.routedSum;
                ch.endpoints += row * static_cast<std::size_t>(ch.layout.participants);
                ch.channels = 1;
                return ch;
            };
            for (auto i = tid; i < total; i += stride)
            {
                const auto row = i / width;
                const auto column = static_cast<unsigned>(i % width);
                const auto ch = channelOf(row);
                inlined::send(ch, column, a.commit.routed[i], inlined::epochOf(ch, column));
            }
            grid.sync();
            for (auto i = tid; i < total; i += stride)
            {
                const auto row = i / width;
                const auto column = static_cast<unsigned>(i % width);
                const auto ch = channelOf(row);
                const float summed = inlined::receive(ch, column, a.commit.routed[i], inlined::epochOf(ch, column));
                post::commitFoldedFFNColumn<false>(a.commit, row, column, i, summed);
            }
            grid.sync();
            if (!blockIdx.x)
                for (unsigned row = 0; row < a.rows; ++row)
                    inlined::retire(channelOf(row), static_cast<unsigned>(width));
        }
        else
            post::commitCompactLocalFFN<false>(a.commit, a.plan.originalToGrouped, a.routed.down.output, a.rows, grid);
    }
}

/** @brief Fully validated original launch image and loaded exact residency bound. */
struct PackedDraftPostAttentionProgram::Impl
{
    NativeDraftPost args;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
};

PackedDraftPostAttentionProgram PackedDraftPostAttentionProgram::prepare(DeviceId device,
    const PackedDraftPostAttentionBinding &b, std::uint64_t workspaceGeneration)
{
    const int rows = b.rows, width = b.ffnRead.hidden, experts = b.router.experts, topK = b.router.topK;
    const auto fixed = [&](RowExtent e) { return e.rows == rows && !e.liveRows; };
    // A block drafter runs all its rows at once; learned NextN runs one row per proposal.
    if (!device.is_cuda() || rows <= 0 || width <= 0 || width % 32 || b.ffnRead.hc <= 0 || b.ffnRead.hc > 4 ||
        width > std::numeric_limits<int>::max() / b.ffnRead.hc || experts <= 0 || experts > 1024 || topK <= 0 ||
        topK > experts || topK > 16 || rows > std::numeric_limits<int>::max() / experts ||
        rows > static_cast<int>(moe_grouped_directory::kMaximumRows) / topK || !b.router.selectionBias ||
        !std::isfinite(b.router.routeScale) || b.router.routeScale <= 0.f ||
        !fixed(b.ffnRead.extent) || !fixed(b.terminal.extent) || b.ffnRead.head || !b.ffnRead.trunk || !b.ffnRead.output ||
        !b.ffnRead.post || !b.ffnRead.comb || !b.ffnRead.mixes || !b.ffnRead.scale || !b.ffnRead.base || !b.ffnRead.gain || b.ffnMix.output != b.ffnRead.mixes ||
        !fixed(b.ffnMix.extent) || b.ffnMix.groups != 1 || b.ffnMix.format != WeightFormat::FP32 ||
        !b.ffnMix.weight || b.ffnMix.input != b.ffnRead.trunk || b.ffnMix.groupWidth != b.ffnRead.hc * width ||
        b.ffnMix.rank != (2 + b.ffnRead.hc) * b.ffnRead.hc || b.ffnRead.trunk != b.attention.trunk.output ||
        b.terminal.trunk != b.ffnRead.trunk || !b.terminal.output || b.terminal.block != b.combined.data() ||
        b.terminal.hc != b.ffnRead.hc || b.terminal.hidden != width ||
        b.terminal.post != b.ffnRead.post || b.terminal.comb != b.ffnRead.comb)
        throw std::invalid_argument("DeepSeek-V4 resident draft post needs the complete exact original local layer cut");
    const auto s = rows * topK;
    const auto hidden = static_cast<std::size_t>(rows) * width;
    requirePostSpan(b.router.logits, static_cast<std::size_t>(rows) * experts, "static router logits");
    requirePostSpan(b.router.ids, s, "static router IDs");
    requirePostSpan(b.router.weights, s, "static router weights");
    requirePostSpan(b.routed.gate, experts, "static gate descriptor");
    requirePostSpan(b.routed.up, experts, "static up descriptor");
    requirePostSpan(b.routed.down, experts, "static down descriptor");
    requirePostSpan(b.routed.expertCounts, experts, "static expert counts");
    requirePostSpan(b.routed.expertOffsets, experts, "static expert offsets");
    requirePostSpan(b.routed.groupedRoutes, s, "static original route slots");
    requirePostSpan(b.routed.originalToGrouped, s, "static inverse routes");
    requirePostSpan(b.routed.groupedWeights, s, "static grouped weights");
    requirePostSpan(b.routed.routed, hidden, "static routed result");
    requirePostSpan(b.combined, hidden, "original combined result");
    requirePostSpan(b.expertHiddenCodes, hidden, "static expert hidden codes");
    requirePostSpan(b.expertHiddenScales, hidden / 32u, "static expert hidden scales");
    if (b.routed.projection.intermediate <= 0 || b.routed.projection.intermediate % 32 ||
        b.routed.projection.gateUpParts != MoEProjectionNumericalContract::ordered_k_partitions ||
        b.routed.projection.downParts != MoEProjectionNumericalContract::ordered_k_partitions ||
        reinterpret_cast<std::uintptr_t>(b.expertHiddenCodes.data()) % 16u)
        throw std::invalid_argument("DeepSeek-V4 resident draft lost its original ordered projection or aligned K32 storage");

    const auto routerElements = static_cast<std::size_t>(width) * experts;
    const float *routerFp32 = nullptr;
    const __nv_bfloat16 *routerBf16 = nullptr;
    if (const auto *fp32 = std::get_if<std::span<const float>>(&b.router.gate))
    {
        requirePostSpan(*fp32, routerElements, "static FP32 router gate");
        routerFp32 = fp32->data();
    }
    else
    {
        const auto table = std::get<std::span<const std::uint16_t>>(b.router.gate);
        requirePostSpan(table, routerElements, "static BF16 router gate");
        routerBf16 = reinterpret_cast<const __nv_bfloat16 *>(table.data());
    }
    const auto attention = post::preparePrefillOutputTiles(device, DeviceRowRange::fullyActive(rows), b.attention);
    const post::ScoredPostAttentionRoutes routes{{experts, topK, b.router.selectionBias, nullptr, 0, nullptr, nullptr, 0, 0},
        b.router.routeScale, b.router.logits.data(), b.router.ids.data(), b.router.weights.data()};
    const bool imma = CUDAMoEBatchInvariantPolicy::groupedProjectionEngine(rows) ==
        CUDAMoEBatchInvariantPolicy::GroupedProjectionEngine::TensorCoreImmaPrefill;
    const auto routed = bindPackedExperts(b.routed.projection, b.routed.expertCounts.data(), b.routed.expertOffsets.data(),
        MoEGroupedSourceRows::routeIndices(b.routed.groupedRoutes.data(), rows, topK), b.routed.gate.data(), b.routed.up.data(),
        b.routed.down.data(), b.routed.groupedWeights.data(), b.expertHiddenCodes.data(), b.expertHiddenScales.data(),
        s, experts, width);
    const auto shared = bindDenseSharedPrefill(device, b.shared, rows, width, b.ffnRead.output,
        b.combined.data(), b.routed.routed.data(), false); // the fixed draft keeps the original FP32 chain
    if (b.routedSum.endpoints && (b.routedSum.layout.participants != 2 || b.routedSum.channels < static_cast<unsigned>(rows)))
        throw std::invalid_argument("DeepSeek-V4 resident draft post peer sum requires 2 participants and one channel per row");
    const NativeDraftPost args{attention, b.ffnMix, b.ffnRead, routes, routerBf16, routerFp32,
        {b.router.ids.data(), b.router.weights.data(), b.routed.expertCounts.data(), b.routed.expertOffsets.data(),
            b.routed.originalToGrouped.data(), b.routed.groupedRoutes.data(), b.routed.groupedWeights.data(), experts, topK},
        routed, shared, {nullptr, topK, b.routed.routed.data(), b.shared.down.output, b.combined.data(), b.terminal},
        b.routedSum, b.expertHiddenCodes.data(), b.expertHiddenScales.data(), static_cast<unsigned>(rows)};
    using Domain = post::tiles::ResidentBK64TileDomain;
    const bool onlyQ8 = post::wave::waveUsesOnlyQ8PackedTiles(attention.projection.output) &&
        post::wave::waveUsesOnlyQ8PackedTiles(shared.gateUp) && post::wave::waveUsesOnlyQ8PackedTiles(shared.down);
    const auto entry = [&]<bool Imma>() -> const void * {
        return onlyQ8 ? reinterpret_cast<const void *>(nativeDraftPostKernel<Imma, Domain::Q8Only>)
                      : reinterpret_cast<const void *>(nativeDraftPostKernel<Imma, Domain::AllCodebooks>);
    };
    const auto *const function = imma ? entry.template operator()<true>() : entry.template operator()<false>();
    const auto native = DraftBoundary::prepare(device, function, cuda_detail::kThreads, 0u, workspaceGeneration);
    const auto blocks = imma ? draftPostGrid<true>(args, native.maximumGrid()) : draftPostGrid<false>(args, native.maximumGrid());
    return PackedDraftPostAttentionProgram(std::make_shared<const Impl>(Impl{args, native, blocks}));
}

void PackedDraftPostAttentionProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    if (!impl_) throw std::logic_error("DeepSeek-V4 draft post requires cold native admission");
    auto args = impl_->args;
    auto resident = impl_->native.maximumGrid();
    void *params[]{&args, &resident};
    DraftBoundary::launch(impl_->native, params, impl_->blocks, stream, workspaceGeneration);
}

std::uint64_t PackedDraftPostAttentionProgram::captureIdentity() const noexcept
{
    auto h = reinterpret_cast<std::uintptr_t>(impl_->native.function());
    const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(impl_->blocks);
    mix(impl_->native.maximumGrid());
    mix(impl_->native.threads());
    mix(impl_->native.generation());
    return h;
}
} // namespace llaminar2::deepseek4::cuda

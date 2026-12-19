/**
 * @file CUDADeepSeekV4PackedDecodePostAttention.inc
 * @brief Native resident exact-row post-attention kernel and its cold operand admission.
 *
 * Included after the original DeepSeek-V4 output tile program. This phase
 * reuses the exact M1 output projection, original FP32 router planes and
 * placement bank, and an independently serviced original CPU ticket when
 * declared. All joins occur within one cooperative CUDA compute launch.
 */
#include "CUDADeepSeekV4PackedDecodePostAttention.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
#include "CUDADeepSeekV4SharedFP8DecodeWave.cuh"
#endif
#include "CUDADeepSeekV4PackedDecodeExperts.cuh"
#include "CUDADeepSeekV4SharedFP8ExactWeight.cuh"
#include "CUDADeepSeekV4HostedPostAttention.cuh"
#include "CUDADeepSeekV4PostAttentionCommit.cuh"
#include "CUDADeepSeekV4PostAttentionRouting.cuh"
#include "kernels/cuda/moe/CUDAOriginalBF16RouterLogits.cuh"

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace pa = post_attention;
    namespace rank_experts = ::llaminar2::cuda::moe;

    struct PackedSharedDecodeOperands { shared_fp8::ExactWeight gate, up, down; };

    /** @brief Same CUDA row and other phase-owned banks for the whole cooperative launch. */
    struct PackedDecodePostArguments
    {
        DecodeOutputArgs output;
        native_projection::DecodeProjection mix;
        HCReadArgs read;
        std::int8_t *mixCodes;
        float *mixScales;
        const __nv_bfloat16 *routerGate;
        pa::ScoredPostAttentionRoutes routes;
        pa::PackedDecodeExperts experts;
        pa::FloatingDecodeRoutedRows routedFloating;
        pa::FloatingDecodeSharedExpert sharedFloating;
        PackedSharedDecodeOperands sharedFP8;
        pa::PreweightedFFNCommit terminal;
        pa::HostedTicketEndpoints ticket;
    };

    /** @brief CTA memory can be recycled only at a paired whole-grid producer/consumer frontier. */
    union PackedDecodePostScratch
    {
        DecodeOutputScratch output;
        native_projection::DecodeProjectionScratch mix;
        cuda_detail::HCReadScratch hc;
        float routerWarpSums[32];
        pa::ScoredPostAttentionScratch<1024, 16, kThreads> routing;
        pa::PackedDecodeScratch experts;
        pa::FloatingSharedGateScratch floatingSharedGate;
        pa::HostedTicketScratch<kThreads> ticket;
    };

    /** @brief Produce the exact original dense M1 FFN mix and normalized HC row before routing. */
    __device__ __forceinline__ void publishDecodeFFNRead(const PackedDecodePostArguments &a,
        PackedDecodePostScratch &scratch, cooperative_groups::grid_group grid)
    {
        if (a.mix.packed())
        {
            const auto lane = threadIdx.x & 31u;
            const auto first = (blockIdx.x * kThreads + threadIdx.x) >> 5u;
            for (auto k = first; k < a.mix.native.blocks_per_row; k += gridDim.x * (kThreads / 32u))
                native_projection::quantizeDenseK32Warp(a.read.trunk[k * 32u + lane],
                    a.mixCodes + k * 32u, a.mixScales + k, lane);
            grid.sync();
        }
        for (auto tile = blockIdx.x; tile < a.mix.tiles; tile += gridDim.x)
            native_projection::publishDecodeTile<true>(a.mix, a.read.trunk, a.mixCodes, a.mixScales, tile, scratch.mix);
        grid.sync();
        if (blockIdx.x == 0u)
            cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                cuda_detail::HCReadSchedule::GroupedCellSum>(a.read, 0, scratch.hc);
        grid.sync();
    }

    /** @brief Compute the single original BF16-scored router row, then release independent CPU work. */
    template<bool Hosted>
    __device__ __forceinline__ void publishDecodeRoutes(const PackedDecodePostArguments &a,
        PackedDecodePostScratch &scratch, cooperative_groups::grid_group grid)
    {
        const auto count = static_cast<unsigned>(a.routes.selection.experts);
        const auto width = static_cast<std::size_t>(a.read.hidden);
        for (auto expert = blockIdx.x; expert < count; expert += gridDim.x)
        {
            pa::routing::publishOriginalBF16RouterLogit(a.read.output, a.routerGate + expert * width,
                a.routes.logits + expert, a.read.hidden, scratch.routerWarpSums);
            __syncthreads();
        }
        grid.sync();
        pa::publishScoredPostAttentionRoutes<pa::routing::ScoredRouterRanking::WarpTournament>(
            a.routes, 1u, scratch.routing, grid);
        if (blockIdx.x == 0u) rank_experts::publishResidentDecodeRoutePlan(a.experts.routes);
        if constexpr (Hosted) pa::publishHostedTicket(a.ticket.outbound, scratch.ticket, grid);
        else grid.sync();
    }

    /** @brief One participant-local compute owner; CPU progress never waits for this kernel's completion. */
    template<Program Output, bool Hosted, bool FloatingRoutes,
        pa::AttentionHCProducer Producer = pa::AttentionHCProducer::LocalProjection, bool Mapped = false>
    __global__ __launch_bounds__(kThreads) void packedDecodePostAttentionKernel(
        const __grid_constant__ PackedDecodePostArguments a)
    {
        static_assert(!Mapped || (!Hosted && Producer == pa::AttentionHCProducer::Reduced));
        __shared__ PackedDecodePostScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        if constexpr (Producer == pa::AttentionHCProducer::LocalProjection)
        {
            publishDecodeAttentionOutput<Output>(a.output, scratch.output, grid);
            grid.sync();
        }
        else pa::publishResidentAttentionHC(a.output.hc, 1u, grid);
        publishDecodeFFNRead(a, scratch, grid);
        publishDecodeRoutes<Hosted>(a, scratch, grid);
#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
        if (a.sharedFloating.output)
        {
            // FP8 borrows the as-yet unwritten routed SwiGLU planes (4096 codes,
            // 32 scales). Its final grid join retires the last reads before
            // routed Gate/Up overwrites those planes. The routed input pack has
            // independent storage and is published by the same frontier.
            pa::packDecodeExpertHidden(a.experts);
            shared_fp8::publishDecodeWave({a.read.output, a.sharedFP8.gate.codes, a.sharedFP8.gate.scales,
                a.sharedFP8.down.codes, a.sharedFP8.down.scales,
                reinterpret_cast<unsigned char *>(a.experts.routed.codes), a.experts.routed.scales,
                a.sharedFloating.gateScratch, a.sharedFloating.upScratch, a.sharedFloating.output,
                a.sharedFloating.operandLimit}, grid);
        }
        static_assert(!Hosted && !FloatingRoutes);
        pa::publishPackedDecodeExperts<false, true, pa::DecodeHiddenPublication::SharedGateFrontier>(
            a.experts, a.terminal, scratch.experts, grid);
#else
        if constexpr (!Hosted && !Mapped && !FloatingRoutes)
        {
            if (a.sharedFloating.output)
            {
                // The shared Gate/Up frontier publishes the independent routed K32 pack.
                pa::packDecodeExpertHidden(a.experts);
                pa::publishFloatingDecodeShared(a.sharedFloating, a.read.output, scratch.floatingSharedGate, grid);
                pa::publishPackedDecodeExperts<false, true, pa::DecodeHiddenPublication::SharedGateFrontier>(
                    a.experts, a.terminal, scratch.experts, grid);
            }
            else
                pa::publishPackedDecodeExperts<false>(a.experts, a.terminal, scratch.experts, grid);
        }
        else
        {
            if (a.sharedFloating.output)
                pa::publishFloatingDecodeShared(a.sharedFloating, a.read.output, scratch.floatingSharedGate, grid);
            pa::publishPackedDecodeExperts<Hosted || Mapped, !FloatingRoutes>(a.experts, a.terminal, scratch.experts, grid);
        }
#endif
        if constexpr (FloatingRoutes)
            pa::publishFloatingDecodeRouted<Hosted || Mapped>(a.experts, a.routedFloating, a.terminal, grid);
        if constexpr (Hosted)
        {
            pa::materializeHostedTicket(a.ticket.inbound, scratch.ticket, grid);
            pa::commitPreweightedFFN(a.terminal, 1u, grid);
            pa::retireHostedTicket(a.ticket.inbound, grid);
        }
    }

#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
}
extern "C" const void *llaminarSharedFP8DecodeHopperEntry() noexcept
{
    return reinterpret_cast<const void *>(&packedDecodePostAttentionKernel<Program::F32, false, false,
        pa::AttentionHCProducer::Reduced>);
}
#else
    /** @brief Select original output arithmetic without introducing a second administrative launch. */
    template<bool Hosted, bool FloatingRoutes>
    const void *decodePostEntry(Program kind)
    {
        switch (kind)
        {
            case Program::Q8: return reinterpret_cast<const void *>(&packedDecodePostAttentionKernel<Program::Q8, Hosted, FloatingRoutes>);
            case Program::Native: return reinterpret_cast<const void *>(&packedDecodePostAttentionKernel<Program::Native, Hosted, FloatingRoutes>);
            case Program::F32: return reinterpret_cast<const void *>(&packedDecodePostAttentionKernel<Program::F32, Hosted, FloatingRoutes>);
            case Program::F16: return reinterpret_cast<const void *>(&packedDecodePostAttentionKernel<Program::F16, Hosted, FloatingRoutes>);
            case Program::BF16: return reinterpret_cast<const void *>(&packedDecodePostAttentionKernel<Program::BF16, Hosted, FloatingRoutes>);
        }
        throw std::invalid_argument("DeepSeek-V4 decode post-attention requires a known output encoding");
    }

    /** @brief Check exact reserved K32 spans and alignment, then bind original slot scratch. */
    pa::PackedDecodeExpertRows bindDecodeExpertRows(const PackedDecodeExpertWorkspace &w, int slots)
    {
        if (w.intermediate <= 0 || w.intermediate % 32 || slots <= 0)
            throw std::invalid_argument("DeepSeek-V4 decode post-attention requires exact K32 expert geometry");
        const auto elements = static_cast<std::size_t>(w.intermediate) * slots;
        requirePostSpan(w.codes, elements, "decode expert activation codes");
        requirePostSpan(w.scales, elements / 32u, "decode expert activation scales");
        if (reinterpret_cast<std::uintptr_t>(w.codes.data()) % 16u)
            throw std::invalid_argument("DeepSeek-V4 decode expert workspace is not natively K32 aligned");
        return {w.codes.data(), w.scales.data(), w.intermediate, w.activation.operandLimit()};
    }
}

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
extern "C" const void *llaminarSharedFP8DecodeHopperEntry() noexcept;
#endif

/** @brief Immutable loaded program and the capture's complete address-bearing argument image. */
struct PackedDecodePostAttentionProgram::Impl
{
    NativeCooperativeKernelAdmission admitted;
    PackedDecodePostArguments args;
    unsigned blocks;
    std::shared_ptr<const ::llaminar2::deepseek4::SharedFP8PreparedOwner> fp8Owner;
};

PackedDecodePostAttentionProgram PackedDecodePostAttentionProgram::prepare(DeviceId device,
    const PackedDecodePostAttentionBinding &b, std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    const auto *const reduced = std::get_if<ReducedAttentionHCBinding>(&b.attention);
    const auto output = [&] {
        if (!reduced)
            return prepareDecodeOutput(device, std::get<DecodeOutputBinding>(b.attention));
        const auto &trunk = reduced->trunk;
        if (!originalSingleRow(trunk.extent) || !trunk.block || !trunk.trunk || !trunk.output ||
            !trunk.post || !trunk.comb || trunk.hidden <= 0 || trunk.hc <= 0 || trunk.hc > 4 ||
            !reduced->codes.empty() || !reduced->scales.empty())
            throw std::invalid_argument("DeepSeek-V4 reduced decode HC requires its exact FP32 row and independent FFN scratch");
        // Only HC is valid in this image. The reduced entry does not compile
        // a projection leaf and cannot read any of the unbound projection roles.
        const auto work = pa::tiles::residentBK64Tiles(static_cast<unsigned>(trunk.hidden), kThreads);
        return PreparedDecodeOutput{.arguments = {.hc = trunk}, .arithmetic = Program::F32, .usefulTiles = work};
    }();
    const auto &attentionHC = output.arguments.hc;
    const auto &h = b.ffnRead;
    const auto &t = b.terminal;
    const int width = h.hidden, experts = b.router.experts, topK = b.router.topK;
    using Owner = RoutedExpertRowExecutionPolicy;
    const bool sharded = b.localOwnership == Owner::IntermediateShardLocal;
    if (!originalSingleRow(h.extent) || width != attentionHC.hidden ||
        width <= 0 || width % 32 || h.hc != attentionHC.hc || width > INT_MAX / h.hc ||
        t.hidden != width || h.trunk != attentionHC.output ||
        (sharded ? (!reduced || !b.shared || b.demand != DecodeDemandPublication::None || t.output || t.block || t.trunk || t.post || t.comb)
                 : (!originalSingleRow(t.extent) || h.hc != t.hc || h.trunk != t.trunk ||
                    h.post != t.post || h.comb != t.comb || t.block != b.combined.data() || !t.output)) ||
        (b.demand != DecodeDemandPublication::None && b.demand != DecodeDemandPublication::OriginalDeviceLedger) ||
        b.ffnMix.output != h.mixes || b.ffnMix.columns != (h.hc + 2) * h.hc || !h.output || !h.post || !h.comb ||
        !b.runtime ||
        experts <= 0 || experts > 1024 || topK <= 0 || topK > 16 || topK > experts ||
        (!b.router.hashTable && !b.router.selectionBias) || !std::isfinite(b.router.routeScale) || b.router.routeScale <= 0.f ||
        ((b.router.imageBias || b.router.hashTable) && !b.router.tokenIDs) ||
        (b.router.hashTable && b.router.hashVocabulary <= 0) ||
        (b.router.imageBias && (b.router.imageBase < 0 || b.router.imageCount <= 0 ||
            b.router.imageBase > INT_MAX - b.router.imageCount)))
        throw std::invalid_argument("DeepSeek-V4 decode post-attention requires the complete original one-row layer cut");
    requirePostSpan(b.router.gate, static_cast<std::size_t>(width) * experts, "prepared BF16 decode router gate");
    requirePostSpan(b.router.logits, experts, "decode router logits");
    requirePostSpan(b.router.ids, topK, "decode router IDs");
    requirePostSpan(b.router.weights, topK, "decode router weights");
    pa::PackedDecodeExpertRows routedPacked{};
    pa::FloatingDecodeRoutedRows routedFloating{};
    auto format = DeviceMoEWeightFormat::NativeQuantised;
    if (const auto *w = std::get_if<PackedDecodeExpertWorkspace>(&b.routedScratch))
        routedPacked = bindDecodeExpertRows(*w, topK);
    else
    {
        const auto &floating = std::get<FloatingDecodeRoutedExpertWorkspace>(b.routedScratch);
        if (!deviceMoEWeightFormatIsFloating(floating.format) || floating.intermediate <= 0 ||
            floating.intermediate > INT_MAX / topK || width > INT_MAX / topK)
            throw std::invalid_argument("DeepSeek-V4 floating routed decode requires a complete original format and slot geometry");
        const auto cells = static_cast<std::size_t>(floating.intermediate) * topK;
        requirePostSpan(floating.gateScratch, cells, "floating decode routed gate");
        requirePostSpan(floating.upScratch, cells, "floating decode routed up");
        const auto gate = reinterpret_cast<std::uintptr_t>(floating.gateScratch.data());
        const auto up = reinterpret_cast<std::uintptr_t>(floating.upScratch.data());
        if (gate < up ? up - gate < cells * sizeof(float) : gate - up < cells * sizeof(float))
            throw std::invalid_argument("DeepSeek-V4 floating decode Gate/Up scratch overlaps");
        format = floating.format;
        routedFloating = {floating.gateScratch.data(), floating.upScratch.data(), floating.intermediate,
            floating.activation.operandLimit()};
    }
    const auto *local = std::get_if<DeviceOnlyPostAttention>(&b.boundary);
    const bool mapped = local && local->ownership == NativePrefillLocalOwnership::MappedIntermediateShard;
    if (mapped || std::holds_alternative<ColocatedCPUPostAttention>(b.boundary))
        requirePostSpan(b.canonical, static_cast<std::size_t>(topK) * width, "decode canonical contribution bank");
    else if (b.canonical.data() || !b.canonical.empty())
        throw std::invalid_argument("DeepSeek-V4 local decode folds CTA-local Down stripes without a canonical mirror");
    if (mapped)
    {
        if (!sharded || b.routed.data() || b.combined.data())
            throw std::invalid_argument("DeepSeek-V4 mapped decode requires raw shard slots without a local fold");
    }
    else
    {
        requirePostSpan(b.routed, width, "decode ordered routed result");
        requirePostSpan(b.combined, width, "decode combined result");
    }
    const auto mix = native_projection::prepareDecodeProjection(device, b.ffnMix.weights, b.ffnMix.columns,
        h.hc * width, b.ffnMix.output);
    if (mix.packed())
    {
        requirePostSpan(b.mixCodes, mix.reduction, "decode dense mix codes");
        requirePostSpan(b.mixScales, mix.reduction / 32, "decode dense mix scales");
    }
    if (reinterpret_cast<std::uintptr_t>(b.hiddenCodes.data()) % 16u ||
        reinterpret_cast<std::uintptr_t>(b.mixCodes.data()) % 16u)
        throw std::invalid_argument("DeepSeek-V4 decode post-attention requires aligned original K32 workspaces");
    pa::PackedDecodeSharedExpert shared{};
    pa::FloatingDecodeSharedExpert sharedFloating{};
    PackedSharedDecodeOperands sharedFP8{};
    std::shared_ptr<const ::llaminar2::deepseek4::SharedFP8PreparedOwner> fp8Owner;
    if (b.shared && std::holds_alternative<PackedDecodeSharedExpertBinding>(*b.shared))
    {
        const auto &s = std::get<PackedDecodeSharedExpertBinding>(*b.shared);
        requirePostSpan(s.output, width, "decode shared output");
        if (!s.gate.valid() || !s.up.valid() || !s.down.valid() || s.gate.k != width || s.gate.n != s.workspace.intermediate ||
            s.up.k != width || s.up.n != s.workspace.intermediate || s.down.k != s.workspace.intermediate || s.down.n != width ||
            s.output.data() == b.routed.data() || s.output.data() == b.combined.data())
            throw std::invalid_argument("DeepSeek-V4 decode post-attention lost its separately owned shared expert");
        shared = {s.gate, s.up, s.down, bindDecodeExpertRows(s.workspace, 1), s.output.data()};
    }
    else if (b.shared)
    {
        const auto &s = std::get<FloatingDecodeSharedExpertBinding>(*b.shared);
        requirePostSpan(s.output, width, "floating decode shared output");
        if ((!s.preparedFP8 && (!deviceMoEWeightFormatIsFloating(s.format) || !s.gate.valid() || !s.up.valid() || !s.down.valid())) ||
            s.gate.k != width || s.up.k != width || s.gate.n != s.up.n || s.down.k != s.gate.n || s.down.n != width ||
            s.output.data() == b.routed.data() || s.output.data() == b.combined.data() || s.gateScratch.data() == s.upScratch.data())
            throw std::invalid_argument("DeepSeek-V4 floating decode shared expert requires one exact original triplet");
        requirePostSpan(s.gateScratch, s.gate.n, "floating decode shared gate");
        requirePostSpan(s.upScratch, s.up.n, "floating decode shared up");
        sharedFloating = {s.gate, s.up, s.down, s.format, s.activation.operandLimit(),
            s.gateScratch.data(), s.upScratch.data(), s.output.data()};
        if (s.preparedFP8)
        {
            using G = ::llaminar2::deepseek4::SharedFP8Geometry;
            using M = shared_fp8::ExactWeight::Matrix;
            if (!G::supports(width, s.gate.n))
                throw std::invalid_argument("DeepSeek-V4 shared FP8 decode shape mismatch");
            fp8Owner = s.preparedFP8;
            const auto &p = fp8Owner->planes;
            sharedFP8 = {{p.gateUpCodes.data(), p.gateUpScales.data(), G::hidden, M::Gate},
                         {p.gateUpCodes.data(), p.gateUpScales.data(), G::hidden, M::Up},
                         {p.downCodes.data(), p.downScales.data(), G::intermediate, M::Down}};
        }
    }
    if (routedPacked.codes || shared.output)
    {
        requirePostSpan(b.hiddenCodes, width, "decode hidden codes");
        requirePostSpan(b.hiddenScales, width / 32, "decode hidden scales");
    }
    pa::HostedTicketEndpoints ticket{};
    const auto *const hosted = std::get_if<ColocatedCPUPostAttention>(&b.boundary);
    const auto ownership = b.localOwnership;
    if (reduced && (hosted || (!sharded && ownership != Owner::FullyReplicatedLocal)))
        throw std::invalid_argument("DeepSeek-V4 reduced decode HC requires its original replica or local F cut without hosted tickets");
    if (ownership != Owner::FullyReplicatedLocal && ownership != Owner::ParticipantAssigned && !sharded)
        throw std::invalid_argument("DeepSeek-V4 decode post-attention needs the original expert ownership policy");
    if (hosted)
    {
        const auto &o = hosted->outbound;
        const auto &i = hosted->inbound;
        if (ownership != Owner::ParticipantAssigned || !o.valid() || !i.valid() || o.routes.capacity != 1 ||
            o.routes.live_rows || o.routes.expert_count != experts || o.routes.top_k != topK || o.hidden.width != width ||
            o.hidden.source != h.output || o.routes.experts != b.router.ids.data() || o.routes.weights != b.router.weights.data() ||
            i.route_capacity != static_cast<std::size_t>(topK) || i.d_model != width || i.output_fixed_point_int32_bits ||
            (!i.metadataOnly() && i.canonical_route_contributions_fp32 != b.canonical.data()))
            throw std::invalid_argument("DeepSeek-V4 decode post-attention cannot borrow a foreign hosted ticket");
        ticket = {o, i};
    }
    else
    {
        const auto actual = std::get<DeviceOnlyPostAttention>(b.boundary).ownership;
        const auto expected = mapped ? NativePrefillLocalOwnership::MappedIntermediateShard
            : sharded ? NativePrefillLocalOwnership::LocalIntermediateShard
            : ownership == Owner::FullyReplicatedLocal ? NativePrefillLocalOwnership::CompleteReplica
                                                      : NativePrefillLocalOwnership::AcquiredRuntimeOwner;
        if (actual != expected)
            throw std::invalid_argument("DeepSeek-V4 decode post-attention has conflicting expert ownership");
    }
    using Peer = rank_experts::ResidentDecodePeer;
    PackedDecodePostArguments args{
        .output = output.arguments, .mix = mix, .read = h, .mixCodes = b.mixCodes.data(), .mixScales = b.mixScales.data(),
        .routerGate = reinterpret_cast<const __nv_bfloat16 *>(b.router.gate.data()),
        .routes = {{experts, topK, b.router.selectionBias, b.router.hashTable, b.router.hashVocabulary,
            b.router.tokenIDs, b.router.imageBias, b.router.imageBase, b.router.imageCount}, b.router.routeScale,
            b.router.logits.data(), b.router.ids.data(), b.router.weights.data()},
        .experts = {{b.runtime, b.router.ids.data(), b.router.weights.data(), experts, topK, ownership,
            mapped ? Peer::MappedShard : hosted ? Peer::ColocatedCPU : Peer::DeviceOnly, b.demand == DecodeDemandPublication::OriginalDeviceLedger, format},
            h.output, width, b.hiddenCodes.data(), b.hiddenScales.data(), routedPacked, b.canonical.data(), shared},
        .routedFloating = routedFloating, .sharedFloating = sharedFloating, .sharedFP8 = sharedFP8,
        .terminal = {b.canonical.data(), topK, b.routed.data(), sharedFloating.output ? sharedFloating.output : shared.output,
            b.combined.data(), t},
        .ticket = ticket,
    };
    const auto entry = [&]<bool FloatingRoutes>() -> const void * {
        if (mapped)
            return reinterpret_cast<const void *>(packedDecodePostAttentionKernel<Program::F32, false, FloatingRoutes,
                pa::AttentionHCProducer::Reduced, true>);
        if (reduced)
            return reinterpret_cast<const void *>(packedDecodePostAttentionKernel<Program::F32, false, FloatingRoutes,
                pa::AttentionHCProducer::Reduced>);
        return hosted ? decodePostEntry<true, FloatingRoutes>(output.arithmetic) : decodePostEntry<false, FloatingRoutes>(output.arithmetic);
    };
    auto fn = routedFloating.gate ? entry.template operator()<true>() : entry.template operator()<false>();
    if (fp8Owner)
    {
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
        const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
        if (!reduced || hosted || mapped || routedFloating.gate || !routedPacked.codes ||
            hardware.sm_major != 9 || hardware.sm_minor != 0)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 decode requires reduced-HC Hopper with local packed routes");
        const auto swigluCells = static_cast<std::size_t>(routedPacked.intermediate) * topK;
        if (swigluCells < static_cast<std::size_t>(width) || !routedPacked.scales)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 decode needs a complete, retired routed SwiGLU bank");
        fn = llaminarSharedFP8DecodeHopperEntry();
#else
        throw std::invalid_argument("DeepSeek-V4 shared FP8 decode Hopper entry was not built");
#endif
    }
    const auto admitted = Boundary::prepare(device, fn, kThreads, 0u, workspaceGeneration, NativeResidentLaunchPolicy::Cooperative, reserve);
    // Every submitted CTA owns an actual output, mix or BF16 router tile.
    // Expert work follows the acquired live local mask, not top-k capacity.
    constexpr auto columnsPerCTA = device_moe_floating_warp::columns_per_block;
    const auto sharedColumns = sharedFloating.output ? static_cast<unsigned>(std::max(sharedFloating.gate.n, sharedFloating.down.n)) : 0u;
    const auto sharedWork = sharedColumns / columnsPerCTA + (sharedColumns % columnsPerCTA != 0u);
    const auto work = std::max({static_cast<unsigned>(experts), output.usefulTiles, mix.tiles, sharedWork});
    return PackedDecodePostAttentionProgram(std::make_shared<Impl>(Impl{admitted, args, std::min(work, admitted.maximumGrid()), std::move(fp8Owner)}));
}

void PackedDecodePostAttentionProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    auto args = impl_->args;
    void *params[] = {&args};
    Boundary::launch(impl_->admitted, params, impl_->blocks, stream, workspaceGeneration);
}
#endif // LLAMINAR_DSV4_SHARED_FP8_DECODE_TU
} // namespace llaminar2::deepseek4::cuda

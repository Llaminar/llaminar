/**
 * @file ROCmDeepSeekV4PackedDecodePostAttention.inc
 * @brief Native resident exact-row post-attention kernel and its cold operand admission (HIP).
 *
 * Included after the original DeepSeek-V4 output tile program. This phase
 * reuses the exact M1 output projection, original FP32 router planes and
 * placement bank, and an independently serviced original CPU ticket when
 * declared. All joins occur within one cooperative HIP compute launch.
 */
#include "ROCmDeepSeekV4PackedDecodePostAttention.h"
// The enclosing native TU includes ROCmDeepSeekV4DecodeOutput.inc first; its
// anonymous-namespace types (DecodeOutputArgs, PreparedDecodeOutput, ...) are
// intentionally TU-local, matching the CUDA translation-unit contract.
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "ROCmDeepSeekV4PackedDecodeExperts.cuh"
#include "ROCmDeepSeekV4HostedPostAttention.cuh"
#include "ROCmDeepSeekV4PostAttentionCommit.cuh"
#include "ROCmDeepSeekV4PostAttentionRouting.cuh"
#include "kernels/rocm/gemm/ROCmOriginalDecodeProjection.cuh"

namespace llaminar2::deepseek4::rocm
{
namespace
{
    namespace pa = post_attention;
    namespace rank_experts = ::llaminar2::rocm::moe;
    namespace native_projection = ::llaminar2::rocm::retained_projection;

    /** @brief Same HIP row and other phase-owned banks for the whole cooperative launch. */
    struct PackedDecodePostArguments
    {
        DecodeOutputArgs output;
        native_projection::DecodeProjection mix;
        HCReadArgs read;
        std::int8_t *mixCodes;
        float *mixScales;
        const std::uint16_t *routerGate;
        pa::ScoredPostAttentionRoutes routes;
        pa::PackedDecodeExperts experts;
        pa::FloatingDecodeRoutedRows routedFloating;
        pa::FloatingDecodeSharedExpert sharedFloating;
        pa::PreweightedFFNCommit terminal;
        pa::HostedTicketEndpoints ticket;
    };

    /** @brief CTA memory can be recycled only at a paired whole-grid producer/consumer frontier. */
    union PackedDecodePostScratch
    {
        DecodeOutputScratch output;
        native_projection::DecodeProjectionScratch mix;
        rocm_detail::HCReadScratch hc;
        float routerWarpSums[32];
        pa::ScoredPostAttentionScratch<1024, 16, rocm_detail::kThreads> routing;
        rank_experts::ResidentExpertDecodeScratch experts;
        pa::HostedTicketScratch<rocm_detail::kThreads> ticket;
        pa::FloatingDecodeRoutedRows routedFloating;
        float floatingShared[3]; ///< POD mirror: DeviceMoEFloatingMatrixDesc carries NSDMI in this toolchain.
    };

    /** @brief Produce the exact original dense M1 FFN mix and normalized HC row before routing. */
    __device__ __forceinline__ void publishDecodeFFNRead(const PackedDecodePostArguments &a,
        PackedDecodePostScratch &scratch, cooperative_groups::grid_group grid)
    {
        if (a.mix.packed())
        {
            const auto lane = threadIdx.x & 31u;
            const auto first = (blockIdx.x * rocm_detail::kThreads + threadIdx.x) >> 5u;
            #pragma unroll 1
            for (auto k = first; k < a.mix.native.blocks_per_row; k += gridDim.x * (rocm_detail::kThreads / 32u))
                native_projection::quantizeDenseK32Warp(a.read.trunk[k * 32u + lane],
                    a.mixCodes + k * 32u, a.mixScales + k, static_cast<int>(lane));
            grid.sync();
        }
        #pragma unroll 1
        for (auto tile = blockIdx.x; tile < a.mix.tiles; tile += gridDim.x)
            native_projection::publishDecodeTile<true>(a.mix, a.read.trunk, a.mixCodes, a.mixScales, tile,
                scratch.mix, ::llaminar2::rocm_q8_residual::NativeDecoder(a.experts.tables));
        grid.sync();
        if (blockIdx.x == 0u) rocm_detail::executeHCReadRow(a.read, 0, scratch.hc);
        grid.sync();
    }

    /** @brief Compute the single original BF16-scored router row, then release independent CPU work. */
    template<bool Hosted>
    __device__ __forceinline__ void publishDecodeRoutes(const PackedDecodePostArguments &a,
        PackedDecodePostScratch &scratch, cooperative_groups::grid_group grid)
    {
        const auto count = static_cast<unsigned>(a.routes.selection.experts);
        const auto width = static_cast<std::size_t>(a.read.hidden);
        #pragma unroll 1
        for (auto expert = blockIdx.x; expert < count; expert += gridDim.x)
        {
            pa::routing::publishOriginalBF16RouterLogit(a.read.output, a.routerGate + expert * width,
                a.routes.logits + expert, a.read.hidden, scratch.routerWarpSums);
            __syncthreads();
        }
        grid.sync();
        pa::publishScoredPostAttentionRoutes(a.routes, 1u, scratch.routing, grid);
        if (blockIdx.x == 0u) rank_experts::publishResidentDecodeRoutePlan(a.experts.routes);
        if constexpr (Hosted) pa::publishHostedTicket(a.ticket.outbound, scratch.ticket, grid);
        else grid.sync();
    }

    /** @brief One participant-local compute owner; CPU progress never waits for this kernel's completion. */
    template<Program Output, bool Hosted, bool FloatingRoutes>
    __global__ __launch_bounds__(rocm_detail::kThreads) void packedDecodePostAttentionKernel(
        const PackedDecodePostArguments *__restrict__ a)
    {
        __shared__ PackedDecodePostScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        publishDecodeAttentionOutput<Output>(a->output, scratch.output, grid);
        grid.sync();
        publishDecodeFFNRead(*a, scratch, grid);
        publishDecodeRoutes<Hosted>(*a, scratch, grid);
        if (a->sharedFloating.output)
            pa::publishFloatingDecodeShared(a->sharedFloating, a->read.output, grid);
        pa::publishPackedDecodeExperts<Hosted, !FloatingRoutes>(a->experts, a->terminal, scratch.experts, grid);
        if constexpr (FloatingRoutes)
            pa::publishFloatingDecodeRouted<Hosted>(a->experts, a->routedFloating, a->terminal, grid);
        if constexpr (Hosted)
        {
            pa::materializeHostedTicket(a->ticket.inbound, scratch.ticket, grid);
            pa::commitPreweightedFFN(a->terminal, 1u, grid);
            pa::retireHostedTicket(a->ticket.inbound, grid);
        }
        else
            pa::commitPreweightedFFN(a->terminal, 1u, grid);
    }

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

    /** @brief Require a complete reserved span without reading any device values. */
    template<class T>
    void requireDecodeSpan(std::span<T> view, std::size_t needed, const char *role)
    {
        if (!view.data() || view.size() < needed)
            throw std::invalid_argument(std::string("DeepSeek-V4 decode post-attention missing admitted ") + role);
    }

    /** @brief Check exact reserved K32 spans and alignment, then bind original slot scratch. */
    pa::PackedDecodeExpertRows bindDecodeExpertRows(const PackedDecodeExpertWorkspace &w, int slots)
    {
        if (w.intermediate <= 0 || w.intermediate % 32 || slots <= 0)
            throw std::invalid_argument("DeepSeek-V4 decode post-attention requires exact K32 expert geometry");
        const auto elements = static_cast<std::size_t>(w.intermediate) * slots;
        requireDecodeSpan(w.codes, elements, "decode expert activation codes");
        requireDecodeSpan(w.scales, elements / 32u, "decode expert activation scales");
        if (reinterpret_cast<std::uintptr_t>(w.codes.data()) % 16u)
            throw std::invalid_argument("DeepSeek-V4 decode expert workspace is not natively K32 aligned");
        return {w.codes.data(), w.scales.data(), w.intermediate, w.activation.operandLimit()};
    }
}

/** @brief Immutable loaded program and the capture's complete address-bearing argument image. */
struct PackedDecodePostAttentionProgram::Impl
{
    NativeCooperativeKernelAdmission admitted;
    PackedDecodePostArguments args;
    unsigned blocks;
};

PackedDecodePostAttentionProgram PackedDecodePostAttentionProgram::prepare(DeviceId device,
    const PackedDecodePostAttentionBinding &b, std::uint64_t workspaceGeneration,
    NativeCoResidencyReservation reserve)
{
    const auto output = prepareDecodeOutput(device, b.attention);
    const auto &h = b.ffnRead;
    const auto &t = b.terminal;
    const int width = h.hidden, experts = b.router.experts, topK = b.router.topK;
    if (!originalSingleRow(h.extent) || !originalSingleRow(t.extent) || width != b.attention.trunk.hidden ||
        width <= 0 || width % 32 || h.hc != b.attention.trunk.hc || h.hc != t.hc || width > INT_MAX / h.hc ||
        t.hidden != width || h.trunk != b.attention.trunk.output || h.trunk != t.trunk ||
        b.ffnMix.output != h.mixes || b.ffnMix.columns != (h.hc + 2) * h.hc || !h.output || !h.post || !h.comb ||
        h.post != t.post || h.comb != t.comb || t.block != b.combined.data() || !t.output || !b.runtime ||
        experts <= 0 || experts > 1024 || topK <= 0 || topK > 16 || topK > experts ||
        (!b.router.hashTable && !b.router.selectionBias) || !std::isfinite(b.router.routeScale) || b.router.routeScale <= 0.f ||
        ((b.router.imageBias || b.router.hashTable) && !b.router.tokenIDs) ||
        (b.demand != DecodeDemandPublication::None && b.demand != DecodeDemandPublication::OriginalDeviceLedger) ||
        (b.router.hashTable && b.router.hashVocabulary <= 0) ||
        (b.router.imageBias && (b.router.imageBase < 0 || b.router.imageCount <= 0 ||
            b.router.imageBase > INT_MAX - b.router.imageCount)))
        throw std::invalid_argument("DeepSeek-V4 decode post-attention requires the complete original one-row layer cut");
    requireDecodeSpan(b.router.gate, static_cast<std::size_t>(width) * experts, "prepared BF16 decode router gate");
    requireDecodeSpan(b.router.logits, experts, "decode router logits");
    requireDecodeSpan(b.router.ids, topK, "decode router IDs");
    requireDecodeSpan(b.router.weights, topK, "decode router weights");
    pa::PackedDecodeExpertRows routedPacked{};
    pa::FloatingDecodeRoutedRows routedFloating{};
    auto format = DeviceMoEWeightFormat::NativeQuantised;
    if (const auto *const w = std::get_if<PackedDecodeExpertWorkspace>(&b.routedScratch))
        routedPacked = bindDecodeExpertRows(*w, topK);
    else
    {
        const auto &floating = std::get<FloatingDecodeRoutedExpertWorkspace>(b.routedScratch);
        if (!deviceMoEWeightFormatIsFloating(floating.format) || floating.intermediate <= 0 ||
            floating.intermediate > INT_MAX / topK || width > INT_MAX / topK)
            throw std::invalid_argument("DeepSeek-V4 floating routed decode requires a complete original format and slot geometry");
        const auto cells = static_cast<std::size_t>(floating.intermediate) * topK;
        requireDecodeSpan(floating.gateScratch, cells, "floating decode routed gate");
        requireDecodeSpan(floating.upScratch, cells, "floating decode routed up");
        const auto gate = reinterpret_cast<std::uintptr_t>(floating.gateScratch.data());
        const auto up = reinterpret_cast<std::uintptr_t>(floating.upScratch.data());
        if (gate < up ? up - gate < cells * sizeof(float) : gate - up < cells * sizeof(float))
            throw std::invalid_argument("DeepSeek-V4 floating decode Gate/Up scratch overlaps");
        format = floating.format;
        routedFloating = {floating.gateScratch.data(), floating.upScratch.data(), floating.intermediate,
            floating.activation.operandLimit()};
    }
    if (std::holds_alternative<ColocatedCPUPostAttention>(b.boundary))
        requireDecodeSpan(b.canonical, static_cast<std::size_t>(topK) * width, "hosted decode canonical contribution bank");
    else if (b.canonical.data() || !b.canonical.empty())
        throw std::invalid_argument("DeepSeek-V4 local decode folds CTA-local Down stripes without a canonical mirror");
    requireDecodeSpan(b.routed, width, "decode ordered routed result");
    requireDecodeSpan(b.combined, width, "decode combined result");
    const auto mix = native_projection::prepareDecodeProjection(device, b.ffnMix.weights, b.ffnMix.columns,
        h.hc * width, b.ffnMix.output);
    if (mix.packed())
    {
        requireDecodeSpan(b.mixCodes, mix.reduction, "decode dense mix codes");
        requireDecodeSpan(b.mixScales, mix.reduction / 32, "decode dense mix scales");
    }
    if (reinterpret_cast<std::uintptr_t>(b.hiddenCodes.data()) % 16u ||
        reinterpret_cast<std::uintptr_t>(b.mixCodes.data()) % 16u)
        throw std::invalid_argument("DeepSeek-V4 decode post-attention requires aligned original K32 workspaces");
    pa::PackedDecodeSharedExpert shared{};
    pa::FloatingDecodeSharedExpert sharedFloating{};
    if (b.shared && std::holds_alternative<PackedDecodeSharedExpertBinding>(*b.shared))
    {
        const auto &s = std::get<PackedDecodeSharedExpertBinding>(*b.shared);
        requireDecodeSpan(s.output, width, "decode shared output");
        if (!s.gate.valid() || !s.up.valid() || !s.down.valid() || s.gate.k != width || s.gate.n != s.workspace.intermediate ||
            s.up.k != width || s.up.n != s.workspace.intermediate || s.down.k != s.workspace.intermediate || s.down.n != width ||
            s.output.data() == b.routed.data() || s.output.data() == b.combined.data())
            throw std::invalid_argument("DeepSeek-V4 decode post-attention lost its separately owned shared expert");
        shared = {s.gate, s.up, s.down, bindDecodeExpertRows(s.workspace, 1), s.output.data()};
    }
    else if (b.shared)
    {
        const auto &s = std::get<FloatingDecodeSharedExpertBinding>(*b.shared);
        requireDecodeSpan(s.output, width, "floating decode shared output");
        if (!deviceMoEWeightFormatIsFloating(s.format) || !s.gate.valid() || !s.up.valid() || !s.down.valid() ||
            s.gate.k != width || s.up.k != width || s.gate.n != s.up.n || s.down.k != s.gate.n || s.down.n != width ||
            s.output.data() == b.routed.data() || s.output.data() == b.combined.data() || s.gateScratch.data() == s.upScratch.data())
            throw std::invalid_argument("DeepSeek-V4 floating decode shared expert requires one exact original triplet");
        requireDecodeSpan(s.gateScratch, s.gate.n, "floating decode shared gate");
        requireDecodeSpan(s.upScratch, s.up.n, "floating decode shared up");
        sharedFloating = {s.gate, s.up, s.down, s.format, s.activation.operandLimit(),
            s.gateScratch.data(), s.upScratch.data(), s.output.data()};
    }
    if (routedPacked.codes || shared.output)
    {
        requireDecodeSpan(b.hiddenCodes, width, "decode hidden codes");
        requireDecodeSpan(b.hiddenScales, width / 32, "decode hidden scales");
    }
    pa::HostedTicketEndpoints ticket{};
    const auto *const hosted = std::get_if<ColocatedCPUPostAttention>(&b.boundary);
    const auto ownership = b.localOwnership;
    using Owner = RoutedExpertRowExecutionPolicy;
    if (ownership != Owner::FullyReplicatedLocal && ownership != Owner::ParticipantAssigned)
        throw std::invalid_argument("DeepSeek-V4 decode post-attention needs the original whole-expert ownership policy");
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
    else if ((std::get<DeviceOnlyPostAttention>(b.boundary).ownership == NativePrefillLocalOwnership::CompleteReplica) !=
        (ownership == Owner::FullyReplicatedLocal))
        throw std::invalid_argument("DeepSeek-V4 decode post-attention has conflicting whole-expert ownership");
    using Peer = rank_experts::ResidentDecodePeer;
    PackedDecodePostArguments args{
        .output = output.arguments, .mix = mix, .read = h, .mixCodes = b.mixCodes.data(), .mixScales = b.mixScales.data(),
        .routerGate = b.router.gate.data(),
        .routes = {{experts, topK, b.router.selectionBias, b.router.hashTable, b.router.hashVocabulary,
            b.router.tokenIDs, b.router.imageBias, b.router.imageBase, b.router.imageCount}, b.router.routeScale,
            b.router.logits.data(), b.router.ids.data(), b.router.weights.data()},
        .experts = {{b.runtime, b.router.ids.data(), b.router.weights.data(), experts, topK, ownership,
            hosted ? Peer::ColocatedCPU : Peer::DeviceOnly, b.demand == DecodeDemandPublication::OriginalDeviceLedger,
            format},
            h.output, width, b.hiddenCodes.data(), b.hiddenScales.data(), routedPacked, b.canonical.data(), shared,
            b.tables},
        .routedFloating = routedFloating, .sharedFloating = sharedFloating,
        .terminal = {b.canonical.data(), topK, b.routed.data(), sharedFloating.output ? sharedFloating.output : shared.output,
            b.combined.data(), t},
        .ticket = ticket,
    };
    const auto fn = routedFloating.gate
        ? (hosted ? decodePostEntry<true, true>(output.arithmetic) : decodePostEntry<false, true>(output.arithmetic))
        : (hosted ? decodePostEntry<true, false>(output.arithmetic) : decodePostEntry<false, false>(output.arithmetic));
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(device, fn,
        rocm_detail::kThreads, 0u, workspaceGeneration, NativeResidentLaunchPolicy::Cooperative, reserve);
    constexpr auto columnsPerCTA = device_moe_floating_warp::columns_per_block;
    const auto sharedColumns = sharedFloating.output ? static_cast<unsigned>(std::max(sharedFloating.gate.n, sharedFloating.down.n)) : 0u;
    const auto sharedWork = sharedColumns / columnsPerCTA + (sharedColumns % columnsPerCTA != 0u);
    const auto work = std::max({static_cast<unsigned>(experts), output.usefulTiles, mix.tiles, sharedWork});
    return PackedDecodePostAttentionProgram(std::make_shared<Impl>(Impl{admitted, args, std::min(work, admitted.maximumGrid())}));
}

void PackedDecodePostAttentionProgram::record(void *stream, std::uint64_t workspaceGeneration, const void *deviceArgs) const
{
    const auto native = static_cast<hipStream_t>(stream);
    if (!native || native == hipStreamLegacy || native == hipStreamPerThread || workspaceGeneration != impl_->admitted.generation() ||
        !deviceArgs)
        throw std::invalid_argument("DeepSeek-V4 decode post-attention requires its exact stream, generation and device arguments");
    auto *arguments = const_cast<PackedDecodePostArguments *>(
        static_cast<const PackedDecodePostArguments *>(deviceArgs));
    void *params[]{&arguments};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::launch(impl_->admitted, params, impl_->blocks,
        native, workspaceGeneration);
}
} // namespace llaminar2::deepseek4::rocm

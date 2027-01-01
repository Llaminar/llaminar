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
#include "CUDADeepSeekV4GridVisits.cuh"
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

#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
#include "kernels/cuda/moe/CUDAResidentDecodePlanBody.cuh"
#include "CUDADeepSeekV4HopperDecodeExperts.cuh"
#include "CUDADeepSeekV4HopperDecodeRouting.cuh"
#endif

namespace llaminar2::deepseek4::cuda
{
namespace
{
    namespace pa = post_attention;
    namespace rank_experts = ::llaminar2::cuda::moe;
    namespace native_projection = ::llaminar2::cuda::retained_projection;
    using Boundary = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;
    using cuda_detail::kThreads;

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
        GridVisit visit{};
        const void *staticExperts = nullptr; ///< Fixed descriptor table of a draft layer. Such a layer has no runtime table.
    };

    /**
     * @return Whether the post-attention dataflow computes these arguments on @p grid blocks. The host proves it for the very arguments that it
     *         records, and one block of the grid tests it once more.
     */
    __host__ __device__ __forceinline__ bool admitsPostAttentionArguments(const PackedDecodePostArguments &a, unsigned grid)
    {
        using Schedule = decode_flow::PostAttentionSchedule;
        const auto &h = a.read;
        return !(grid != Schedule::kGrid || h.hc != 4 || h.hidden != 4096 || h.head || !h.gain || a.mix.kind != native_projection::DecodeKind::F32 ||
                a.mix.reduction != 16384 || a.mix.columns != 24 || a.routes.selection.experts != int(Schedule::kExperts) || a.routes.selection.topK != int(Schedule::kRoutes) ||
                a.experts.routed.intermediate != 1024 || a.experts.width != 4096 || !a.sharedFloating.output || a.experts.shared.output ||
                (reinterpret_cast<std::uintptr_t>(a.routerGate) & 15u));
    }

    /** @brief CTA memory can be recycled only at a paired whole-grid producer/consumer frontier. */
    union PackedDecodePostScratch
    {
        DecodeOutputScratch output;
        native_projection::DecodeProjectionScratch mix;
        cuda_detail::HCReadScratch hc;
        float routerWarpSums[32];
        pa::ScoredPostAttentionScratch<1024, 16, kThreads> routing;
#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
        pa::decode256::Team team;
        rank_experts::plan_body::DescriptorTile selected;
        shared_fp8::diagonal::Partials diagonal;
        pa::HopperDecodeScratch experts;
#else
        pa::PackedDecodeScratch experts;
#endif
        pa::FloatingSharedGateScratch floatingSharedGate;
        pa::HostedTicketScratch<kThreads> ticket;
    };

#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
    // Pair whole router rows. The FP32 HC collapse produces no router weights:
    // all non-owner CTAs can read two immutable BF16 rows during that collapse.
    // Never form a pointer to a missing odd tail or a nonparticipating CTA.
    struct PairedGate
    {
        float left[16], right[16];
        __device__ __forceinline__ void load(const __nv_bfloat16 *w, unsigned first, unsigned count)
        {
            if (first >= count) return;
            const auto *base = w + static_cast<std::size_t>(first) * 4096u;
#pragma unroll
            for (unsigned j = 0; j < 16; ++j)
            {
                const unsigned k = threadIdx.x + 256 * j;
                left[j] = __bfloat162float(base[k]);
                if (first + 1u < count) right[j] = __bfloat162float(base[k + 4096]);
            }
        }
        // Router arithmetic is not the floating-projection tree: eight
        // independent 32-lane folds precede the zero-extended warp fold.
        __device__ __forceinline__ void publish(const float *hidden, float *logits, unsigned first, unsigned count,
                                                float (&warpSums)[32]) const
        {
            float lo = 0.f, hi = 0.f;
            const bool both = first + 1u < count;
#pragma unroll
            for (unsigned j = 0; j < 16; ++j)
            {
                const float v = hidden[threadIdx.x + 256 * j];
                lo += v * left[j];
                if (both) hi += v * right[j];
            }
            const auto fold = [](float sum) {
#pragma unroll
                for (int d = 16; d; d >>= 1)
                    sum += __shfl_down_sync(0xffffffffu, sum, d);
                return sum;
            };
            lo = fold(lo);
            if (both) hi = fold(hi);
            const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u;
            if (!lane)
            {
                warpSums[warp] = lo;
                if (both) warpSums[8 + warp] = hi;
            }
            __syncthreads();
            if (warp < unsigned(1u + both))
            {
                const float out = fold(lane < 8 ? warpSums[8 * warp + lane] : 0.f);
                if (!lane) logits[first + warp] = out;
            }
            __syncthreads();
        }
    };

    /** @brief Overlap immutable router weights with the collapse, then publish both activation encodings. */
    __device__ __forceinline__ void joinHiddenAndProject(const PackedDecodePostArguments &a,
                                                         PackedDecodePostScratch &scratch,
                                                         cooperative_groups::grid_group grid)
    {
        static_assert(kThreads == 256);
        const unsigned count = static_cast<unsigned>(a.routes.selection.experts);
        const unsigned pairs = (count + 1u) / 2u;
        // Dedicate at most the four CTAs of real activation work. On narrower
        // grids the first few CTAs also own a pair, after their local packing.
        const unsigned reserved = gridDim.x > pairs ? min(4u, gridDim.x - pairs) : 0u;
        const unsigned workers = gridDim.x - reserved;
        const unsigned first = blockIdx.x >= reserved ? 2u * (blockIdx.x - reserved) : count;
        PairedGate gates;
        gates.load(a.routerGate, first, count);
        grid.sync(); // Only here is a.read.output ready; never hoist that row.
        shared_fp8::quantizeDecodeRow(a.read.output, 4096, reinterpret_cast<unsigned char *>(a.experts.routed.codes),
                                      a.experts.routed.scales, nullptr, a.experts.hiddenCodes, a.experts.hiddenScales);
        for (unsigned e = first; e < count; e += 2u * workers)
        {
            if (e != first) gates.load(a.routerGate, e, count);
            gates.publish(a.read.output, a.routes.logits, e, count, scratch.routerWarpSums);
        }
    }

    /**
     * @brief Produce the exact original dense M1 FFN mix and normalized HC row before routing.
     * A template: the grouped unit includes it without a caller, and cannot link the IQ grid tables of the general mix.
     */
    template <class Arguments>
    __device__ __forceinline__ void publishDecodeFFNRead(const Arguments &a,
                                                         PackedDecodePostScratch &scratch,
                                                         rank_experts::plan_body::AcquiredBank &held,
                                                         cooperative_groups::grid_group grid)
    {
        if (a.mix.packed())
        {
            const auto lane = threadIdx.x & 31u;
            const auto first = (blockIdx.x * kThreads + threadIdx.x) >> 5u;
            for (auto k = first; k < a.mix.native.blocks_per_row; k += gridDim.x * (kThreads / 32u))
                native_projection::quantizeDenseK32Warp(a.read.trunk[k * 32u + lane], a.mixCodes + k * 32u,
                                                        a.mixScales + k, lane);
            grid.sync();
        }
        // The router CTA resolves the request's epoch while the independent
        // RMS and projection owners read the trunk. Keep at least one mixer
        // on every grid. Narrow grids share the acquisition CTA with RMS or mix.
        const bool four = a.read.hc == 4 && a.read.hidden == 4096 && !a.read.head;
        const unsigned scan = unsigned(four && gridDim.x > 1u);
        const unsigned reader = unsigned(gridDim.x > 1u + scan);
        if (!blockIdx.x && !threadIdx.x) held = rank_experts::plan_body::acquire(a.experts.routes);
        cuda_detail::RetainedTrunk row;
        const unsigned first = reader + scan;
        if (scan && blockIdx.x == reader)
            cuda_detail::scanFour(a.read, scratch.hc, row);
        if (blockIdx.x >= first)
            for (auto tile = blockIdx.x - first; tile < a.mix.tiles; tile += gridDim.x - first)
                native_projection::publishDecodeTile<true>(a.mix, a.read.trunk, a.mixCodes, a.mixScales, tile,
                                                           scratch.mix);
        grid.sync(); // Also publishes the checked bank to all eight router warps.
        if (blockIdx.x == reader)
        {
            if (four)
            {
                if (!scan) cuda_detail::scanFour(a.read, scratch.hc, row);
                cuda_detail::collapseFour(a.read, scratch.hc, row);
            }
            else
                cuda_detail::executeHCReadRow<false, cuda_detail::HCCoefficientOwnership::Cell,
                                              cuda_detail::HCReadSchedule::GroupedCellSum>(a.read, 0, scratch.hc);
        }
        joinHiddenAndProject(a, scratch, grid);
    }
#else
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
#endif

    /** @brief Write the HC columns of the attention sum, receiving it here when the graph declared it inline. */
    __device__ __forceinline__ void publishReducedAttentionHC(const DecodeOutputArgs &a, cooperative_groups::grid_group grid)
    {
        namespace inlined = ::llaminar2::cuda::inline_rank_sum;
        if (!a.sum.endpoints)
        {
            pa::publishResidentAttentionHC(a.hc, 1u, grid);
            return;
        }
        const auto width = static_cast<unsigned>(a.hc.hidden);
        for (auto column = blockIdx.x * kThreads + threadIdx.x; column < width; column += gridDim.x * kThreads)
            cuda_detail::publishHCColumn(a.hc, 0u, static_cast<int>(column),
                inlined::receive(a.sum, column, a.hc.block[column], inlined::epochOf(a.sum, column)));
        grid.sync();
        if (!blockIdx.x) inlined::retire(a.sum, width);
    }

    /** @brief One participant-local compute owner; CPU progress never waits for this kernel's completion. */
    template<Program Output, bool Hosted, bool FloatingRoutes,
        pa::AttentionHCProducer Producer = pa::AttentionHCProducer::LocalProjection, bool Mapped = false>
#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
    // Keep the all-local route publisher and shared Gate/Up concurrent at
    // two resident CTAs per SM even after inlining the placement checks.
    __global__ __launch_bounds__(kThreads, 2)
#else
    __global__ __launch_bounds__(kThreads)
#endif
    void packedDecodePostAttentionKernel(
        const __grid_constant__ PackedDecodePostArguments a)
    {
        if constexpr (Producer == pa::AttentionHCProducer::Reduced) visitGrid<GridRegion::Post>(a.visit, 1);
        static_assert(!Mapped || (!Hosted && Producer == pa::AttentionHCProducer::Reduced));
        __shared__ PackedDecodePostScratch scratch;
        const auto grid = cooperative_groups::this_grid();
        if constexpr (Producer == pa::AttentionHCProducer::LocalProjection)
        {
            publishDecodeAttentionOutput<Output>(a.output, scratch.output, grid);
            grid.sync();
        }
        else publishReducedAttentionHC(a.output, grid);
#if defined(LLAMINAR_DSV4_SHARED_FP8_DECODE_TU)
        // The route join retires the epoch view before any CTA publishes
        // selected bindings. Neither lifetime aliases the HC or router slab.
        union RouteStorage
        {
            rank_experts::plan_body::AcquiredBank held;
            pa::BoundSlots bound;
        };
        __shared__ RouteStorage routes;
        publishDecodeFFNRead(a, scratch, routes.held, grid);
        auto &bound = routes.bound;
        if (!a.sharedFloating.output) __trap();
        {
            const auto count = static_cast<unsigned>(a.routes.selection.experts);
            const bool four = a.read.hc == 4 && a.read.hidden == 4096 && !a.read.head;
            // Publish the paired scores, Q8 hidden and FP8 activation together.
            grid.sync();
            const pa::LocalRouteWave selected{a.sharedFloating.output};
            const auto route = [&] {
                const auto &r = a.routes;
                if (count == 256u && r.selection.topK == 6 && !r.selection.hashTable)
                {
                    pa::decode256::selectTeam(r, scratch.team);
                }
                else
                {
                    auto &s = scratch.routing;
                    pa::routing::transformScoredRouterRow<pa::routing::ScoredRouterRanking::WarpTournament>(
                        r.logits, 0, r.selection, s.scored);
                    __syncthreads();
                    pa::routing::publishOriginalRouterTopKRow(
                        r.logits, r.selection.experts, r.selection.topK, true, s.selected,
                        [&](int k, int expert, float probability) {
                            r.ids[k] = static_cast<float>(expert);
                            r.weights[k] = r.routeScale == 1.f ? probability : __fmul_rn(probability, r.routeScale);
                        });
                }
                __syncthreads();
                rank_experts::plan_body::publishWarps(a.experts.routes, routes.held, scratch.selected,
                    [&](int slot, pa::LocalRouteWave::Row row, const auto &down) {
                        selected.emit(a.experts, slot, row, down);
                    });
                __syncthreads();
            };
            const auto bind = [&] {
                if (threadIdx.x < 32) selected.bind(a.experts, bound);
            };
            const auto matrix = [&] { cuda_detail::finishFour(a.read); };
            const shared_fp8::DecodeWave wave{a.read.output,
                                              a.sharedFP8.gate.codes,
                                              a.sharedFP8.gate.scales,
                                              a.sharedFP8.down.codes,
                                              a.sharedFP8.down.scales,
                                              reinterpret_cast<unsigned char *>(a.experts.routed.codes),
                                              a.experts.routed.scales,
                                              a.sharedFloating.gateScratch,
                                              a.sharedFloating.upScratch,
                                              a.sharedFloating.output,
                                              a.sharedFloating.operandLimit};
            shared_fp8::publishDecodeWave(route, bind, matrix, four, wave, scratch.diagonal, grid);
            static_assert(!Hosted && !FloatingRoutes);
            const auto joined = [&] { shared_fp8::commitSharedDown(wave, 16u, scratch.diagonal); };
            pa::publishHopperDecodeExperts(a.experts, a.terminal, scratch.experts, grid, bound, joined);
        }
#else
        publishDecodeFFNRead(a, scratch, grid);
        publishDecodeRoutes<Hosted>(a, scratch, grid);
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
#if !defined(LLAMINAR_DSV4_GROUPED_POST_TU)
extern "C" const void *llaminarSharedFP8DecodeHopperEntry() noexcept
{
    return reinterpret_cast<const void *>(&packedDecodePostAttentionKernel<Program::F32, false, false,
        pa::AttentionHCProducer::Reduced>);
}
#endif
}
#include "CUDADeepSeekV4PostAttentionFlow.cuh"
namespace llaminar2::deepseek4::cuda
{
#if !defined(LLAMINAR_DSV4_GROUPED_POST_TU)
/** @return The same program as a dataflow, for the shapes that admitsPostAttentionFlow() accepts. */
extern "C" const void *llaminarPostAttentionFlowEntry() noexcept
{
    return reinterpret_cast<const void *>(&postAttentionFlowKernel);
}
#endif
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

    /** @brief Validate original live roles before the Hopper shared/routed hand-off.
     *
     * Shared FP8 input temporarily borrows the routed activation planes. After the
     * Gate/Up frontier those planes hold routed K32 data and Gate holds shared
     * Down input. Each lifetime transition is internal to one role. Distinct
     * starts alone cannot prove that the two writers or later readers are safe.
     * Use live M1 extents, not parent arena capacities. No stream work here.
     */
    void admitSharedDecodeExtents(const PackedDecodePostAttentionBinding &b)
    {
        using G = ::llaminar2::deepseek4::SharedFP8Geometry;
        const auto &s = std::get<FloatingDecodeSharedExpertBinding>(*b.shared);
        const auto &r = std::get<PackedDecodeExpertWorkspace>(b.routedScratch);
        const auto &h = b.ffnRead;
        const auto &p = s.preparedFP8->planes;
        const auto slots = static_cast<std::size_t>(b.router.topK);
        const auto cells = slots * r.intermediate;
        const auto hc = static_cast<std::size_t>(h.hc);
        constexpr auto H = G::hidden;
        constexpr auto F = G::intermediate;
        constexpr auto gu = G::pairedGateUpPlane();
        constexpr auto down = G::weightPlane(H, F);
        if (p.gateUpCodes.size() != gu.codes || p.gateUpScales.size() != gu.scales ||
            p.downCodes.size() != down.codes || p.downScales.size() != down.scales)
            throw std::invalid_argument("DeepSeek-V4 shared decode has incomplete FP8 weight planes");

        struct Range
        {
            const char *role;
            std::uintptr_t start;
            std::size_t bytes;
        };
        const auto view = []<class T>(const char *role, T *data, std::size_t count,
                                      std::size_t extraAlignment = 1) -> Range {
            const auto alignment = extraAlignment > alignof(T) ? extraAlignment : alignof(T);
            const auto start = reinterpret_cast<std::uintptr_t>(data);
            if (!start || start % alignment || !count || count > (UINTPTR_MAX - start) / sizeof(T))
                throw std::invalid_argument(std::string("DeepSeek-V4 shared decode invalid extent: ") + role);
            return {role, start, count * sizeof(T)};
        };
        // FP32 Gate/Up bases need only natural alignment. The Down borrower
        // rounds its own vector view inside Gate after retiring all FP32 reads.
        const Range ranges[] = {
            view("shared Gate", s.gateScratch.data(), F),
            view("shared Up", s.upScratch.data(), F),
            view("shared output", s.output.data(), H),
            view("routed output", b.routed.data(), H),
            view("combined output", b.combined.data(), H),
            view("normalized", h.output, H),
            view("hidden codes", b.hiddenCodes.data(), H, 16),
            view("hidden scales", b.hiddenScales.data(), H / 32),
            view("routed codes", r.codes.data(), cells, 16),
            view("routed scales", r.scales.data(), cells / 32),
            view("router logits", b.router.logits.data(), b.router.experts),
            view("router IDs", b.router.ids.data(), slots),
            view("router weights", b.router.weights.data(), slots),
            view("HC trunk", h.trunk, hc * H),
            view("HC post", h.post, hc),
            view("HC combination", h.comb, hc * hc),
            view("HC mixes", h.mixes, (hc + 2) * hc),
            view("Gate/Up payload", p.gateUpCodes.data(), gu.codes, 16),
            view("Gate/Up exponents", p.gateUpScales.data(), gu.scales),
            view("Down payload", p.downCodes.data(), down.codes, 16),
            view("Down exponents", p.downScales.data(), down.scales),
            view("router gate", b.router.gate.data(), static_cast<std::size_t>(b.router.experts) * H)};
        const auto distinct = [](Range a, Range other) {
            if (a.start < other.start ? other.start - a.start < a.bytes : a.start - other.start < other.bytes)
                throw std::invalid_argument(std::string("DeepSeek-V4 shared decode overlapping extents: ") + a.role +
                                            " and " + other.role);
        };
        // A TP shard has no local terminal HC destination. Replicas may
        // update the trunk exactly in place, never through a shifted subview.
        for (const auto &current : ranges)
        {
            for (const auto *prior = ranges; prior != &current; ++prior)
                distinct(*prior, current);
            if (b.terminal.output && b.terminal.output != h.trunk)
                distinct(current, view("terminal trunk", b.terminal.output, hc * H));
        }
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
extern "C" const void *llaminarPostAttentionFlowEntry() noexcept;
#endif

/** @brief Immutable loaded program and the capture's complete address-bearing argument image. */
struct PackedDecodePostAttentionProgram::Impl
{
    NativeCooperativeKernelAdmission admitted;
    PackedDecodePostArguments args;
    unsigned blocks;
    std::shared_ptr<const ::llaminar2::deepseek4::SharedFP8PreparedOwner> fp8Owner;
    decode_flow::PostAttentionBank *flow = nullptr; ///< Second argument of the dataflow entry.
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
        return PreparedDecodeOutput{.arguments = {.hc = trunk, .sum = reduced->sum}, .arithmetic = Program::F32, .usefulTiles = work};
    }();
    const auto &attentionHC = output.arguments.hc;
    const auto &h = b.ffnRead;
    const auto &t = b.terminal;
    const int width = h.hidden, experts = b.router.experts, topK = b.router.topK;
    using Owner = RoutedExpertRowExecutionPolicy;
    const bool sharded = b.localOwnership == Owner::IntermediateShardLocal;
    // The FFN output is a partial of a shard, and of static halves whose caller names no streams. A partial never goes into the streams.
    const bool partial = sharded || (b.staticExperts && !t.output);
    if (b.ffnSum.endpoints && !partial)
        throw std::invalid_argument("DeepSeek-V4 decode post-attention cannot update the residual streams before the FFN sum of the participants");
    if (!originalSingleRow(h.extent) || width != attentionHC.hidden ||
        width <= 0 || width % 32 || h.hc != attentionHC.hc || width > INT_MAX / h.hc ||
        t.hidden != width || h.trunk != attentionHC.output ||
        (partial ? (!reduced || !b.shared || b.demand != DecodeDemandPublication::None || t.output || t.block || t.trunk || t.post || t.comb)
                 : (!originalSingleRow(t.extent) || h.hc != t.hc || h.trunk != t.trunk ||
                    h.post != t.post || h.comb != t.comb || t.block != b.combined.data() || !t.output)) ||
        (b.demand != DecodeDemandPublication::None && b.demand != DecodeDemandPublication::OriginalDeviceLedger) ||
        b.ffnMix.output != h.mixes || b.ffnMix.columns != (h.hc + 2) * h.hc || !h.output || !h.post || !h.comb ||
        (b.runtime != nullptr) == b.staticExperts.has_value() ||
        (b.staticExperts && (!b.staticExperts->table || !b.flow || b.router.hashTable ||
            b.localOwnership != Owner::FullyReplicatedLocal || b.demand != DecodeDemandPublication::None)) ||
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
            h.output, width, b.hiddenCodes.data(), b.hiddenScales.data(), routedPacked, b.canonical.data(), shared, b.ffnSum},
        .routedFloating = routedFloating, .sharedFloating = sharedFloating, .sharedFP8 = sharedFP8,
        .terminal = {b.canonical.data(), topK, b.routed.data(), sharedFloating.output ? sharedFloating.output : shared.output,
            b.combined.data(), t},
        .ticket = ticket, .visit = b.visit,
        .staticExperts = b.staticExperts ? b.staticExperts->table : nullptr,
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
        admitSharedDecodeExtents(b);
        fn = llaminarSharedFP8DecodeHopperEntry();
        if (b.flow)
        {
            using S = decode_flow::PostAttentionSchedule;
            if (experts != static_cast<int>(S::kExperts) || topK != static_cast<int>(S::kRoutes) || width != 4096 || routedPacked.intermediate != 1024 ||
                h.hc != 4 || h.head || !h.gain || mix.kind != Program::F32 ||
                reinterpret_cast<std::uintptr_t>(b.router.gate.data()) % 16u || reinterpret_cast<std::uintptr_t>(b.flow) % alignof(decode_flow::PostAttentionBank))
                throw std::invalid_argument("DeepSeek-V4 post-attention dataflow was selected for a shape that it does not compute");
            fn = llaminarPostAttentionFlowEntry();
        }
#else
        throw std::invalid_argument("DeepSeek-V4 shared FP8 decode Hopper entry was not built");
#endif
    }
    else if (b.flow) throw std::invalid_argument("DeepSeek-V4 post-attention dataflow requires the prepared FP8 shared expert");
    const auto admitted = Boundary::prepare(device, fn, kThreads, 0u, workspaceGeneration, NativeResidentLaunchPolicy::Cooperative, reserve);
    // Every submitted CTA owns a live tile or a dedicated routing/matrix role.
    // Expert work follows the acquired live local mask, not top-k capacity.
    constexpr auto columnsPerCTA = device_moe_floating_warp::columns_per_block;
    const auto sharedColumns = sharedFloating.output ? static_cast<unsigned>(std::max(sharedFloating.gate.n, sharedFloating.down.n)) : 0u;
    const auto sharedWork = sharedColumns / columnsPerCTA + (sharedColumns % columnsPerCTA != 0u);
    // Prepared Hopper GU has two F projections with eight outputs per
    // block. Its independent router and optional HC matrix own one CTA
    // each. Do not charge the generic floating Down tile to this entry.
    const bool matrix = h.hc == 4 && h.hidden == 4096 && !h.head;
    const auto preparedWork = 2u * static_cast<unsigned>(sharedFloating.gate.n) / 8u + 1u + unsigned(matrix);
    if (b.flow && !decode_flow::PostAttentionSchedule::admits(admitted.maximumGrid()))
        throw std::invalid_argument("DeepSeek-V4 post-attention dataflow lost the residency that it was admitted with");
    const auto work = b.flow ? decode_flow::PostAttentionSchedule::kGrid : fp8Owner ? preparedWork :
        std::max({static_cast<unsigned>(experts), output.usefulTiles, mix.tiles, sharedWork});
    return PackedDecodePostAttentionProgram(std::make_shared<Impl>(Impl{admitted, args, std::min(work, admitted.maximumGrid()), std::move(fp8Owner), b.flow}));
}

void PackedDecodePostAttentionProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    if (impl_->args.staticExperts) throw std::logic_error("DeepSeek-V4 static experts run in the grid for several rows only");
    auto args = impl_->args;
    auto *flow = impl_->flow;
    if (flow && !admitsPostAttentionArguments(args, impl_->blocks))
        throw std::logic_error("DeepSeek-V4 post-attention dataflow would be launched with arguments that it does not compute");
    void *params[] = {&args, &flow}; // The programs with phases take the first one only.
    Boundary::launch(impl_->admitted, params, impl_->blocks, stream, workspaceGeneration);
}
#endif // LLAMINAR_DSV4_SHARED_FP8_DECODE_TU
} // namespace llaminar2::deepseek4::cuda

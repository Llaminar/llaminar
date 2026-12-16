/**
 * @file CUDADeepSeekV4PrefillPostAttentionProgram.cuh
 * @brief Compose the packed-expert counted post-attention arithmetic and the original hosted ticket roles.
 *
 * This device program creates neither a graph nor a new placement, transfer,
 * or workspace. Its enclosing stage must authenticate every original arena
 * and service edge. The CPU never executes under a CUDA stream dependency:
 * the GPU publishes its mapped ticket before independent GPU experts run.
 */
#pragma once


#include "CUDADeepSeekV4PrefillPostAttentionPrefix.cuh"
#include "CUDADeepSeekV4GroupedPostExperts.cuh"
#include "CUDADeepSeekV4FloatingPrefillExperts.cuh"
#include "CUDADeepSeekV4PrefillSharedExpert.cuh"
#include "CUDADeepSeekV4SharedFP8Binding.h"
#include <optional>
#include "CUDADeepSeekV4OrderedLocalRouted.cuh"
#include "CUDADeepSeekV4HostedPostAttention.cuh"
#include "CUDADeepSeekV4PostAttentionCommit.cuh"
#include "kernels/cuda/moe/CUDAResidentOwnerGrouping.cuh"
#include "kernels/cuda/moe/CUDAStableExpertRowScatter.cuh"
#include "execution/moe/MoERuntimeTable.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "CUDADeepSeekV4PrefillPostAttention.h"

namespace llaminar2::deepseek4::cuda::post_attention
{
    /** @brief Trivially copied native projection image. The sealed grouping format selects its live member. */
    union NativeRoutedPrefillExperts
    {
        NativeGroupedPostExperts packed;
        NativeFloatingPrefillExperts floating;
    };

    /** @brief Typed post-attention operand image before a physical owner binds it. */
    struct NativePrefillPostAttention
    {
        PrefillBF16PostAttentionPrefix prefix;
        expert::ResidentOwnerGrouping ownership;
        NativeRoutedPrefillExperts routed;
        NativeDenseSharedPrefill shared;
        std::int8_t *hiddenCodes;
        float *hiddenScales;
        PreweightedExpertScatter scatter;
        PreweightedFFNCommit commit;
        NativeSharedVerifier verifierShared{}; ///< Exact verifier shared arithmetic, never ordinary prefill.
        DSparkHCTapeView dsparkTape; ///< Nonempty only for the local original FFN publication.
    };

    /** @brief Default shared publication policy; also encodes its scratch requirements. */
    struct ExactSharedPrefillPublication
    {
        using Scratch = wave::ResidentProjectionScratch;
        /**
         * @brief FFN HC mixer delivery of the 255-register exact owners: four-row passes keep
         * them spill-free (eight-row passes spill at one step of lookahead).
         */
        static constexpr wave::position_major::Delivery kHCMixerDelivery{.passRows = 4u, .lookahead = 2u};

        template<tiles::ResidentBK64TileDomain Domain, bool Paired>
        __device__ __forceinline__ void publish(const NativeDenseSharedPrefill &binding, unsigned rows,
            Scratch &scratch, cooperative_groups::grid_group grid) const
        {
            publishDenseSharedPrefill<Domain, Paired>(binding, rows, scratch, grid);
        }
    };

    /** @brief Participant-local outer scratch; no phase may retain a reference across its join. */
    template<int ExpertCapacity, int TopKCapacity, class SharedPublication = ExactSharedPrefillPublication>
    union NativePostAttentionScratch
    {
        PrefillBF16PostAttentionScratch<ExpertCapacity, TopKCapacity> prefix;
        GroupedPostExpertsScratch experts;
        expert::ResidentExpertDecodeScratch verifierRouted;
        VerifierSharedTileScratch verifierShared;
        device_integer_scan::Scratch<cuda_detail::kThreads> grouping;
        typename SharedPublication::Scratch shared;
        inline_dense::Scratch floatingInlineDense;
        HostedTicketScratch<expert::kResidentGroupedImmaThreads> exchange;
    };

    static_assert(inline_dense::Threads == cuda_detail::kThreads);
    static_assert(sizeof(inline_dense::Scratch) <= sizeof(PrefillBF16PostAttentionScratch<1024, 16>));
    static_assert(sizeof(inline_dense::Scratch) <= expert::ResidentRoutedImmaGeometry::forSm(8, 0).sharedBytes());

    /**
     * @brief Evaluate the original local experts and commit a packed post-attention layer invocation.
     * @tparam Hosted At compile time, either one proven colocated CPU service or no host boundary.
     * @tparam Domain Cold-proven set of allowed native dense leaf calls in this parent.
     * @tparam FloatingRoutes Cold-proven use of the original floating expert operand contract.
     * @tparam CaptureTape Publish a disjoint HC mean during the existing terminal FFN store.
     * @param a Original participant-local compute and route-placement operands.
     * @param endpoints The exact native CPU ticket bindings of the admitted hosted schedule.
     * @param rows The exact positive device prefix admitted by the outer selector.
     * @param scratch This CTA's exclusive static backing for the other computation and transport roles.
     * @param grid Same cooperative group through every phase; joins never submit child kernels.
     */
    template<bool Hosted, tiles::ResidentBK64TileDomain Domain, bool FloatingRoutes, AttentionHCProducer Producer,
        bool CaptureTape, bool ExactVerifier, bool SingleTerm, int ExpertCapacity, int TopKCapacity,
        bool PairedShared = false, class SharedPublication = ExactSharedPrefillPublication,
        bool RoutedRegisterTotals = PairedShared>
    __device__ __forceinline__ void executeNativePrefillPostAttention(const NativePrefillPostAttention &a,
        const HostedTicketEndpoints &endpoints, unsigned rows,
        NativePostAttentionScratch<ExpertCapacity, TopKCapacity, SharedPublication> &scratch,
        cooperative_groups::grid_group grid, std::uint16_t *roundedPlane = nullptr,
        const SharedPublication &sharedPublication = {})
    {
        if (!rows) __trap(); // Empty compute is disabled; the selector handles protocol progress.
        static_assert(!SingleTerm || (!Hosted && !CaptureTape && !ExactVerifier && Producer == AttentionHCProducer::Reduced));
        const auto denseScratch = [&]() -> inline_dense::Scratch * {
            if constexpr (!SingleTerm) return nullptr;
            else if constexpr (FloatingRoutes) return &scratch.floatingInlineDense;
            // Exactly the same dynamic base as team 0. No new launch bytes and
            // no tap into a team bank while either routed phase is live.
            else return reinterpret_cast<inline_dense::Scratch *>(expert::routed_imma_team::teamBank(0u));
        };
        publishPrefillBF16PostAttentionPrefix<Domain, Producer, SingleTerm, PairedShared, ExpertCapacity, TopKCapacity,
            SharedPublication::kHCMixerDelivery>(a.prefix, rows, scratch.prefix, grid, denseScratch(), roundedPlane);
        if constexpr (Hosted)
            publishHostedTicket(endpoints.outbound, scratch.exchange, grid);
        // The enclosing cooperative program owns all three phase joins.
        // No bank, histogram pointer or scatter state remains live across them
        // inside a relocatable grouping function.
        expert::resetResidentOwnerCounts(a.ownership, rows);
        grid.sync();
        expert::countResidentOwnerRoutes(a.ownership, rows);
        grid.sync();
        const auto &owner = a.ownership;
        const int slots = static_cast<int>(rows * static_cast<unsigned>(owner.topK));
        for (auto e = blockIdx.x; e < static_cast<unsigned>(owner.experts); e += gridDim.x)
        {
            if (threadIdx.x == 0u && owner.counts[e])
                expert::publishResidentOwnerDescriptors(owner, e);
            expert::scatterStableExpertRows<cuda_detail::kThreads, false, PairedShared ? 4 : 1>(owner.runtime, owner.originalToGrouped,
                slots, slots, static_cast<int>(e), scratch.grouping, [](int, int) { __trap(); });
            __syncthreads();
        }
        grid.sync();
        if constexpr (FloatingRoutes)
            publishNativeFloatingPrefillExperts(a.routed.floating, rows, grid);
        else
        {
            packResidentExpertHidden(a.prefix.ffnRead.output, a.hiddenCodes, a.hiddenScales, rows,
                static_cast<unsigned>(a.prefix.ffnRead.hidden), a.scatter.originalToGrouped,
                static_cast<unsigned>(a.scatter.topK), ExactVerifier && a.verifierShared.output);
            grid.sync();
            if constexpr (ExactVerifier)
                publishOrderedLocalRouted(a.routed.packed, {owner.ids, owner.slots, owner.originalToGrouped,
                    owner.experts, owner.topK}, rows, scratch.verifierRouted, grid);
            else publishNativeRoutedImma<RoutedRegisterTotals>(a.routed.packed, scratch.experts.scan, grid);
        }
        if constexpr (Hosted)
            scatterNativeLocalRoutes(a.scatter, rows, grid);
        if (a.commit.shared)
        {
            if constexpr (ExactVerifier)
                publishVerifierShared(a.verifierShared, a.hiddenCodes, a.hiddenScales, a.prefix.ffnRead.hidden,
                    rows, scratch.verifierShared, grid);
            else sharedPublication.template publish<Domain, PairedShared>(a.shared, rows, scratch.shared, grid);
        }
        if constexpr (Hosted)
        {
            materializeHostedTicket(endpoints.inbound, scratch.exchange, grid);
            commitPreweightedFFN(a.commit, rows, grid);
            retireHostedTicket(endpoints.inbound, grid);
        }
        else if constexpr (CaptureTape || ExactVerifier)
            commitCompactLocalFFN<CaptureTape>(a.commit, a.scatter.originalToGrouped, a.scatter.compactOutput,
                rows, grid, a.dsparkTape);
        else
        {
            static_assert(TopKCapacity <= prefill_fold::kLanes);
            commitCompactPrefillFFN(a.commit, a.scatter.originalToGrouped, a.scatter.compactOutput, rows, grid);
        }
    }
    /** @brief Exact arguments for the counted resident layer and its optional original CPU service. */
    struct NativePrefillPostArguments
    {
        DeviceRowRange rows;
        NativePrefillPostAttention compute;
        HostedTicketEndpoints ticket;
    };

    /** @brief Device views of the two generation-bound grouped BF16 roots. */
    struct GroupedBF16PostViews
    {
        std::uint16_t *activation, *middle;
    };

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    [[nodiscard]] const void *groupedBF16PostEntry();
    [[nodiscard]] const void *groupedBF16PostSelectorEntry();
#endif

    /** @return Bounded useful grid size from the current row prefix and measured loaded entry residency. */
    template<bool SingleTerm = false>
    __device__ __host__ inline unsigned nativePrefillPostBlocks(const NativePrefillPostArguments &a,
        unsigned rows, unsigned resident)
    {
        constexpr bool roundRouter = SingleTerm && countedPostRoundsRouter(kCountedPostInlineArithmetic);
        const auto prefix = prefillBF16PostAttentionPrefixWork(a.compute.prefix, rows, roundRouter);
        const auto columns = static_cast<std::size_t>(rows) * a.compute.scatter.width *
            (a.compute.scatter.canonical ? a.compute.scatter.topK : 1);
        const auto scatter = columns / cuda_detail::kThreads + (columns % cuda_detail::kThreads != 0u);
        auto useful = prefix > scatter ? prefix : scatter;
        if (a.compute.verifierShared.output)
        {
            const auto &shared = a.compute.verifierShared;
            const auto gate = ::llaminar2::cuda::prefill::residentBK64Tiles(shared.up.n, expert::kResidentGroupedGateUpColumns);
            const auto down = ::llaminar2::cuda::prefill::residentBK64Tiles(shared.down.n, expert::kResidentGroupedDownColumns);
            const auto work = ::llaminar2::cuda::prefill::residentBK64Tiles(rows, expert::kGroupedImmaTileRows) * (gate > down ? gate : down);
            if (work > useful) useful = work;
        }
        else if (a.compute.commit.shared)
        {
            const auto &s = a.compute.shared;
            const auto first = wave::residentProjectionWavePeak(s.gateUp, rows);
            const auto second = wave::residentProjectionWavePeak(s.down, rows);
            const auto shared = first > second ? first : second;
            if (shared > useful) useful = shared;
        }
        return useful < resident ? static_cast<unsigned>(useful) : resident;
    }

    /** @brief Both selector owners size the exact compiled work member sealed by admission. */
    __device__ inline unsigned countedPostBlocks(const NativePrefillPostArguments &a, unsigned rows, unsigned resident)
    {
        if constexpr (kDeepSeekV4HopperSplitCompiled)
            if (a.compute.prefix.arithmetic == kCountedPostInlineArithmetic)
                return nativePrefillPostBlocks<true>(a, rows, resident);
        return nativePrefillPostBlocks(a, rows, resident);
    }

    /** @brief One participant-local packed post-attention compute launch, without child submissions. */
    template<bool Hosted, tiles::ResidentBK64TileDomain Domain, bool FloatingRoutes,
        AttentionHCProducer Producer = AttentionHCProducer::LocalProjection, bool CaptureTape = false, bool ExactVerifier = false>
    static __global__ __launch_bounds__(cuda_detail::kThreads) void nativePrefillPostAttentionKernel(
        const __grid_constant__ NativePrefillPostArguments a, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (!rows || gridDim.x != nativePrefillPostBlocks(a, rows, resident)) __trap();
        __shared__ NativePostAttentionScratch<1024, 16> scratch;
        executeNativePrefillPostAttention<Hosted, Domain, FloatingRoutes, Producer, CaptureTape, ExactVerifier, false>(
            a.compute, a.ticket, rows, scratch, cooperative_groups::this_grid());
    }

    /** @brief The counted TP-only arithmetic member lives in the same backend image. */
    template<tiles::ResidentBK64TileDomain Domain, bool FloatingRoutes>
    static __global__ __launch_bounds__(cuda_detail::kThreads) void nativePrefillInlinePostAttentionKernel(
        const __grid_constant__ NativePrefillPostArguments a, unsigned resident, std::uint16_t *roundedPlane)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (!roundedPlane || a.compute.prefix.arithmetic != kCountedPostInlineArithmetic ||
            !rows || gridDim.x != nativePrefillPostBlocks<true>(a, rows, resident)) __trap();
        __shared__ NativePostAttentionScratch<1024, 16> scratch;
        executeNativePrefillPostAttention<false, Domain, FloatingRoutes, AttentionHCProducer::Reduced, false, false, true>(
            a.compute, a.ticket, rows, scratch, cooperative_groups::this_grid(), roundedPlane);
    }

    /** @brief Counted inline work for a cold-bound aligned fixed-K BF16 shared triplet. */
    template<tiles::ResidentBK64TileDomain Domain>
    static __global__ __launch_bounds__(cuda_detail::kThreads) void nativePrefillPairedSharedPostAttentionKernel(
        const __grid_constant__ NativePrefillPostArguments a, unsigned resident, std::uint16_t *roundedPlane)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (!roundedPlane || !a.compute.commit.shared || a.compute.prefix.arithmetic != kCountedPostInlineArithmetic ||
            !rows || gridDim.x != nativePrefillPostBlocks<true>(a, rows, resident)) __trap();
        __shared__ NativePostAttentionScratch<1024, 16> scratch;
        executeNativePrefillPostAttention<false, Domain, false, AttentionHCProducer::Reduced, false, false, true,
            1024, 16, true>(a.compute, a.ticket, rows, scratch, cooperative_groups::this_grid(), roundedPlane);
#else
        (void)a; (void)resident; (void)roundedPlane;
        __trap();
#endif
    }

#if defined(LLAMINAR_DSV4_SHARED_FP8_DIAGNOSTIC_TU)
    /** @brief Private Hopper work entry. The separate descriptor argument stays grid-constant for TMA. */
    template<tiles::ResidentBK64TileDomain Domain>
    static __global__ __launch_bounds__(cuda_detail::kThreads) void nativePrefillFP8SharedPostAttentionKernel(
        const __grid_constant__ NativePrefillPostArguments a, unsigned resident, std::uint16_t *roundedPlane,
        const __grid_constant__ shared_fp8::Wave operands)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        if (!roundedPlane || !a.compute.commit.shared || a.compute.prefix.arithmetic != kCountedPostInlineArithmetic ||
            !rows || gridDim.x != nativePrefillPostBlocks<true>(a, rows, resident)) __trap();
        // The shared wave strides over its live tiles on the same admitted
        // cooperative grid, including when a partial M tile owns more work
        // than the grid selected for the original prefix and scatter.
        using Scratch = NativePostAttentionScratch<1024, 16, shared_fp8::Publication>;
        // The aligned TMA member may round the union size up. Exact linked
        // static + dynamic shared usage is checked by cold admission.
        static_assert(sizeof(shared_fp8::TileScratch) <= 34880u,
            "FP8 tile exceeds the measured exact post static shared budget");
        __shared__ Scratch scratch;
        executeNativePrefillPostAttention<false, Domain, false, AttentionHCProducer::Reduced, false, false, true,
            1024, 16, false, shared_fp8::Publication, true>(a.compute, a.ticket, rows, scratch,
                cooperative_groups::this_grid(), roundedPlane, shared_fp8::Publication{operands});
    }
#endif

#if CUDART_VERSION >= 13000
    /** @brief Select one positive native grid, or retire the authenticated empty CPU ticket only. */
    template<bool Hosted>
    static __global__ void selectNativePrefillPostAttention(cudaGraphDeviceNode_t handle,
        const __grid_constant__ NativePrefillPostArguments a, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        const auto blocks = Hosted ? nativePrefillPostBlocks(a, rows, resident) : countedPostBlocks(a, rows, resident);
        if (threadIdx.x == 0u)
        {
            if (blocks && cudaGraphKernelNodeSetGridDim(handle, dim3(blocks)) != cudaSuccess) __trap();
            if (cudaGraphKernelNodeSetEnabled(handle, blocks != 0u) != cudaSuccess) __trap();
        }
        if constexpr (Hosted)
            if (!rows) progressEmptyHostedTicket(a.ticket);
    }
#endif

    /** @brief Explicit graph service role; device-only completion cannot wait for a CPU ticket. */
    enum class NativePrefillPostRole : std::uint8_t { DeviceOnly, ColocatedCPU };

    /** @brief Exactly one admitted cooperative prefill post-compute and the original live-count selector. */
    struct SealedNativePrefillPost
    {
        NativeCooperativeKernelAdmission admission;
        NativePrefillPostArguments args;
        const void *selector;
        unsigned selectorThreads;
        CountedRoutedPost routedPost; ///< Cold selector/work pairing.
        std::uint16_t *roundedPlane; ///< Counted Hopper operand.
        GroupedBF16PostViews grouped; ///< Present only in the grouped work ABI.
        std::optional<shared_fp8::Wave> fp8 = {}; ///< Private shared expert work operand.

        /** @brief Expose the exact active work ABI to both capture owners. */
        template<class Consumer> auto withWorkArguments(Consumer &&consume) const
        {
            auto image = args;
            auto resident = admission.maximumGrid();
            auto plane = roundedPlane;
            auto routed = grouped;
            const auto groupArguments = [&](auto views) {
                if (fp8)
                {
                    auto operands = *fp8;
                    void *arguments[]{&image, &resident, &plane, &views, &operands};
                    return consume(arguments);
                }
                void *arguments[]{&image, &resident, &plane, &views};
                return consume(arguments);
            };
            if (routedPost == CountedRoutedPost::HopperGroupedBF16)
                return groupArguments(routed);
            if (fp8)
            {
                auto operands = *fp8;
                void *arguments[]{&image, &resident, &plane, &operands};
                return consume(arguments);
            }
            if (plane)
            {
                void *arguments[]{&image, &resident, &plane};
                return consume(arguments);
            }
            void *arguments[]{&image, &resident};
            return consume(arguments);
        }
    };

    /**
     * @brief Prepare actual loaded native resources for this admitted participant.
     * @param device Participant owning the compiled function, exact stream and all compute operands.
     * @param args Original checked argument image; no resource geometry is inferred from host request values.
     * @param role Original service attachment; ColocatedCPU requires proof of a CPU-only producer path.
     * @param generation Original immutable arena workspace generation.
     */
    [[nodiscard]] SealedNativePrefillPost sealNativePrefillPost(DeviceId device, NativePrefillPostArguments args,
        NativePrefillPostRole role, std::uint64_t generation, NativeCoResidencyReservation reserve,
        bool exact, std::span<std::uint16_t> rounded, const std::optional<GroupedBF16PostBinding> &grouped,
        CountedRoutedArithmetic arithmetic, std::optional<shared_fp8::Wave> fp8);

#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    [[nodiscard]] const void *sharedFP8HopperEntry(bool onlyQ8) noexcept;
    [[nodiscard]] const void *groupedBF16SharedFP8PostEntry();
#endif

    /** @brief Import the selector and one native cooperative compute definition into the exact parent stream. */
    void recordNativePrefillPost(const SealedNativePrefillPost &program, void *stream, std::uint64_t generation);
} // namespace llaminar2::deepseek4::cuda::post_attention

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
#include "CUDADeepSeekV4OrderedLocalRouted.cuh"
#include "CUDADeepSeekV4HostedPostAttention.cuh"
#include "CUDADeepSeekV4PostAttentionCommit.cuh"
#include "kernels/cuda/moe/CUDAResidentOwnerGrouping.cuh"
#include "kernels/cuda/moe/CUDAStableExpertRowScatter.cuh"
#include "execution/moe/MoERuntimeTable.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/NativeCooperativeKernel.cuh"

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

    /** @brief Participant-local outer scratch; no phase may retain a reference across its join. */
    template<int ExpertCapacity, int TopKCapacity> union NativePostAttentionScratch
    {
        PrefillBF16PostAttentionScratch<ExpertCapacity, TopKCapacity> prefix;
        GroupedPostExpertsScratch experts;
        expert::ResidentExpertDecodeScratch verifierRouted;
        VerifierSharedTileScratch verifierShared;
        device_integer_scan::Scratch<cuda_detail::kThreads> grouping;
        wave::ResidentProjectionScratch shared;
        HostedTicketScratch<expert::kResidentGroupedImmaThreads> exchange;
    };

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
        bool CaptureTape, bool ExactVerifier, int ExpertCapacity, int TopKCapacity>
    __device__ __forceinline__ void executeNativePrefillPostAttention(const NativePrefillPostAttention &a,
        const HostedTicketEndpoints &endpoints, unsigned rows,
        NativePostAttentionScratch<ExpertCapacity, TopKCapacity> &scratch, cooperative_groups::grid_group grid)
    {
        if (!rows) __trap(); // Empty compute is disabled; the selector handles protocol progress.
        publishPrefillBF16PostAttentionPrefix<Domain, Producer>(a.prefix, rows, scratch.prefix, grid);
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
            expert::scatterStableExpertRows<cuda_detail::kThreads, false>(owner.runtime, owner.originalToGrouped,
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
            else publishNativeRoutedImma(a.routed.packed, scratch.experts.scan, grid);
        }
        if constexpr (Hosted)
            scatterNativeLocalRoutes(a.scatter, rows, grid);
        if (a.commit.shared)
        {
            if constexpr (ExactVerifier)
                publishVerifierShared(a.verifierShared, a.hiddenCodes, a.hiddenScales, a.prefix.ffnRead.hidden,
                    rows, scratch.verifierShared, grid);
            else publishDenseSharedPrefill<Domain>(a.shared, rows, scratch.shared, grid);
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

    /** @return Bounded useful grid size from the current row prefix and measured loaded entry residency. */
    __device__ __host__ inline unsigned nativePrefillPostBlocks(const NativePrefillPostArguments &a,
        unsigned rows, unsigned resident)
    {
        const auto prefix = prefillBF16PostAttentionPrefixWork(a.compute.prefix, rows);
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
            const auto first = wave::residentProjectionWavePeak(a.compute.shared.gateUp, rows);
            const auto second = wave::residentProjectionWavePeak(a.compute.shared.down, rows);
            const auto shared = first > second ? first : second;
            if (shared > useful) useful = shared;
        }
        return useful < resident ? static_cast<unsigned>(useful) : resident;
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
        executeNativePrefillPostAttention<Hosted, Domain, FloatingRoutes, Producer, CaptureTape, ExactVerifier>(a.compute, a.ticket, rows, scratch,
            cooperative_groups::this_grid());
    }

#if CUDART_VERSION >= 13000
    /** @brief Select one positive native grid, or retire the authenticated empty CPU ticket only. */
    template<bool Hosted>
    static __global__ void selectNativePrefillPostAttention(cudaGraphDeviceNode_t handle,
        const __grid_constant__ NativePrefillPostArguments a, unsigned resident)
    {
        const auto rows = static_cast<unsigned>(a.rows.activeRows());
        const auto blocks = nativePrefillPostBlocks(a, rows, resident);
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
    };

    /**
     * @brief Prepare actual loaded native resources for this admitted participant.
     * @param device Participant owning the compiled function, exact stream and all compute operands.
     * @param args Original checked argument image; no resource geometry is inferred from host request values.
     * @param role Original service attachment; ColocatedCPU requires proof of a CPU-only producer path.
     * @param generation Original immutable arena workspace generation.
     */
    [[nodiscard]] SealedNativePrefillPost sealNativePrefillPost(DeviceId device, NativePrefillPostArguments args,
        NativePrefillPostRole role, std::uint64_t generation, NativeCoResidencyReservation reserve, bool exact);

    /** @brief Import the selector and one native cooperative compute definition into the exact parent stream. */
    void recordNativePrefillPost(const SealedNativePrefillPost &program, void *stream, std::uint64_t generation);
} // namespace llaminar2::deepseek4::cuda::post_attention

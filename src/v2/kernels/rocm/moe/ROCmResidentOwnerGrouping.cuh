/**
 * @file ROCmResidentOwnerGrouping.cuh
 * @brief Linkable resident grouping of original whole expert routes for one HIP participant.
 *
 * Every member is borrowed from the original runtime or its admitted arena.
 * The device acquires the original execution bank, not a copied participant
 * map. Group offsets and route positions remain in original stable order.
 * The runtime-plane helpers (execution bank, placement banks, expert owner)
 * are TU-local in ROCmMoEKernelsCommon.hip.inc, so this header installs the
 * same three mirrors under the rocm::moe namespace for the HIP megakernel.
 */
#pragma once

#include "execution/moe/MoEGroupedPlanDemand.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"
#include "kernels/rocm/moe/ROCmStableExpertRowScatter.cuh"
#include "execution/moe/MoERuntimeTable.h"
#include <hip/hip_runtime.h>

namespace llaminar2::rocm::moe
{
    /** @brief The two original complete-domain ownership roles, not alternate arithmetic modes. */
    enum class ResidentWholeExpertOwnership : unsigned char
    {
        FullyReplicated,
        AcquiredRuntimeOwner,
        AcquiredRuntimeOwnerWithHostedMembers, ///< Original nonlocal experts may have no homogeneous GPU owner.
    };

    /** @brief Original route planes, device placement authority and exact physical descriptor writes. */
    struct ResidentOwnerGrouping
    {
        ::llaminar2::DeviceMoELayerRuntime *runtime;
        const float *ids;
        const float *weights;
        int *originalToGrouped;
        const int *counts, *offsets, *slots; ///< Exact original runtime-owned grouping publications.
        const float *groupedWeights;        ///< The sole original grouped weight plane.
        void *gate, *up, *down; ///< Cold checked typed spans at the original runtime descriptor stride.
        ::llaminar2::DeviceMoEWeightFormat format; ///< Original descriptor ABI, used by the shared publisher.
        int experts, topK;
        ResidentWholeExpertOwnership ownership;
        ::llaminar2::MoEGroupedPlanDemand demand; ///< Original ordinary-prefill counter publication or None.
    };

    /** @brief Mirror of the TU-local runtime execution-bank selector. */
    __device__ __forceinline__ std::uint32_t residentRuntimeExecutionBank(
        const ::llaminar2::rocm::native_runtime_abi::DeviceMoELayerRuntimeView *runtime)
    {
        return runtime && (runtime->intermediate_shard.enabled() || !runtime->route_expert_ids || !runtime->route_weights ||
                           !runtime->route_participant_ids || !runtime->expert_counts || !runtime->expert_offsets ||
                           !runtime->grouped_token_ids || !runtime->grouped_route_weights)
            ? 2u : runtime->active_bank;
    }

    /** @brief Mirror of the TU-local placement-bank accessor (ROCm view carries banks[2]). */
    __device__ __forceinline__ const ::llaminar2::rocm::native_runtime_abi::DeviceMoEPlacementBankView *residentRuntimePlacementBanks(
        const ::llaminar2::rocm::native_runtime_abi::DeviceMoELayerRuntimeView *runtime)
    {
        return runtime->banks;
    }

    /** @brief Mirror of the TU-local expert-owner resolution. */
    __device__ __forceinline__ int residentRuntimeExpertOwner(
        const ::llaminar2::rocm::native_runtime_abi::DeviceMoEPlacementBankView &bank, int expert)
    {
        return expert >= 0 && expert < static_cast<int>(bank.expert_count) ? bank.experts[expert].owner_participant : -1;
    }

    /**
     * @brief Stage the original live route binding and clear its expert counts.
     * @param a Original router/runtime/descriptor owners and admitted dimensions.
     * @param rows Exact active prefix after the router join.
     * @pre All lanes of uniform 256-thread CTAs in one cooperative parent participate.
     */
    __device__ __forceinline__ void resetResidentOwnerCounts(const ResidentOwnerGrouping &a, unsigned rows)
    {
        auto *const runtime = reinterpret_cast<::llaminar2::rocm::native_runtime_abi::DeviceMoELayerRuntimeView *>(a.runtime);
        if (!runtime || !rows || !a.ids || !a.weights || !a.originalToGrouped || !a.gate || !a.up || !a.down ||
            a.experts <= 0 || a.experts > ::llaminar2::rocm::native_runtime_abi::kDeviceMoEMaxExperts || a.topK <= 0 ||
            a.topK > ::llaminar2::rocm::native_runtime_abi::kDeviceMoEMaxTopK ||
            runtime->participant_id >= ::llaminar2::kDeviceMoEMaxParticipants ||
            runtime->intermediate_shard.enabled() ||
            rows > static_cast<unsigned>(INT32_MAX) / static_cast<unsigned>(a.topK) ||
            rows > runtime->prefill_route_capacity / static_cast<unsigned>(a.topK) ||
            !runtime->route_expert_ids || !runtime->route_weights || !runtime->route_participant_ids ||
            !runtime->expert_counts || !runtime->expert_offsets || !runtime->grouped_token_ids ||
            !runtime->grouped_route_weights ||
            runtime->expert_counts != a.counts || runtime->expert_offsets != a.offsets ||
            runtime->grouped_token_ids != a.slots || runtime->grouped_route_weights != a.groupedWeights)
            __builtin_trap();
        const auto stride = gridDim.x * blockDim.x;
        const auto first = blockIdx.x * blockDim.x + threadIdx.x;
        for (auto e = first; e < static_cast<unsigned>(a.experts); e += stride)
            runtime->expert_counts[e] = 0;
    }

    /**
     * @brief Publish each live route and count its local expert demand.
     * @param a Same binding used to clear counts, with the original captured runtime.
     * @param rows Same exact active prefix.
     * @pre Counts have globally joined; runtime execution-bank ownership is unchanged.
     */
    __device__ __forceinline__ void countResidentOwnerRoutes(const ResidentOwnerGrouping &a, unsigned rows)
    {
        auto *const runtime = reinterpret_cast<::llaminar2::rocm::native_runtime_abi::DeviceMoELayerRuntimeView *>(a.runtime);
        const auto execution = residentRuntimeExecutionBank(runtime);
        if (execution > 1u) __builtin_trap();
        const auto &bank = residentRuntimePlacementBanks(runtime)[execution];
        constexpr auto projections = ::llaminar2::DeviceMoEProjectionSet::CompleteExpert;
        const auto stride = gridDim.x * blockDim.x;
        const auto first = blockIdx.x * blockDim.x + threadIdx.x;
        const auto live = rows * static_cast<unsigned>(a.topK);
        const int participant = static_cast<int>(runtime->participant_id);
        // Use the writer bank of the original request, including its quarantine
        // bit. Epoch retirement cannot rebind the writer until this grid joins.
        if (a.demand != ::llaminar2::MoEGroupedPlanDemand::None &&
            a.demand != ::llaminar2::MoEGroupedPlanDemand::OrdinaryPrefill)
            __builtin_trap();
        const bool recordDemand = a.demand == ::llaminar2::MoEGroupedPlanDemand::OrdinaryPrefill &&
            runtime->runtime_histogram_banks != nullptr;
        for (auto slot = first; slot < live; slot += stride)
        {
            const int e = static_cast<int>(a.ids[slot]);
            if (e < 0 || e >= a.experts || static_cast<float>(e) != a.ids[slot]) __builtin_trap();
            const int owner = a.ownership == ResidentWholeExpertOwnership::FullyReplicated
                ? participant : residentRuntimeExpertOwner(bank, e);
            // A CPU expert's original descriptor has no owner in the homogeneous
            // GPU domain. Its complete cross-domain owner is the epoch-bound
            // outbound ticket, not an invented GPU participant.
            if (owner < -1 || (owner == -1 && a.ownership != ResidentWholeExpertOwnership::AcquiredRuntimeOwnerWithHostedMembers) ||
                (owner >= 0 && static_cast<unsigned>(owner) >= runtime->participant_count))
                __builtin_trap();
            const bool local = owner == participant;
            if (local)
            {
                const auto &w = bank.experts[e];
                if (!bank.local_compute_mask[e] ||
                    !(bank.resident_participant_mask[e] & (1u << runtime->participant_id)) ||
                    w.local_slot < 0 || w.weight_format != a.format ||
                    !::llaminar2::deviceMoEExpertProjectionReady(w, projections))
                    __builtin_trap();
            }
            runtime->route_expert_ids[slot] = e;
            runtime->route_weights[slot] = local ? a.weights[slot] : 0.0f;
            runtime->route_participant_ids[slot] = owner;
            a.originalToGrouped[slot] = -1;
            // Integer counts commute; the next phase still scatters each expert's
            // routes in their original ascending slot order, independent of CTA arrival.
            if (local) atomicAdd(runtime->expert_counts + e, 1);
            if (recordDemand)
            {
                const std::uint32_t bank_id = runtime->runtime_histogram_active_bank
                    ? *runtime->runtime_histogram_active_bank & ::llaminar2::moe_runtime_abi::kHistogramWriterBankMask : 0u;
                auto &hist = runtime->runtime_histogram_banks[bank_id];
                atomicAdd(reinterpret_cast<unsigned long long *>(&hist.selected[0u][e]), 1ull);
                if (local) atomicAdd(reinterpret_cast<unsigned long long *>(&hist.local[0u][e]), 1ull);
            }
        }
    }

    /**
     * @brief Publish descriptors needed by this CTA's positive-count expert.
     * @param a Original typed descriptor destinations.
     * @param bank The original acquired placement bank.
     * @param expert Valid positive-count expert coordinate owned by this CTA.
     * @param localBit Original participant membership bit.
     * @details Unconsumed experts never reach this publication. Assign directly
     * from the acquired bank without materializing a ternary zero/descriptor
     * temporary in a relocatable function.
     */
    __device__ __forceinline__ void publishCountedResidentDescriptors(const ResidentOwnerGrouping &a,
        const ::llaminar2::rocm::native_runtime_abi::DeviceMoEPlacementBankView &bank, unsigned expert, unsigned localBit)
    {
        const auto &desc = bank.experts[expert];
        if (!bank.local_compute_mask[expert] || !(bank.resident_participant_mask[expert] & localBit) ||
            desc.local_slot < 0 || desc.weight_format != a.format ||
            !::llaminar2::deviceMoEExpertProjectionReady(desc, ::llaminar2::DeviceMoEProjectionSet::CompleteExpert))
            __builtin_trap();
        if (a.format == ::llaminar2::DeviceMoEWeightFormat::NativeQuantised)
        {
            static_cast<::llaminar2::DeviceNativeQuantisedMatrixDesc *>(a.gate)[expert] = desc.gate;
            static_cast<::llaminar2::DeviceNativeQuantisedMatrixDesc *>(a.up)[expert] = desc.up;
            static_cast<::llaminar2::DeviceNativeQuantisedMatrixDesc *>(a.down)[expert] = desc.down;
        }
        else
        {
            static_cast<::llaminar2::DeviceMoEFloatingMatrixDesc *>(a.gate)[expert] = desc.floating_gate;
            static_cast<::llaminar2::DeviceMoEFloatingMatrixDesc *>(a.up)[expert] = desc.floating_up;
            static_cast<::llaminar2::DeviceMoEFloatingMatrixDesc *>(a.down)[expert] = desc.floating_down;
        }
    }

    /** @brief Publish original descriptors consumed by one positive-count expert. */
    __device__ __forceinline__ void publishResidentOwnerDescriptors(const ResidentOwnerGrouping &a, unsigned expert)
    {
        const auto *const runtime = reinterpret_cast<const ::llaminar2::rocm::native_runtime_abi::DeviceMoELayerRuntimeView *>(a.runtime);
        const auto execution = residentRuntimeExecutionBank(runtime);
        if (execution > 1u || expert >= static_cast<unsigned>(a.experts) || !runtime->expert_counts[expert])
            __builtin_trap();
        publishCountedResidentDescriptors(a, residentRuntimePlacementBanks(runtime)[execution], expert,
            1u << runtime->participant_id);
    }
} // namespace llaminar2::rocm::moe

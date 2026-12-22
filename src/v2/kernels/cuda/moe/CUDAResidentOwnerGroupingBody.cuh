/** @file CUDAResidentOwnerGroupingBody.cuh
 * @brief Shared original owner arithmetic, inline for a register-only Hopper post entry.
 */
#pragma once

#include "CUDAMoEKernelsCommon.cuh"
#include "CUDAResidentOwnerGrouping.cuh"

namespace {
/** @brief Hopper same-TU member traps on the same invalid placement without a diagnostic ABI. */
template<bool InlineTrap>
__device__ __forceinline__ llaminar2::MoEIntermediateShardRowSelection residentIntermediateRow(
    const DeviceMoELayerRuntimeView *runtime, const DeviceMoEPlacementBankView &bank, int expert)
{
    if constexpr (!InlineTrap) return runtime_intermediate_shard_row(runtime, bank, expert);
    const auto selected = llaminar2::selectMoEIntermediateShardRow(
        runtime->intermediate_shard, bank, expert, static_cast<int>(runtime->participant_id));
    if (selected.disposition == llaminar2::MoEIntermediateShardRowDisposition::Invalid) __trap();
    return selected;
}

template<bool InlineTrap = false>
    __device__ __forceinline__ bool prefill_static_local_runtime_ready(
        const DeviceMoELayerRuntimeView *__restrict__ runtime,
        int expert_id,
        int num_experts,
        llaminar2::DeviceMoEProjectionSet expected_projections)
    {
        const uint32_t execution_bank = runtime_execution_bank(runtime);
        if (!runtime ||
            expert_id < 0 ||
            expert_id >= num_experts ||
            expert_id >= kDeviceMoEMaxExperts ||
            execution_bank > 1u)
        {
            return false;
        }

        const DeviceMoEPlacementBankView &bank =
            runtime_placement_banks(runtime)[execution_bank];
        const DeviceMoEExpertDescriptorView &desc = bank.experts[expert_id];
        if (expected_projections == llaminar2::DeviceMoEProjectionSet::IntermediateShard)
        return residentIntermediateRow<InlineTrap>(runtime, bank, expert_id).disposition ==
            llaminar2::MoEIntermediateShardRowDisposition::Local;
    const uint32_t local_bit =
            runtime_participant_bit(static_cast<int>(runtime->participant_id));
        return bank.local_compute_mask[expert_id] != 0u &&
               (bank.resident_participant_mask[expert_id] & local_bit) != 0u &&
               desc.local_slot >= 0 &&
               llaminar2::deviceMoEExpertProjectionReady(desc, expected_projections);
    }
}

namespace llaminar2::cuda::moe::owner_body {
__device__ __forceinline__ void resetResidentOwnerCountsLanes(const ResidentOwnerGrouping &a, unsigned rows)
{
    auto *const runtime = reinterpret_cast<DeviceMoELayerRuntimeView *>(a.runtime);
    if (!runtime || !rows || !a.ids || !a.weights || !a.originalToGrouped || !a.gate || !a.up || !a.down ||
        a.experts <= 0 || a.experts > kDeviceMoEMaxExperts || a.topK <= 0 || a.topK > kMaxTopK ||
        runtime->participant_id >= kDeviceMoEMaxParticipants ||
        runtime->intermediate_shard.enabled() != (a.ownership == ResidentWholeExpertOwnership::LocalIntermediateShard) ||
        rows > static_cast<unsigned>(INT32_MAX) / static_cast<unsigned>(a.topK) ||
        rows > runtime->prefill_route_capacity / static_cast<unsigned>(a.topK) ||
        !runtime->route_expert_ids || !runtime->route_weights || !runtime->route_participant_ids ||
        !runtime->expert_counts || !runtime->expert_offsets || !runtime->grouped_token_ids || !runtime->grouped_route_weights ||
        runtime->expert_counts != a.counts || runtime->expert_offsets != a.offsets ||
        runtime->grouped_token_ids != a.slots || runtime->grouped_route_weights != a.groupedWeights)
        __trap();
    const auto stride = gridDim.x * blockDim.x;
    const auto lane = threadIdx.x & 31u;
    const auto warpFirst = blockIdx.x * blockDim.x + threadIdx.x - lane;
    // Same warp-uniform trip rule as countResidentOwnerRoutesLanes.
    for (auto base = warpFirst; base < static_cast<unsigned>(a.experts); base += stride)
    {
        const auto e = base + lane;
        if (e < static_cast<unsigned>(a.experts)) runtime->expert_counts[e] = 0;
    }
}

template<bool InlineTrap = false>
__device__ __forceinline__ void countResidentOwnerRoutesLanes(const ResidentOwnerGrouping &a, unsigned rows)
{
    auto *const runtime = reinterpret_cast<DeviceMoELayerRuntimeView *>(a.runtime);
    const auto execution = runtime_execution_bank(runtime);
    if (execution > 1u) __trap();
    const auto &bank = runtime_placement_banks(runtime)[execution];
    const bool sharded = a.ownership == ResidentWholeExpertOwnership::LocalIntermediateShard;
    const auto projections = sharded ? DeviceMoEProjectionSet::IntermediateShard : DeviceMoEProjectionSet::CompleteExpert;
    const auto stride = gridDim.x * blockDim.x;
    const auto lane = threadIdx.x & 31u;
    const auto warpFirst = blockIdx.x * blockDim.x + threadIdx.x - lane;
    const auto live = rows * static_cast<unsigned>(a.topK);
    const int participant = static_cast<int>(runtime->participant_id);
    // Use the writer bank of the original request, including its quarantine
    // bit. Epoch retirement cannot rebind the writer until this grid joins.
    if (a.demand != MoEGroupedPlanDemand::None && a.demand != MoEGroupedPlanDemand::OrdinaryPrefill) __trap();
    const bool recordDemand = a.demand == MoEGroupedPlanDemand::OrdinaryPrefill && runtime_histogram_admits_rows(*runtime);
    auto *const selected = recordDemand ? runtime_selected_histogram(*runtime, 1u) : nullptr;
    auto *const executed = recordDemand ? runtime_local_histogram(*runtime, 1u) : nullptr;
    if (recordDemand && (!selected || !executed)) __trap();
    // Every lane of a warp takes the same number of trips: the bound is tested
    // on the warp's first slot, and each lane's own slot is a predicate inside.
    // With a per-lane bound, lanes without a slot left this loop while their
    // peers were still counting. The loop holds atomics, so the compiler
    // yields in it, and on SM90 the relocatable return then handed a split
    // warp to the caller's aligned barrier (divergent-warp barrier error and
    // CUDA 719 in the scatter validation). Each thread visits the same slots.
    for (auto base = warpFirst; base < live; base += stride)
    {
        const auto slot = base + lane;
        if (slot < live)
        {
            const int e = static_cast<int>(a.ids[slot]);
            if (e < 0 || e >= a.experts || static_cast<float>(e) != a.ids[slot]) __trap();
            int owner;
            if (sharded)
            {
                const auto original = residentIntermediateRow<InlineTrap>(runtime, bank, e);
                if (original.disposition == MoEIntermediateShardRowDisposition::Invalid) __trap();
                owner = original.participant;
            }
            else
                owner = a.ownership == ResidentWholeExpertOwnership::FullyReplicated ? participant : runtime_expert_owner(bank, e);
            // A CPU expert's original descriptor has no owner in the homogeneous
            // CUDA domain. Its complete cross-domain owner is the epoch-bound
            // outbound ticket, not an invented GPU participant.
            if (owner < -1 || (owner == -1 && a.ownership != ResidentWholeExpertOwnership::AcquiredRuntimeOwnerWithHostedMembers) ||
                (owner >= 0 && static_cast<unsigned>(owner) >= runtime->participant_count)) __trap();
            const bool local = owner == participant;
            if (local && !prefill_static_local_runtime_ready<InlineTrap>(runtime, e, a.experts, projections)) __trap();
            runtime->route_expert_ids[slot] = e;
            runtime->route_weights[slot] = local ? a.weights[slot] : 0.0f;
            runtime->route_participant_ids[slot] = owner;
            a.originalToGrouped[slot] = -1;
            // Integer counts commute; the next phase still scatters each expert's
            // routes in their original ascending slot order, independent of CTA arrival.
            if (local) atomicAdd(runtime->expert_counts + e, 1);
            if (recordDemand)
            {
                atomicAdd(reinterpret_cast<unsigned long long *>(selected + e), 1ull);
                if (local) atomicAdd(reinterpret_cast<unsigned long long *>(executed + e), 1ull);
            }
        }
    }
}

__device__ __forceinline__ void publishCountedResidentDescriptors(const ResidentOwnerGrouping &a,
    const DeviceMoEPlacementBankView &bank, unsigned expert, unsigned localBit)
{
    const auto &desc = bank.experts[expert];
    const bool sharded = a.ownership == ResidentWholeExpertOwnership::LocalIntermediateShard;
    const auto projections = sharded ? DeviceMoEProjectionSet::IntermediateShard : DeviceMoEProjectionSet::CompleteExpert;
    // F-shard membership was authenticated by the original closed-family
    // selector. Unlike a complete-expert replica, it has no resident bit.
    if (!bank.local_compute_mask[expert] || (!sharded && !(bank.resident_participant_mask[expert] & localBit)) ||
        desc.local_slot < 0 || desc.weight_format != a.format ||
        !deviceMoEExpertProjectionReady(desc, projections)) __trap();
    if (a.format == DeviceMoEWeightFormat::NativeQuantised)
    {
        static_cast<DeviceNativeQuantisedMatrixDesc *>(a.gate)[expert] = desc.gate;
        static_cast<DeviceNativeQuantisedMatrixDesc *>(a.up)[expert] = desc.up;
        static_cast<DeviceNativeQuantisedMatrixDesc *>(a.down)[expert] = desc.down;
    }
    else
    {
        static_cast<DeviceMoEFloatingMatrixDesc *>(a.gate)[expert] = desc.floating_gate;
        static_cast<DeviceMoEFloatingMatrixDesc *>(a.up)[expert] = desc.floating_up;
        static_cast<DeviceMoEFloatingMatrixDesc *>(a.down)[expert] = desc.floating_down;
    }
}

__device__ __forceinline__ void publishResidentOwnerDescriptors(const ResidentOwnerGrouping &a, unsigned expert)
{
    const auto *const runtime = reinterpret_cast<const DeviceMoELayerRuntimeView *>(a.runtime);
    const auto execution = runtime_execution_bank(runtime);
    if (execution > 1u || expert >= static_cast<unsigned>(a.experts) || !runtime->expert_counts[expert]) __trap();
    publishCountedResidentDescriptors(a, runtime_placement_banks(runtime)[execution], expert,
        1u << runtime->participant_id);
}
}

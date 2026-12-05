/**
 * @file ROCmResidentDecodeRoutes.cuh
 * @brief Device-local decode route planning for a resident whole-expert HIP region.
 *
 * Selected model routes already exist in the original FP32 router planes.
 * The device acquires its original placement bank and publishes the usual
 * local-only exact IDs and weighted routes into its runtime. The resident view
 * borrows only those live slots; it does not allocate another descriptor bank.
 */
#pragma once

#include "execution/config/RoutedExpertPolicy.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/rocm/moe/ROCmResidentOwnerGrouping.cuh"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace llaminar2::rocm::moe
{
    /** @brief Exact consumer policy declared independently of the current expert owners. */
    enum class ResidentDecodePeer : std::uint8_t { DeviceOnly, ColocatedCPU };

    /** @brief Original placement and FP32 selected top-k owner for one exact ordinary decode row. */
    struct ResidentDecodeRoutes
    {
        ::llaminar2::DeviceMoELayerRuntime *runtime;
        const float *ids, *weights;
        int experts, topK;
        RoutedExpertRowExecutionPolicy ownership;
        ResidentDecodePeer peer;
        bool publishHistogram;
        ::llaminar2::DeviceMoEWeightFormat expectedFormat =
            ::llaminar2::DeviceMoEWeightFormat::NativeQuantised; ///< Cold-proven original projection encoding.
    };

    /** @brief Existing ordered expert projection coordinate; no mutable table is copied. */
    enum class ResidentDecodeProjection : std::uint8_t { Gate, Up, Down };

    /** @brief Resolve the placement bank this exact decode row was admitted under. */
    __device__ __forceinline__ std::uint32_t residentDecodeBank(const native_runtime_abi::DeviceMoELayerRuntimeView *runtime,
        int experts, int topK)
    {
        if (!runtime || runtime->intermediate_shard.enabled() ||
            runtime->participant_id >= runtime->participant_count ||
            experts <= 0 || experts > native_runtime_abi::kDeviceMoEMaxExperts ||
            topK <= 0 || topK > native_runtime_abi::kDeviceMoEMaxTopK || topK > experts
            || runtime->top_k != static_cast<std::uint32_t>(topK) || runtime->expert_count != static_cast<std::uint32_t>(experts))
            __builtin_trap();
        const auto bank = residentRuntimeExecutionBank(runtime);
        if (bank > 1u) __builtin_trap();
        return bank;
    }

    /** @brief Publish the ordinary decode local ID/weight and assignment banks. */
    __device__ __forceinline__ void publishResidentDecodeRoutePlan(const ResidentDecodeRoutes &routes)
    {
        const auto slot = static_cast<int>(threadIdx.x);
        if (slot >= routes.topK) return;
        auto *const runtime = reinterpret_cast<native_runtime_abi::DeviceMoELayerRuntimeView *>(routes.runtime);
        const auto index = residentDecodeBank(runtime, routes.experts, routes.topK);
        if (!routes.ids || !routes.weights || !runtime->route_participant_ids ||
            (routes.ownership != RoutedExpertRowExecutionPolicy::FullyReplicatedLocal &&
             routes.ownership != RoutedExpertRowExecutionPolicy::ParticipantAssigned) ||
            (routes.peer != ResidentDecodePeer::DeviceOnly && routes.peer != ResidentDecodePeer::ColocatedCPU))
            __builtin_trap();
        const auto &bank = residentRuntimePlacementBanks(runtime)[index];
        const auto value = routes.ids[slot];
        if (!(value >= 0.f && value < static_cast<float>(routes.experts))) __builtin_trap();
        const int id = static_cast<int>(value);
        if (value != static_cast<float>(id)) __builtin_trap();
        const auto participant = static_cast<int>(runtime->participant_id);
        const int assigned = routes.ownership == RoutedExpertRowExecutionPolicy::FullyReplicatedLocal
            ? participant : residentRuntimeExpertOwner(bank, id);
        const bool local = assigned == participant;
        if ((!local && (routes.peer != ResidentDecodePeer::ColocatedCPU || assigned != -1)) ||
            (routes.ownership == RoutedExpertRowExecutionPolicy::ParticipantAssigned && bank.multi_resident_expert_count != 0u))
            __builtin_trap();
        if (local)
        {
            const auto &w = bank.experts[id];
            if (!bank.local_compute_mask[id] ||
                !(bank.resident_participant_mask[id] & (1u << runtime->participant_id)) ||
                w.local_slot < 0 || w.weight_format != ::llaminar2::DeviceMoEWeightFormat::NativeQuantised ||
                !::llaminar2::deviceMoEExpertProjectionReady(w, ::llaminar2::DeviceMoEProjectionSet::CompleteExpert))
                __builtin_trap();
        }
        runtime->topk_expert_ids[slot] = local ? id : -1;
        runtime->topk_weights[slot] = local ? routes.weights[slot] : 0.0f;
        runtime->route_participant_ids[slot] = assigned;
        if (routes.publishHistogram && runtime->runtime_histogram_banks)
        {
            const std::uint32_t bank_id = runtime->runtime_histogram_active_bank
                ? *runtime->runtime_histogram_active_bank & moe_runtime_abi::kHistogramWriterBankMask : 0u;
            auto &hist = runtime->runtime_histogram_banks[bank_id];
            atomicAdd(reinterpret_cast<unsigned long long *>(&hist.selected[0u][id]), 1ull);
            if (local) atomicAdd(reinterpret_cast<unsigned long long *>(&hist.local[0u][id]), 1ull);
        }
    }

    /** @brief Borrow the original runtime's joined local-only top-k ID plane. */
    __device__ __forceinline__ const int *residentDecodeLocalSlotIds(const ResidentDecodeRoutes &routes)
    {
        const auto *const runtime = reinterpret_cast<const native_runtime_abi::DeviceMoELayerRuntimeView *>(routes.runtime);
        if (!runtime || routes.topK <= 0 || routes.topK > native_runtime_abi::kDeviceMoEMaxTopK) __builtin_trap();
        return runtime->topk_expert_ids;
    }

    /** @brief Form a mask of actual local routes in original slot order. */
    __device__ __forceinline__ unsigned residentDecodeLocalSlots(const ResidentDecodeRoutes &routes)
    {
        const auto *ids = residentDecodeLocalSlotIds(routes);
        const auto lane = static_cast<int>(threadIdx.x & 31u);
        // The parent owns reconvergence at the warp ballot. The linked
        // helper only resolves the original runtime plane.
        return __ballot_sync(0xffffffffffffffffull, lane < routes.topK && ids[lane] >= 0);
    }

    /** @brief Borrow an exact native projection descriptor from the acquired bank. */
    __device__ __forceinline__ const DeviceNativeQuantisedMatrixDesc *residentDecodeLocalProjection(
        const ResidentDecodeRoutes &routes, int slot, ResidentDecodeProjection projection)
    {
        const auto *const runtime = reinterpret_cast<const native_runtime_abi::DeviceMoELayerRuntimeView *>(routes.runtime);
        const auto index = residentDecodeBank(runtime, routes.experts, routes.topK);
        if (slot < 0 || slot >= routes.topK) __builtin_trap();
        const int id = runtime->topk_expert_ids[slot];
        if (id < 0 || id >= routes.experts) __builtin_trap();
        const auto &w = residentRuntimePlacementBanks(runtime)[index].experts[id];
        switch (projection)
        {
        case ResidentDecodeProjection::Gate: return &w.gate;
        case ResidentDecodeProjection::Up: return &w.up;
        case ResidentDecodeProjection::Down: return &w.down;
        }
        __builtin_trap();
        return nullptr;
    }

    /**
     * @brief Borrow an original floating projection; do not materialize a second live descriptor table.
     * @param routes Original whole-expert runtime and its sealed floating format.
     * @param slot Live local original router coordinate, after route publication.
     * @param projection Gate, Up or Down view in the acquired placement generation.
     * @return Stable typed floating descriptor, valid until the parent retires the epoch.
     */
    __device__ __forceinline__ const DeviceMoEFloatingMatrixDesc *residentDecodeLocalFloatingProjection(
        const ResidentDecodeRoutes &routes, int slot, ResidentDecodeProjection projection)
    {
        const auto *const runtime = reinterpret_cast<const native_runtime_abi::DeviceMoELayerRuntimeView *>(routes.runtime);
        const auto index = residentDecodeBank(runtime, routes.experts, routes.topK);
        if (slot < 0 || slot >= routes.topK) __builtin_trap();
        const int id = runtime->topk_expert_ids[slot];
        if (id < 0 || id >= routes.experts) __builtin_trap();
        const auto &w = residentRuntimePlacementBanks(runtime)[index].experts[id];
        if (!::llaminar2::deviceMoEWeightFormatIsFloating(w.weight_format)) __builtin_trap();
        switch (projection)
        {
        case ResidentDecodeProjection::Gate: return &w.floating_gate;
        case ResidentDecodeProjection::Up: return &w.floating_up;
        case ResidentDecodeProjection::Down: return &w.floating_down;
        }
        __builtin_trap();
        return nullptr;
    }
} // namespace llaminar2::rocm::moe

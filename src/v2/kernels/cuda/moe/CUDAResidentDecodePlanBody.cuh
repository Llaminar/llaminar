/** @file CUDAResidentDecodePlanBody.cuh
 * @brief Checked, participant-local route publication shared by the relocatable
 * decode bridge and inlined persistent post-attention programs.
 *
 * The inlined program preserves the kernel argument's address space across the
 * placement walk. Do not retain a placement pointer across grid replays: both
 * the ledger and the active epoch are owned by this invocation's runtime.
 */
#pragma once
#include "CUDAMoEKernelsCommon.cuh"
#include "CUDAResidentDecodeRoutes.cuh"

namespace llaminar2::cuda::moe::plan_body
{
    /** @brief Resolve only the retained original execution bank, trap without a diagnostic call frame. */
    __device__ __forceinline__ std::uint32_t residentDecodeBank(const DeviceMoELayerRuntimeView *runtime,
        int experts, int topK, RoutedExpertRowExecutionPolicy role)
    {
        if (!runtime || runtime->intermediate_shard.enabled() != (role == RoutedExpertRowExecutionPolicy::IntermediateShardLocal) ||
            runtime->participant_id >= runtime->participant_count ||
            !runtime_participant_bit(runtime->participant_id) || experts <= 0 || experts > kDeviceMoEMaxExperts ||
            topK <= 0 || topK > kMaxTopK || topK > experts) __trap();
        const auto bank = runtime_execution_bank(runtime);
        if (!runtime_shape_ok(runtime, bank, experts, topK)) __trap();
        return bank;
    }

    /** @brief A selected descriptor occupies 30 aligned eight-byte words. Each warp
     * owns its private slice until it retires the last payload validation load.
     * This tile overlays the retired score tournament, never the active ledger.
     */
    struct DescriptorTile
    {
        alignas(DeviceMoEExpertDescriptorView) unsigned char bytes[8][sizeof(DeviceMoEExpertDescriptorView)];
    };
    static_assert(std::is_trivially_copyable_v<DeviceMoEExpertDescriptorView> &&
                  alignof(DeviceMoEExpertDescriptorView) >= 8 && sizeof(DeviceMoEExpertDescriptorView) == 240);

    /** @brief Present only the selected entry to the original checked selector.
     * Ownership masks, route targets and bank bounds always come from the same
     * live placement bank; never substitute a host-captured epoch or slot.
     */
    struct SelectedBank
    {
        struct Single
        {
            int id;
            const DeviceMoEExpertDescriptorView &row;
            __device__ __forceinline__ const DeviceMoEExpertDescriptorView &operator[](int requested) const
            {
                if (requested != id) __trap();
                return row;
            }
        } experts;
        const uint8_t *local_compute_mask, *replica_role;
        const uint32_t *resident_participant_mask;
        const int32_t *overlay_route_participant;
        uint32_t expert_count;
    };

    /** @brief Read-only placement and ledger destinations held by this invocation's epoch ticket.
     * Only the router CTA acquires these fields, concurrently with the independent HC mixer.
     * No selected expert, route weight or histogram is read until ranking has finished.
     */
    struct AcquiredBank
    {
        const DeviceMoEPlacementBankView *source;
        int32_t *owners;
        int participant;
        uint32_t experts;
    };

    static __device__ __forceinline__ AcquiredBank acquire(const ResidentDecodeRoutes &routes)
    {
        auto *const runtime = reinterpret_cast<DeviceMoELayerRuntimeView *>(routes.runtime);
        const auto index = residentDecodeBank(runtime, routes.experts, routes.topK, routes.ownership);
        const bool sharded = routes.ownership == RoutedExpertRowExecutionPolicy::IntermediateShardLocal;
        if (!routes.ids || !routes.weights || !runtime_route_assignment_ledger_ok(runtime, routes.topK) ||
            (routes.ownership != RoutedExpertRowExecutionPolicy::FullyReplicatedLocal &&
             routes.ownership != RoutedExpertRowExecutionPolicy::ParticipantAssigned && !sharded) ||
            (sharded && (routes.peer == ResidentDecodePeer::ColocatedCPU || routes.publishHistogram)) ||
            (routes.peer != ResidentDecodePeer::DeviceOnly && routes.peer != ResidentDecodePeer::ColocatedCPU &&
                !(sharded && routes.peer == ResidentDecodePeer::MappedShard))) __trap();
        const auto *banks = runtime_placement_banks(runtime);
        if (!banks) __trap();
        return {banks + index, runtime->route_participant_ids, static_cast<int>(runtime->participant_id),
                banks[index].expert_count};
    }

    /** @brief Validate one selected slot and publish its owner. The enclosing CTA must join before consumption. */
    template <bool Staged, class Emit>
    static __device__ __forceinline__ void publishOne(const ResidentDecodeRoutes &routes, const AcquiredBank &held,
                                                      int slot, DescriptorTile *tile, Emit emit)
    {
        auto *const runtime = reinterpret_cast<DeviceMoELayerRuntimeView *>(routes.runtime);
        const bool sharded = routes.ownership == RoutedExpertRowExecutionPolicy::IntermediateShardLocal;
        const auto &source = *held.source;
        const auto value = routes.ids[slot];
        if (!(value >= 0.f && value < static_cast<float>(routes.experts))) __trap();
        const int id = static_cast<int>(value);
        if (value != static_cast<float>(id)) __trap();
        const auto participant = held.participant;
        const DeviceMoEExpertDescriptorView *descriptor = &source.experts[id];
        if constexpr (Staged)
        {
            // All-local decode only. No lane follows any weight pointer. Copy
            // each eight-byte descriptor sector once, then evaluate the exact
            // short-circuit predicates from warp-private shared memory.
            if (routes.peer != ResidentDecodePeer::DeviceOnly) __trap();
            const unsigned lane = threadIdx.x & 31u;
            auto *const dst = tile->bytes[threadIdx.x >> 5];
            if (lane < sizeof(*descriptor) / 8)
                __builtin_memcpy(dst + 8 * lane, reinterpret_cast<const unsigned char *>(descriptor) + 8 * lane, 8);
            __syncwarp();
            if (lane) return;
            descriptor = reinterpret_cast<const DeviceMoEExpertDescriptorView *>(dst);
        }
        const SelectedBank bank{{id, *descriptor}, source.local_compute_mask, source.replica_role,
                                source.resident_participant_mask, source.overlay_route_participant, held.experts};
        int assigned;
        if (sharded)
        {
            // Checked membership includes local mask, payload readiness and all
            // projection dimensions. Never touch a remote fragment's weights.
            const auto row = selectMoEIntermediateShardRow(runtime->intermediate_shard, bank, id, participant);
            if (row.disposition != MoEIntermediateShardRowDisposition::Local &&
                !(routes.peer == ResidentDecodePeer::MappedShard && row.disposition == MoEIntermediateShardRowDisposition::Remote)) __trap();
            assigned = row.participant;
        }
        else assigned = routes.ownership == RoutedExpertRowExecutionPolicy::FullyReplicatedLocal
            ? participant : descriptor->owner_participant;
        const bool local = assigned == participant;
        if ((!local && (routes.peer == ResidentDecodePeer::DeviceOnly || assigned != -1)) ||
            (routes.ownership == RoutedExpertRowExecutionPolicy::ParticipantAssigned &&
             runtime_multi_resident_expert_count(source) != 0u)) __trap();
        if (local)
        {
            const auto &w = bank.experts[id];
            if (w.weight_format != routes.expectedFormat) __trap();
            if (!sharded && (!bank.local_compute_mask[id] ||
                !(bank.resident_participant_mask[id] & runtime_participant_bit(participant)) || w.local_slot < 0 ||
                !deviceMoEExpertProjectionReady(w, DeviceMoEProjectionSet::CompleteExpert))) __trap();
        }
        // Publish the original address only. The staged copy retires with
        // this warp, so its address must not escape to the next grid phase.
        if constexpr (Staged) emit(slot, &source.experts[id], descriptor->down);
        runtime->topk_expert_ids[slot] = local ? id : -1;
        runtime->topk_weights[slot] = local ? routes.weights[slot] : 0.0f;
        held.owners[slot] = assigned;
        if (routes.publishHistogram && runtime_histogram_admits_rows(*runtime))
        {
            auto *const selected = runtime_selected_histogram(*runtime, 0u);
            auto *const executed = runtime_local_histogram(*runtime, 0u);
            if (!selected || !executed) __trap();
            atomicAdd(reinterpret_cast<unsigned long long *>(selected + id), 1ull);
            if (local) atomicAdd(reinterpret_cast<unsigned long long *>(executed + id), 1ull);
        }
    }

    /** @brief Relocatable and mapped programs consume the original bank directly. */
    static __device__ __forceinline__ void publishLanes(const ResidentDecodeRoutes &routes)
    {
        const int slot = threadIdx.x;
        if (slot < routes.topK) publishOne<false>(routes, acquire(routes), slot, nullptr, nullptr);
    }

    /** @brief One warp per live slot, reusing only that warp's descriptor tile. */
    template <class Emit>
    static __device__ __forceinline__ void publishWarps(const ResidentDecodeRoutes &routes, const AcquiredBank &held,
                                                        DescriptorTile &tile, Emit emit)
    {
        if (blockDim.x != 256 || routes.topK <= 0 || routes.topK > kMaxTopK) __trap();
        for (int slot = threadIdx.x >> 5; slot < routes.topK; slot += 8)
        {
            publishOne<true>(routes, held, slot, &tile, emit);
            __syncwarp();
        }
    }

}

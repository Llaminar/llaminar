/**
 * @file CUDAMappedOverlayInlineProtocol.cuh
 * @brief Compact `__noinline__` CUDA device protocol helpers for inline Region-1
 *        multi-lane DispatchPackBatch and non-root peer NodeLocalRoutePublish.
 *
 * Implements the exact byte-for-byte ABI contract of `MoEOverlayActivationPacketABI.h`,
 * `MoEOverlayNativeInvocationABI.h`, and `MoEOverlayNodeLocalRouteExchangeABI.h` without
 * pulling unrelated `__global__` kernels into per-codebook megakernel shard TUs.
 * All scratch aliases the caller's existing CTA shared-memory union (`>= 20 KB`), adding
 * 0 bytes of shared memory and 0 registers to hot MMA/DP4A compute loops.
 */
#pragma once

#include "execution/moe/MoEOverlayActivationAdmissionPublication.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoEOverlayNativeInvocationABI.h"
#include "execution/moe/MoEOverlayNodeLocalRouteExchangeABI.h"
#include "execution/moe/MoEOverlaySharedDispatchSelection.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.h"

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::protocol
{
    template <typename Enum>
    __device__ __forceinline__ std::uint32_t rawU32(Enum value) noexcept
    {
        return static_cast<std::uint32_t>(value);
    }

    template <typename Value>
    __device__ __forceinline__ Value ldPeer(const Value *address) noexcept
    {
#if defined(__CUDA_ARCH__)
        return __ldcv(address);
#else
        return *address;
#endif
    }

    __device__ __forceinline__ std::uint64_t ldSysAcq64(const std::uint64_t *address) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> ref(*const_cast<std::uint64_t *>(address));
        return ref.load(::cuda::memory_order_acquire);
#else
        return *address;
#endif
    }

    __device__ __forceinline__ std::uint32_t ldSysAcq32(const std::uint32_t *address) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system> ref(*const_cast<std::uint32_t *>(address));
        return ref.load(::cuda::memory_order_acquire);
#else
        return *address;
#endif
    }

    __device__ __forceinline__ std::uint64_t ldSysRelx64(const std::uint64_t *address) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> ref(*const_cast<std::uint64_t *>(address));
        return ref.load(::cuda::memory_order_relaxed);
#else
        return *address;
#endif
    }

    __device__ __forceinline__ void stSysRel64(std::uint64_t *address, std::uint64_t value) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> ref(*address);
        ref.store(value, ::cuda::memory_order_release);
#else
        *address = value;
#endif
    }

    __device__ __forceinline__ void stSysRelx64(std::uint64_t *address, std::uint64_t value) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> ref(*address);
        ref.store(value, ::cuda::memory_order_relaxed);
#else
        *address = value;
#endif
    }

    __device__ __forceinline__ bool casSys32(
        std::uint32_t *address, std::uint32_t expected, std::uint32_t desired) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint32_t, ::cuda::thread_scope_system> ref(*address);
        return ref.compare_exchange_strong(expected, desired, ::cuda::memory_order_acq_rel, ::cuda::memory_order_acquire);
#else
        if (*address != expected) return false;
        *address = desired;
        return true;
#endif
    }

    __device__ __forceinline__ bool casSys64(
        std::uint64_t *address, std::uint64_t expected, std::uint64_t desired) noexcept
    {
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_ref<std::uint64_t, ::cuda::thread_scope_system> ref(*address);
        return ref.compare_exchange_strong(expected, desired, ::cuda::memory_order_acq_rel, ::cuda::memory_order_acquire);
#else
        if (*address != expected) return false;
        *address = desired;
        return true;
#endif
    }

    __device__ __forceinline__ void waitSysAcq64(
        const MoEOverlayActivationTimelineWaitDeviceBinding &binding) noexcept
    {
        while (ldSysRelx64(binding.signal) < binding.value)
        {
#if defined(__CUDA_ARCH__)
            __nanosleep(64u);
#endif
        }
#if defined(__CUDA_ARCH__)
        ::cuda::atomic_thread_fence(::cuda::memory_order_acquire, ::cuda::thread_scope_system);
#endif
    }

    template <typename Record>
    __device__ __forceinline__ void snapshotPeerTo(Record *dst_record, const Record *src_record) noexcept
    {
        static_assert(sizeof(Record) % sizeof(std::uint64_t) == 0u);
        const auto *src = reinterpret_cast<const std::uint64_t *>(src_record);
        auto *dst = reinterpret_cast<std::uint64_t *>(dst_record);
#pragma unroll 1
        for (std::size_t i = 0u; i < sizeof(Record) / sizeof(std::uint64_t); ++i)
            dst[i] = ldPeer(src + i);
    }

    /** @brief Cooperative all-thread coalesced snapshot of a mapped peer struct into CTA SMEM (1 PCIe burst). */
    template <typename Record>
    __device__ __forceinline__ void snapshotPeerBlock(Record *dst_record, const Record *src_record) noexcept
    {
        static_assert(sizeof(Record) % sizeof(std::uint64_t) == 0u);
        constexpr std::uint32_t kWords = static_cast<std::uint32_t>(sizeof(Record) / sizeof(std::uint64_t));
        const auto *src = reinterpret_cast<const std::uint64_t *>(src_record);
        auto *dst = reinterpret_cast<std::uint64_t *>(dst_record);
        for (std::uint32_t i = threadIdx.x; i < kWords; i += blockDim.x)
            dst[i] = ldPeer(src + i);
    }

    /** @brief Cooperative all-thread coalesced write of a SMEM struct to mapped peer memory (1 PCIe burst). */
    template <typename Record>
    __device__ __forceinline__ void flushPeerBlock(Record *dst_record, const Record *src_record) noexcept
    {
        static_assert(sizeof(Record) % sizeof(std::uint64_t) == 0u);
        constexpr std::uint32_t kWords = static_cast<std::uint32_t>(sizeof(Record) / sizeof(std::uint64_t));
        const auto *src = reinterpret_cast<const std::uint64_t *>(src_record);
        auto *dst = reinterpret_cast<std::uint64_t *>(dst_record);
        for (std::uint32_t i = threadIdx.x; i < kWords; i += blockDim.x)
            dst[i] = src[i];
    }

    /** @brief Cooperative all-thread coalesced zero of a mapped peer struct. */
    template <typename Record>
    __device__ __forceinline__ void zeroPeerWordsBlock(Record *dst_record) noexcept
    {
        static_assert(sizeof(Record) % sizeof(std::uint64_t) == 0u);
        constexpr std::uint32_t kWords = static_cast<std::uint32_t>(sizeof(Record) / sizeof(std::uint64_t));
        auto *dst = reinterpret_cast<std::uint64_t *>(dst_record);
        for (std::uint32_t i = threadIdx.x; i < kWords; i += blockDim.x)
            dst[i] = 0u;
    }

    template <typename Record>
    __device__ __forceinline__ void zeroPeerWords(Record *dst_record) noexcept
    {
        static_assert(sizeof(Record) % sizeof(std::uint64_t) == 0u);
        auto *dst = reinterpret_cast<std::uint64_t *>(dst_record);
#pragma unroll 1
        for (std::size_t i = 0u; i < sizeof(Record) / sizeof(std::uint64_t); ++i)
            dst[i] = 0u;
    }

    __device__ __forceinline__ bool sameDigest(
        const MoEOverlayActivationDigest &a,
        const MoEOverlayActivationDigest &b) noexcept
    {
        return a.low == b.low && a.high == b.high;
    }

    __device__ __forceinline__ std::uint64_t admittedPhysicalRows(
        const MoEOverlayActivationEpochIdentity &id) noexcept
    {
        return static_cast<std::uint64_t>(id.request_count) *
               static_cast<std::uint64_t>(id.physical_rows_per_request);
    }

    __device__ __forceinline__ MoEOverlayRoutePlacementBankDeviceView selectBank(
        const MoEOverlayRoutePlacementDeviceBinding &placement,
        std::uint32_t bank) noexcept
    {
        return bank == 0u ? placement.banks[0] : placement.banks[1];
    }

    __device__ __forceinline__ void publishDispatchFailure(
        MoEOverlayActivationEpochControl *control,
        MoEOverlayActivationDeviceEpochGrant *grant,
        MoEOverlayActivationStatusCode code,
        std::uint32_t stage_ordinal,
        std::int32_t model_layer_index,
        std::uint64_t observed_timeline = 0u) noexcept
    {
        (void)stage_ordinal;
        if (grant && grant->state == rawU32(MoEOverlayActivationEndpointState::Aborted))
            return;
        if (grant)
        {
            grant->state = rawU32(MoEOverlayActivationEndpointState::Aborted);
            grant->code = rawU32(code);
        }
        if (!control)
            return;
        auto *status = &control->continuation_status;
        status->digest.low = ldPeer(&control->identity.digest.low);
        status->digest.high = ldPeer(&control->identity.digest.high);
        status->generation = ldPeer(&control->identity.epoch_generation);
        status->observed_timeline = observed_timeline;
        status->operation = rawU32(MoEOverlayActivationOperation::PublishDispatch);
        status->code = rawU32(code);
        status->last_model_layer = model_layer_index;
        status->failure_diagnostic = 0u;
        status->failure_auxiliary = 0u;
        status->last_consumed_stage = grant ? grant->last_consumed_stage : -1;
        status->last_published_stage = grant ? grant->last_published_stage : -1;
        status->published_payload_bytes = grant ? grant->published_payload_bytes : 0u;
        status->published_shared_hidden_bytes = grant ? grant->published_shared_hidden_bytes : 0u;
        status->published_live_rows = grant ? grant->published_live_rows : 0u;
        status->published_live_entries = grant ? grant->published_live_entries : 0u;
        status->published_stage_count = grant ? grant->published_stage_count : 0u;
        __threadfence_system();
        status->state = rawU32(MoEOverlayActivationEndpointState::Aborted);
    }

    __device__ __forceinline__ void publishDispatchSuccess(
        MoEOverlayActivationEpochControl *control,
        MoEOverlayActivationDeviceEpochGrant *grant,
        std::uint32_t stage_ordinal,
        std::int32_t model_layer_index,
        std::uint64_t timeline,
        std::uint64_t payload_bytes,
        std::uint64_t live_rows,
        std::uint64_t live_entries) noexcept
    {
        (void)model_layer_index;
        (void)timeline;
        if (!control || !grant)
            return;
        grant->code = rawU32(MoEOverlayActivationStatusCode::Success);
        grant->last_published_stage = static_cast<std::int32_t>(stage_ordinal);
        grant->published_payload_bytes += payload_bytes;
        grant->published_live_rows += live_rows;
        grant->published_live_entries += live_entries;
        ++grant->published_stage_count;
    }

    /**
     * @brief Pure-leaf Stage-0 admission wait and device-grant acquisition across lanes.
     *
     * Snapshots mapped peer structs into caller's CTA shared memory (`cta_smem`) so
     * thread-local register usage stays well below the 128-reg cooperative ceiling with 0B spills.
     */
    static __device__ __noinline__ void phaseMappedDispatchAcquireStage0(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        void *cta_smem) noexcept
    {
        struct Stage0Smem
        {
            MoEOverlayActivationChannelHeader channel;
            MoEOverlayActivationEpochIdentity identity;
            MoEOverlayActivationAdmissionControl admission;
            MoEOverlayActivationEndpointStatus status;
            std::uint64_t adm_tl;
            std::uint64_t previous_generation;
            std::uint32_t run_stage0;
            std::uint32_t loop_done;
            std::uint32_t ok_flag;
        };
        static_assert(sizeof(Stage0Smem) <= 11264u, "Stage0Smem must fit inside M=1 & multi-M CTA SMEM");
        auto &sm = *reinterpret_cast<Stage0Smem *>(cta_smem);
        const std::uint32_t cta_id = blockIdx.x;
        const std::uint32_t num_ctas = gridDim.x;

#pragma unroll 1
        for (std::uint32_t li = cta_id; li < lane_count; li += num_ctas)
        {
            const auto &desc = lanes[li];
            const auto &launch = desc.packet;
            if (threadIdx.x == 0u)
            {
                if (desc.has_admission_wait != 0u && desc.admission_wait.signal != nullptr)
                    waitSysAcq64(desc.admission_wait);
                sm.run_stage0 = (launch.stage_ordinal == 0u) ? 1u : 0u;
                sm.ok_flag = (launch.control != nullptr && launch.grant != nullptr && launch.physical_rows > 0) ? 1u : 0u;
                sm.loop_done = (sm.ok_flag != 0u) ? 0u : 1u;
                sm.previous_generation = (sm.ok_flag != 0u) ? launch.grant->generation : 0u;
            }
            __syncthreads();
            if (sm.run_stage0 == 0u)
                continue;

            auto *control = launch.control;
            auto *grant = launch.grant;
#pragma unroll 1
            while (sm.loop_done == 0u)
            {
                // Cooperative all-thread coalesced PCIe read of all 4 control records (~1 RTT instead of 64+ serial).
                if (threadIdx.x == 0u)
                    sm.adm_tl = ldSysAcq64(&control->admission.ready_signal);
                snapshotPeerBlock(&sm.channel, &control->channel);
                snapshotPeerBlock(&sm.identity, &control->identity);
                snapshotPeerBlock(&sm.admission, &control->admission);
                snapshotPeerBlock(&sm.status, &control->continuation_status);
                __syncthreads();

                if (threadIdx.x == 0u)
                {
                    const auto &l = lanes[li].packet;
                    auto *ctrl = l.control;
                    const bool current_pub = moeOverlayActivationAdmissionPublicationCurrent(
                        sm.identity.epoch_generation,
                        [&]() { return ldSysAcq64(&ctrl->identity.epoch_generation); },
                        [&]() { return ldSysAcq64(&ctrl->admission.ready_signal); });
                    const auto st = static_cast<MoEOverlayActivationEndpointState>(sm.status.state);
                    bool ctrl_ok =
                        sm.channel.magic == kMoEOverlayActivationMagic &&
                        sm.channel.abi_version == kMoEOverlayActivationABIVersion &&
                        sm.channel.channel_nonce != 0u &&
                        sm.channel.buffer_count == kMoEOverlayActivationBufferCount &&
                        sm.channel.stage_count != 0u &&
                        l.stage_ordinal < sm.channel.stage_count &&
                        sm.adm_tl == kMoEOverlayActivationAdmissionTimeline &&
                        sm.admission.ready_signal == kMoEOverlayActivationAdmissionTimeline &&
                        current_pub &&
                        sm.admission.state == rawU32(MoEOverlayActivationAdmissionState::Armed) &&
                        sm.identity.epoch_generation != 0u &&
                        sm.identity.stage_count == sm.channel.stage_count &&
                        sm.identity.lane_ordinal == sm.channel.lane_ordinal &&
                        sm.identity.return_role == sm.channel.return_role &&
                        sm.identity.cohort_target == sm.channel.cohort_target &&
                        moeOverlayActivationReturnRoleValid(sm.identity.return_role) &&
                        sm.identity.channel_nonce == sm.channel.channel_nonce &&
                        sm.identity.workspace_generation == sm.channel.workspace_generation &&
                        sm.identity.stage_manifest_digest == sm.channel.stage_manifest_digest &&
                        sm.identity.source_world_rank == sm.channel.source_world_rank &&
                        sm.identity.target_world_rank == sm.channel.target_world_rank &&
                        sm.identity.source_participant_id == sm.channel.source_participant_id &&
                        sm.identity.target_participant_id == sm.channel.target_participant_id &&
                        sm.identity.source_tier_priority == sm.channel.source_tier_priority &&
                        sm.identity.target_tier_priority == sm.channel.target_tier_priority &&
                        sm.identity.source_domain_ordinal == sm.channel.source_domain_ordinal &&
                        sm.identity.target_domain_ordinal == sm.channel.target_domain_ordinal &&
                        sm.identity.graph_role < 32u &&
                        (sm.channel.graph_role_mask & (std::uint32_t{1} << sm.identity.graph_role)) != 0u &&
                        admittedPhysicalRows(sm.identity) == static_cast<std::uint64_t>(l.physical_rows) &&
                        (l.target_participant_id < 0 ||
                         sm.channel.target_participant_id == l.target_participant_id) &&
                        sameDigest(sm.identity.digest, sm.admission.digest) &&
                        sameDigest(sm.status.digest, sm.identity.digest) &&
                        sm.status.generation == sm.identity.epoch_generation &&
                        (st == MoEOverlayActivationEndpointState::Armed ||
                         st == MoEOverlayActivationEndpointState::Active);
                    sm.run_stage0 = ctrl_ok ? 1u : 0u;
                }
                __syncthreads();

                if (threadIdx.x == 0u)
                {
                    bool ctrl_ok = (sm.run_stage0 != 0u);
                    if (ctrl_ok)
                        ctrl_ok = sameDigest(sm.identity.digest, moeOverlayActivationIdentityDigest(sm.identity));

                    if (ctrl_ok && sm.identity.epoch_generation > sm.previous_generation)
                    {
                        sm.loop_done = 1u;
                    }
                    else if (moeOverlayActivationAdmissionWaitAborted(
                                 ldSysAcq64(&lanes[li].packet.control->admission.ready_signal),
                                 [&]() { return ldSysAcq32(&lanes[li].packet.control->admission.state); }))
                    {
                        sm.ok_flag = 0u;
                        sm.loop_done = 1u;
                    }
                    else
                    {
#if defined(__CUDA_ARCH__)
                        __nanosleep(64u);
#endif
                    }
                }
                __syncthreads();
            }

            if (threadIdx.x == 0u)
            {
                bool ok = (sm.ok_flag != 0u);
                if (ok && !launch.placement.valid())
                    ok = false;

                if (ok)
                {
                    const std::uint64_t t_epoch = launch.placement.ticket->epoch;
                    const std::uint64_t t_sel = launch.placement.ticket->selector;
                    const std::uint32_t pbank = static_cast<std::uint32_t>(t_sel & 1u);
                    const std::uint64_t pgen = t_sel >> 1u;
                    const auto sbank = pbank < kDeviceMoEOverlayEpochBankCount
                        ? selectBank(launch.placement, pbank)
                        : MoEOverlayRoutePlacementBankDeviceView{};
                    if (t_epoch == 0u || t_epoch < sm.identity.placement_epoch_floor ||
                        pgen == 0u || pbank >= kDeviceMoEOverlayEpochBankCount ||
                        !sbank.valid() || static_cast<std::uint64_t>(*sbank.epoch) != t_epoch)
                    {
                        ok = false;
                    }
                    else
                    {
                        grant->digest = sm.identity.digest;
                        grant->generation = sm.identity.epoch_generation;
                        grant->placement_epoch = t_epoch;
                        grant->published_payload_bytes = 0u;
                        grant->published_live_rows = 0u;
                        grant->published_live_entries = 0u;
                        grant->published_stage_count = 0u;
                        grant->published_shared_hidden_bytes = 0u;
                        grant->live_rows = 0u;
                        grant->live_entries = 0u;
                        grant->stage_count = sm.identity.stage_count;
                        grant->physical_rows = launch.physical_rows;
                        grant->last_published_stage = -1;
                        grant->last_consumed_stage = -1;
                        grant->single_row_id = -1;
                        grant->endpoint = rawU32(MoEOverlayActivationEndpoint::Continuation);
                        grant->state = rawU32(MoEOverlayActivationEndpointState::Active);
                        grant->code = rawU32(MoEOverlayActivationStatusCode::Success);
                        grant->graph_role = static_cast<MoEOverlayInferenceGraphRole>(sm.identity.graph_role);
                        grant->original_slot_index = sm.identity.original_slot_index;
                        grant->channel_cohort_target = sm.identity.cohort_target;
                        grant->channel_return_role = sm.identity.return_role;
                    }
                }

                if (!ok && grant != nullptr && control != nullptr)
                {
                    publishDispatchFailure(
                        control, grant,
                        MoEOverlayActivationStatusCode::InvalidControl,
                        launch.stage_ordinal, launch.model_layer_index);
                }
            }
            __syncthreads();
        }
    }

    __device__ __forceinline__ bool nativeLaneAborted(const MoEOverlayActivationEpochControl *control) noexcept
    {
        if (ldSysAcq32(&control->admission.state) == rawU32(MoEOverlayActivationAdmissionState::Failed))
            return true;
        for (std::uint32_t bank = 0u; bank < kMoEOverlayActivationBufferCount; ++bank)
        {
            if (ldSysAcq64(&control->buffers[bank].dispatch_signal.value) == kMoEOverlayActivationAbortTimeline ||
                ldSysAcq64(&control->buffers[bank].return_signal.value) == kMoEOverlayActivationAbortTimeline)
                return true;
        }
        return false;
    }

    __device__ __forceinline__ void nativeAbortLane(
        MoEOverlayActivationEpochControl *control,
        MoEOverlayActivationStatusCode code) noexcept
    {
        const auto cur = ldSysAcq32(&control->admission.state);
        if (cur != rawU32(MoEOverlayActivationAdmissionState::Failed))
        {
            const auto old_code = ldSysAcq32(&control->admission.code);
            if (old_code == rawU32(MoEOverlayActivationStatusCode::Idle) ||
                old_code == rawU32(MoEOverlayActivationStatusCode::Success))
                (void)casSys32(&control->admission.code, old_code, rawU32(code));
            (void)casSys32(&control->admission.state, cur, rawU32(MoEOverlayActivationAdmissionState::Failed));
        }
        for (std::uint32_t bank = 0u; bank < kMoEOverlayActivationBufferCount; ++bank)
        {
            stSysRel64(&control->buffers[bank].dispatch_signal.value, kMoEOverlayActivationAbortTimeline);
            stSysRel64(&control->buffers[bank].return_signal.value, kMoEOverlayActivationAbortTimeline);
        }
        stSysRel64(&control->admission.ready_signal, kMoEOverlayActivationAbortTimeline);
    }

    __device__ __forceinline__ void nativeArmEndpoint(
        MoEOverlayActivationEndpointStatus &status,
        const MoEOverlayActivationEpochIdentity &id) noexcept
    {
        status.digest = id.digest;
        status.generation = id.epoch_generation;
        status.observed_timeline = 0u;
        status.state = rawU32(MoEOverlayActivationEndpointState::Armed);
        status.code = rawU32(MoEOverlayActivationStatusCode::Success);
        status.operation = rawU32(MoEOverlayActivationOperation::None);
        status.last_published_stage = -1;
        status.last_consumed_stage = -1;
        status.last_model_layer = -1;
        status.failure_diagnostic = 0u;
        status.failure_auxiliary = 0u;
        status.published_payload_bytes = 0u;
        status.published_live_rows = 0u;
        status.published_live_entries = 0u;
        status.published_stage_count = 0u;
        status.published_shared_hidden_bytes = 0u;
        status.payload_retired_generation = 0u;
    }

    struct BeginOriginalSmem
    {
        MoEOverlayActivationChannelHeader channel;
        MoEOverlayActivationEpochIdentity identity;
        std::uint64_t timeout_ns;
        std::uint64_t gen;
        std::int32_t phys_rows;
        std::uint32_t selected;
        std::uint32_t ok_flag;
        std::uint32_t abort_code;
    };
    static_assert(sizeof(BeginOriginalSmem) <= 11264u, "BeginOriginalSmem must fit inside M=1 & multi-M CTA SMEM");

    static __device__ __noinline__ void beginOriginalSelect(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t li,
        BeginOriginalSmem &sm) noexcept
    {
        if (threadIdx.x == 0u)
        {
            const auto &launch = lanes[li].begin_original;
            auto *control = launch.control;
            sm.selected = kMoEOverlayNativeInvocationNoSlot;
            sm.ok_flag = 0u;
            sm.abort_code = rawU32(MoEOverlayActivationStatusCode::Success);
            if (launch.valid() && !nativeLaneAborted(control))
            {
                const auto prev = launch.grant->generation;
                std::uint64_t next_gen = kMoEOverlayActivationMaxGeneration + 1u;
                const std::uint64_t chan_nonce = ldPeer(&control->channel.channel_nonce);
#pragma unroll 1
                for (std::uint32_t idx = 0u; idx < launch.original_invocations.original_slot_count; ++idx)
                {
                    const auto &slot = launch.original_invocations.original_slots[idx];
                    const auto gen = ldSysAcq64(&slot.published_generation);
                    if (gen == 0u || gen <= prev || gen >= next_gen) continue;
                    if (ldPeer(&slot.identity.channel_nonce) != chan_nonce) continue;
                    const auto rows = std::uint64_t(ldPeer(&slot.identity.request_count)) *
                                      ldPeer(&slot.identity.physical_rows_per_request);
                    if (rows != std::uint64_t(launch.physical_rows)) continue;
                    next_gen = gen;
                    sm.selected = idx;
                }
            }
            if (sm.selected == kMoEOverlayNativeInvocationNoSlot)
                sm.abort_code = rawU32(MoEOverlayActivationStatusCode::InvalidIdentity);
        }
        __syncthreads();

        if (sm.selected == kMoEOverlayNativeInvocationNoSlot)
            return;
    }

    static __device__ __noinline__ void beginOriginalSnapshotAndCheckRec(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t li,
        BeginOriginalSmem &sm) noexcept
    {
        if (sm.selected == kMoEOverlayNativeInvocationNoSlot)
            return;

        {
            const auto &l = lanes[li].begin_original;
            const auto *rec = l.original_invocations.original_slots + sm.selected;
            snapshotPeerBlock(&sm.identity, &rec->identity);
            snapshotPeerBlock(&sm.channel, &l.control->channel);
        }
        __syncthreads();

        if (threadIdx.x == 0u)
        {
            const auto &l = lanes[li].begin_original;
            const auto *rec = l.original_invocations.original_slots + sm.selected;
            sm.gen = ldSysAcq64(&rec->published_generation);
            sm.phys_rows = l.physical_rows;
            sm.timeout_ns = rec->timeout_not_before_ns;
            const bool ok =
                rec->abi_version == kMoEOverlayNativeInvocationABIVersion &&
                rec->reserved == 0u &&
                rec->original_slot_index == sm.selected &&
                sm.identity.original_slot_index == sm.selected &&
                sm.identity.stage_count == l.retained_stage_count &&
                sm.timeout_ns != 0u &&
                ldSysAcq64(&rec->cancelled_generation) == 0u;
            sm.ok_flag = ok ? 1u : 0u;
        }
        __syncthreads();

        if (threadIdx.x == 0u && sm.ok_flag != 0u)
        {
            const auto &identity = sm.identity;
            const auto &channel = sm.channel;
            const std::uint64_t published_generation = sm.gen;
            const std::int32_t physical_rows = sm.phys_rows;
            const bool bad =
                channel.abi_version != kMoEOverlayActivationABIVersion ||
                channel.buffer_count != kMoEOverlayActivationBufferCount ||
                channel.channel_nonce == 0u || channel.workspace_generation == 0u ||
                channel.stage_manifest_digest == 0u ||
                physical_rows <= 0 || published_generation == 0u ||
                published_generation != identity.epoch_generation ||
                identity.epoch_generation > kMoEOverlayActivationMaxGeneration ||
                identity.channel_nonce != channel.channel_nonce ||
                identity.workspace_generation != channel.workspace_generation ||
                identity.topology_fingerprint_low != channel.topology_fingerprint_low ||
                identity.topology_fingerprint_high != channel.topology_fingerprint_high ||
                identity.stage_manifest_digest != channel.stage_manifest_digest ||
                identity.source_world_rank != channel.source_world_rank ||
                identity.target_world_rank != channel.target_world_rank ||
                identity.source_participant_id != channel.source_participant_id ||
                identity.target_participant_id != channel.target_participant_id ||
                identity.source_tier_priority != channel.source_tier_priority ||
                identity.target_tier_priority != channel.target_tier_priority ||
                identity.source_domain_ordinal != channel.source_domain_ordinal ||
                identity.target_domain_ordinal != channel.target_domain_ordinal ||
                identity.lane_ordinal != channel.lane_ordinal ||
                identity.return_role != channel.return_role ||
                identity.cohort_target != channel.cohort_target ||
                identity.stage_count != channel.stage_count || identity.stage_count == 0u ||
                identity.graph_role >= 32u ||
                (channel.graph_role_mask & (std::uint32_t{1} << identity.graph_role)) == 0u ||
                identity.request_generation == 0u || identity.command_id == 0u ||
                identity.request_count == 0u || identity.logical_rows_per_request == 0u ||
                identity.logical_rows_per_request > identity.physical_rows_per_request ||
                identity.physical_rows_per_request == 0u ||
                static_cast<std::uint64_t>(identity.request_count) * identity.physical_rows_per_request !=
                    static_cast<std::uint64_t>(physical_rows);
            if (bad)
                sm.ok_flag = 0u;
        }
        __syncthreads();
    }

    static __device__ __noinline__ void beginOriginalCheckDigest(
        BeginOriginalSmem &sm) noexcept
    {
        if (sm.selected == kMoEOverlayNativeInvocationNoSlot || sm.ok_flag == 0u)
            return;

        if (threadIdx.x == 0u)
        {
            const auto digest = moeOverlayActivationIdentityDigest(sm.identity);
            if (!sm.identity.digest.valid() ||
                sm.identity.digest.low != digest.low ||
                sm.identity.digest.high != digest.high)
            {
                sm.ok_flag = 0u;
            }
        }
        __syncthreads();
    }

    static __device__ __noinline__ void beginOriginalWaitAndClose(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t li,
        BeginOriginalSmem &sm) noexcept
    {
        if (sm.selected == kMoEOverlayNativeInvocationNoSlot || sm.ok_flag == 0u)
            return;

        if (threadIdx.x == 0u)
        {
            const auto &l = lanes[li].begin_original;
            auto *ctrl = l.control;
            const auto *rec = l.original_invocations.original_slots + sm.selected;
            const auto pg = l.grant->generation;
            bool ok = true;
            // Poll only the single blocking follower retirement word first while spinning (7x less PCIe traffic!).
#pragma unroll 1
            while (ok)
            {
                bool retired = false;
                if (pg == 0u)
                {
                    retired = (ldSysAcq64(&ctrl->identity.epoch_generation) == 0u);
                }
                else if (ldSysAcq64(&ctrl->follower_status.payload_retired_generation) == pg &&
                         ldSysAcq64(&ctrl->continuation_status.payload_retired_generation) == pg &&
                         ldSysAcq64(&ctrl->identity.epoch_generation) == pg)
                {
                    const auto stages = ldPeer(&ctrl->identity.stage_count);
                    retired = (stages != 0u);
#pragma unroll 1
                    for (std::uint32_t bank = 0u; retired && bank < kMoEOverlayActivationBufferCount; ++bank)
                    {
                        if (bank >= stages) continue;
                        auto last = stages - 1u;
                        if (moeOverlayActivationBufferIndex(last) != bank) --last;
                        const auto exp = moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(last));
                        if (ldSysAcq64(&ctrl->buffers[bank].dispatch_signal.value) != exp ||
                            ldSysAcq64(&ctrl->buffers[bank].return_signal.value) != exp)
                            retired = false;
                    }
                }
                if (retired)
                    break;
                if (nativeLaneAborted(ctrl) || ldSysAcq64(&rec->cancelled_generation) != 0u)
                {
                    ok = false;
                    break;
                }
#if defined(__CUDA_ARCH__)
                __nanosleep(64u);
#endif
            }
            if (ok)
            {
                const auto st = ldSysAcq32(&ctrl->admission.state);
                ok = moeOverlayNativeInvocationRearmStateAllowed(st) &&
                     casSys32(&ctrl->admission.state, st, rawU32(MoEOverlayActivationAdmissionState::Idle));
            }
            if (ok)
            {
                ok = closeMoEOverlayActivationAdmissionPublication(
                    [&]() { return ldSysAcq64(&ctrl->admission.ready_signal); },
                    [&](std::uint64_t expected, std::uint64_t desired) {
                        return casSys64(&ctrl->admission.ready_signal, expected, desired);
                    });
            }
            sm.ok_flag = ok ? 1u : 0u;
        }
        __syncthreads();
    }

    static __device__ __noinline__ void beginOriginalArmAndPublish(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t li,
        BeginOriginalSmem &sm) noexcept
    {
        if (sm.selected != kMoEOverlayNativeInvocationNoSlot)
        {
            if (sm.ok_flag != 0u)
            {
                {
                    auto *ctrl = lanes[li].begin_original.control;
#pragma unroll 1
                    for (std::uint32_t bank = 0u; bank < kMoEOverlayActivationBufferCount; ++bank)
                    {
                        zeroPeerWordsBlock(&ctrl->buffers[bank].dispatch_descriptor);
                        zeroPeerWordsBlock(&ctrl->buffers[bank].return_descriptor);
                    }
                    flushPeerBlock(&ctrl->identity, &sm.identity);
                }
                __syncthreads();

                if (threadIdx.x == 0u)
                {
                    auto *ctrl = lanes[li].begin_original.control;
#pragma unroll 1
                    for (std::uint32_t bank = 0u; bank < kMoEOverlayActivationBufferCount; ++bank)
                    {
                        stSysRel64(&ctrl->buffers[bank].dispatch_signal.value, 0u);
                        stSysRel64(&ctrl->buffers[bank].return_signal.value, 0u);
                    }
#pragma unroll 1
                    for (int ep = 0; ep < 2; ++ep)
                    {
                        auto *ep_status = (ep == 0)
                            ? &ctrl->continuation_status
                            : &ctrl->follower_status;
                        nativeArmEndpoint(*ep_status, sm.identity);
                    }
                    ctrl->admission.timeout_not_before_ns = sm.timeout_ns;
                    ctrl->admission.observed_timeout_ns = 0u;
                    ctrl->admission.digest = sm.identity.digest;
                    stSysRel64(&ctrl->admission.last_generation, sm.identity.epoch_generation);
                }
                __syncthreads();

                if (threadIdx.x == 0u)
                {
                    const auto &l = lanes[li].begin_original;
                    auto *ctrl = l.control;
                    const auto *rec = l.original_invocations.original_slots + sm.selected;
                    const auto code = ldSysAcq32(&ctrl->admission.code);
                    bool ok =
                        (code == rawU32(MoEOverlayActivationStatusCode::Idle) ||
                         code == rawU32(MoEOverlayActivationStatusCode::Success)) &&
                        casSys32(&ctrl->admission.code, code, rawU32(MoEOverlayActivationStatusCode::Success)) &&
                        ldSysAcq64(&rec->cancelled_generation) == 0u &&
                        casSys32(&ctrl->admission.state,
                                 rawU32(MoEOverlayActivationAdmissionState::Idle),
                                 rawU32(MoEOverlayActivationAdmissionState::Armed)) &&
                        publishMoEOverlayActivationAdmissionPublication(
                            [&](std::uint64_t expected, std::uint64_t desired) {
                                return casSys64(&ctrl->admission.ready_signal, expected, desired);
                            });
                    if (!ok)
                        sm.abort_code = rawU32(MoEOverlayActivationStatusCode::ExplicitAbort);
                }
            }
            else if (threadIdx.x == 0u)
            {
                sm.abort_code = rawU32(MoEOverlayActivationStatusCode::ExplicitAbort);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0u && sm.abort_code != rawU32(MoEOverlayActivationStatusCode::Success))
        {
            auto *ctrl = lanes[li].begin_original.control;
            if (ctrl != nullptr)
                nativeAbortLane(ctrl, static_cast<MoEOverlayActivationStatusCode>(sm.abort_code));
        }
        __syncthreads();
    }

    /** @brief Stage-0 OriginalNativeBegin across all remote lanes (leaf __noinline__ sub-steps, 0B stack/spills). */
    static __device__ __forceinline__ void phaseMappedDispatchBeginOriginal(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        void *cta_smem) noexcept
    {
        auto &sm = *reinterpret_cast<BeginOriginalSmem *>(cta_smem);
        const std::uint32_t num_ctas = gridDim.x;
#pragma unroll 1
        for (std::uint32_t li = blockIdx.x; li < lane_count; li += num_ctas)
        {
            if (lanes[li].has_begin_original == 0u)
                continue;
            beginOriginalSelect(lanes, li, sm);
            beginOriginalSnapshotAndCheckRec(lanes, li, sm);
            beginOriginalCheckDigest(sm);
            beginOriginalWaitAndClose(lanes, li, sm);
            beginOriginalArmAndPublish(lanes, li, sm);
        }
    }

    struct DispatchMetaSmem
    {
        std::int32_t row_ids[32];
        std::int32_t entry_offsets[33];
        std::int32_t expert_ids[512];
        float route_weights[512];
        std::int32_t orig_slots[512];
        std::int32_t compact_slots[512];
        std::uint8_t slot_match[512];
        MoEOverlayActivationPayloadDescriptor desc_buf;
        const std::int32_t *route_participants;
        std::int32_t active_rows;
        std::int32_t first_row;
        std::uint32_t bank;
        std::uint32_t compact_rows;
        std::uint32_t compact_entries;
        std::uint32_t header_ok;
        std::uint32_t slot_invalid;
        std::uint32_t ok_flag;
        std::uint32_t valid_flag;
    };
    static_assert(sizeof(DispatchMetaSmem) <= 11264u, "DispatchMetaSmem must fit inside M=1 & multi-M CTA SMEM");

    static __device__ __noinline__ void phaseMappedDispatchMetadataCheckHeader(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t li,
        DispatchMetaSmem &sm) noexcept
    {
        if (threadIdx.x == 0u)
        {
            const auto &launch = lanes[li].packet;
            sm.valid_flag = 0u;
            sm.header_ok = 0u;
            sm.slot_invalid = 0u;
            sm.compact_rows = 0u;
            sm.compact_entries = 0u;
            sm.active_rows = 0;
            sm.route_participants = nullptr;

            bool grant_ok = false;
            if (launch.control && launch.grant && launch.physical_rows > 0)
            {
                grant_ok =
                    launch.grant->digest.valid() && launch.grant->generation != 0u &&
                    launch.grant->placement_epoch != 0u &&
                    launch.grant->stage_count > launch.stage_ordinal &&
                    launch.grant->physical_rows == launch.physical_rows &&
                    launch.grant->endpoint == rawU32(MoEOverlayActivationEndpoint::Continuation) &&
                    launch.grant->graph_role != MoEOverlayInferenceGraphRole::None &&
                    launch.grant->state == rawU32(MoEOverlayActivationEndpointState::Active) &&
                    launch.grant->code == rawU32(MoEOverlayActivationStatusCode::Success);
            }
            const std::uint64_t pt_epoch = launch.placement.ticket ? launch.placement.ticket->epoch : 0u;
            const std::uint64_t pt_sel = launch.placement.ticket ? launch.placement.ticket->selector : 0u;
            const std::uint32_t pbank = static_cast<std::uint32_t>(pt_sel & 1u);
            const std::uint64_t pgen = pt_sel >> 1u;
            const auto sbank = pbank < kDeviceMoEOverlayEpochBankCount
                ? selectBank(launch.placement, pbank) : MoEOverlayRoutePlacementBankDeviceView{};
            if (!grant_ok || pt_epoch == 0u || pgen == 0u ||
                pt_epoch != launch.grant->placement_epoch ||
                launch.joint_route_target.cohortTarget() != launch.grant->channel_cohort_target ||
                launch.joint_route_target.enabled() !=
                    (launch.grant->channel_return_role !=
                     static_cast<std::uint32_t>(MoEOverlayActivationReturnRole::Ordinary)) ||
                pbank >= kDeviceMoEOverlayEpochBankCount || !sbank.valid() ||
                static_cast<std::uint64_t>(*sbank.epoch) != pt_epoch)
            {
                publishDispatchFailure(launch.control, launch.grant,
                    MoEOverlayActivationStatusCode::InvalidControl,
                    launch.stage_ordinal, launch.model_layer_index);
            }
            else
            {
                const std::int32_t expected_prev =
                    launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
                const std::int32_t active_rows =
                    launch.active_row_count_device ? *launch.active_row_count_device : launch.physical_rows;
                if (launch.grant->last_published_stage != expected_prev ||
                    (launch.stage_ordinal >= kMoEOverlayActivationBufferCount &&
                     launch.grant->last_consumed_stage <
                         static_cast<std::int32_t>(launch.stage_ordinal - kMoEOverlayActivationBufferCount)))
                {
                    publishDispatchFailure(launch.control, launch.grant,
                        MoEOverlayActivationStatusCode::OutOfOrder,
                        launch.stage_ordinal, launch.model_layer_index);
                }
                else if (active_rows < 0 || active_rows > launch.physical_rows ||
                         active_rows > kMaxVerifierRows || launch.packet.top_k > 32)
                {
                    publishDispatchFailure(launch.control, launch.grant,
                        MoEOverlayActivationStatusCode::PayloadMismatch,
                        launch.stage_ordinal, launch.model_layer_index);
                }
                else
                {
                    sm.route_participants = sbank.route_participants;
                    sm.active_rows = active_rows;
                    sm.header_ok = 1u;
                }
            }
        }
        __syncthreads();
    }

    static __device__ __noinline__ void phaseMappedDispatchMetadataCompact(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t li,
        DispatchMetaSmem &sm) noexcept
    {
        {
            const auto &launch = lanes[li].packet;
            const std::uint32_t total_slots = static_cast<std::uint32_t>(sm.active_rows * launch.packet.top_k);
            // All threads validate & classify every (row, slot) in parallel (total_slots <= 16*32 = 512).
#pragma unroll 1
            for (std::uint32_t rs = threadIdx.x; rs < total_slots; rs += blockDim.x)
            {
                const float ef = launch.route_expert_ids_fp32[rs];
                const float rw = launch.route_weights[rs];
                std::uint8_t matched = 0u;
                std::int32_t eid = -1;
                if (!isfinite(ef) || ef < 0.0f ||
                    ef >= static_cast<float>(launch.placement.expert_count) ||
                    truncf(ef) != ef || !isfinite(rw))
                {
                    atomicExch(&sm.slot_invalid, 1u);
                }
                else
                {
                    eid = static_cast<std::int32_t>(ef);
                    const std::int32_t rp = sm.route_participants[eid];
                    std::int32_t resolved_part = -1;
                    if (MoEOverlayRouteTarget::fromWord(rp).isCohort() &&
                        moeOverlayJointRouteWeightIsZero(rw))
                    {
                        resolved_part = -1;
                    }
                    else if (!launch.joint_route_target.resolve(eid, rp, &resolved_part))
                    {
                        atomicExch(&sm.slot_invalid, 1u);
                    }
                    else if (resolved_part == launch.target_participant_id)
                    {
                        matched = 1u;
                    }
                }
                sm.expert_ids[rs] = eid;
                sm.route_weights[rs] = rw;
                sm.slot_match[rs] = matched;
            }
        }
        __syncthreads();

        if (threadIdx.x == 0u)
        {
            const auto &l = lanes[li].packet;
            const std::int32_t active_rows = sm.active_rows;
            const std::int32_t top_k = l.packet.top_k;
            std::uint32_t crows = 0u;
            std::uint32_t centries = 0u;
            std::int32_t first_row = -1;
            bool ok = (sm.slot_invalid == 0u);
            sm.entry_offsets[0] = 0;

#pragma unroll 1
            for (std::int32_t row = 0; row < active_rows && ok; ++row)
            {
                const std::uint32_t row_begin = centries;
                const std::uint32_t base_rs = static_cast<std::uint32_t>(row * top_k);
#pragma unroll 1
                for (std::int32_t slot = 0; slot < top_k; ++slot)
                {
                    const std::uint32_t rs = base_rs + static_cast<std::uint32_t>(slot);
                    if (sm.slot_match[rs] == 0u)
                        continue;
                    if (centries >= l.packet.entry_capacity || centries >= 512u)
                    {
                        ok = false;
                        break;
                    }
                    // In-place compaction is strictly alias-safe because centries <= rs always.
                    sm.expert_ids[centries] = sm.expert_ids[rs];
                    sm.route_weights[centries] = sm.route_weights[rs];
                    sm.orig_slots[centries] = static_cast<std::int32_t>(rs);
                    sm.compact_slots[centries] = static_cast<std::int32_t>(
                        crows * static_cast<std::uint32_t>(top_k) + (centries - row_begin));
                    ++centries;
                }
                if (!ok) break;
                if (centries == row_begin) continue;
                if (crows >= l.packet.row_capacity || crows >= 32u)
                {
                    ok = false;
                    break;
                }
                if (crows == 0u) first_row = row;
                sm.row_ids[crows] = row;
                sm.entry_offsets[crows] = static_cast<std::int32_t>(row_begin);
                ++crows;
                sm.entry_offsets[crows] = static_cast<std::int32_t>(centries);
            }
            sm.compact_rows = crows;
            sm.compact_entries = centries;
            sm.first_row = first_row;
            sm.ok_flag = ok ? 1u : 0u;
        }
        __syncthreads();
    }

    static __device__ __noinline__ void phaseMappedDispatchMetadataFlush(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t li,
        DispatchMetaSmem &sm) noexcept
    {
        if (threadIdx.x == 0u)
        {
            const auto &launch = lanes[li].packet;
            if (sm.ok_flag == 0u)
            {
                publishDispatchFailure(launch.control, launch.grant,
                    MoEOverlayActivationStatusCode::PayloadMismatch,
                    launch.stage_ordinal, launch.model_layer_index);
            }
            else
            {
                const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
                    moeOverlayActivationBufferVisit(launch.stage_ordinal));
                const std::uint32_t bank = moeOverlayActivationBufferIndex(launch.stage_ordinal);
                if (timeline == 0u)
                {
                    publishDispatchFailure(launch.control, launch.grant,
                        MoEOverlayActivationStatusCode::StaleGeneration,
                        launch.stage_ordinal, launch.model_layer_index);
                }
                else
                {
                    const std::uint32_t crows = sm.compact_rows;
                    const std::uint32_t centries = sm.compact_entries;
                    launch.grant->live_rows = crows;
                    launch.grant->live_entries = centries;
                    launch.grant->single_row_id = (crows == 1u) ? sm.first_row : -1;
                    const std::uint64_t payload_bytes = moeOverlayDispatchPayloadBytes(
                        crows, centries, static_cast<std::uint32_t>(launch.packet.d_model));
                    sm.desc_buf = MoEOverlayActivationPayloadDescriptor{
                        .digest = launch.grant->digest,
                        .timeline = timeline,
                        .placement_epoch = launch.grant->placement_epoch,
                        .live_rows = crows,
                        .live_entries = centries,
                        .payload_bytes = payload_bytes,
                        .stage_ordinal = launch.stage_ordinal,
                        .model_layer_index = launch.model_layer_index,
                    };
                    sm.bank = bank;
                    publishDispatchSuccess(
                        launch.control, launch.grant,
                        launch.stage_ordinal, launch.model_layer_index,
                        timeline, payload_bytes, crows, centries);
                    sm.valid_flag = 1u;
                }
            }
        }
        __syncthreads();
        if (sm.valid_flag == 0u)
            return;

        // Coalesced mapped PCIe flush of dispatch_descriptor + row_ids, entry_offsets, and compact route arrays.
        {
            const auto &launch = lanes[li].packet;
            flushPeerBlock(&launch.control->buffers[sm.bank].dispatch_descriptor, &sm.desc_buf);
            if (threadIdx.x < sm.compact_rows)
                launch.packet.row_ids[threadIdx.x] = sm.row_ids[threadIdx.x];
            if (threadIdx.x <= sm.compact_rows)
                launch.packet.entry_offsets[threadIdx.x] = sm.entry_offsets[threadIdx.x];
            for (std::uint32_t e = threadIdx.x; e < sm.compact_entries; e += blockDim.x)
            {
                launch.packet.expert_ids[e] = sm.expert_ids[e];
                launch.packet.route_weights[e] = sm.route_weights[e];
                launch.packet.original_route_slots[e] = sm.orig_slots[e];
                launch.packet.compact_route_slots[e] = sm.compact_slots[e];
            }
        }
        __syncthreads();
    }

    /**
     * @brief Compact route metadata for every remote lane in parallel (1 CTA per lane).
     *
     * Calls leaf `__noinline__` sub-steps (0B stack/spills even under the 80-reg M=1 ABI).
     */
    static __device__ __forceinline__ void phaseMappedDispatchMetadata(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        void *cta_smem) noexcept
    {
        auto &sm = *reinterpret_cast<DispatchMetaSmem *>(cta_smem);
        const std::uint32_t cta_id = blockIdx.x;
        const std::uint32_t num_ctas = gridDim.x;

        bool wrote_mapped = false;
#pragma unroll 1
        for (std::uint32_t li = cta_id; li < lane_count; li += num_ctas)
        {
            phaseMappedDispatchMetadataCheckHeader(lanes, li, sm);
            if (sm.header_ok == 0u)
                continue;
            phaseMappedDispatchMetadataCompact(lanes, li, sm);
            phaseMappedDispatchMetadataFlush(lanes, li, sm);
            if (sm.valid_flag != 0u)
                wrote_mapped = true;
        }
        // Each CTA that wrote system-mapped PCIe metadata must flush at system scope before
        // `grid.sync()` so CTA 0's timeline release orders every CTA's writes under PTX MCM.
        if (wrote_mapped && threadIdx.x == 0u)
            __threadfence_system();
    }

    /**
     * @brief Compact and flush route metadata for ONE remote lane `li` on a dedicated CTA.
     *
     * Calls the existing pure-leaf `__noinline__` helpers (0B stack/spills) and issues a
     * system-scope fence when mapped PCIe bytes were written.
     */
    static __device__ __forceinline__ bool phaseMappedDispatchMetadataSingleLane(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t li,
        void *cta_smem) noexcept
    {
        auto &sm = *reinterpret_cast<DispatchMetaSmem *>(cta_smem);
        phaseMappedDispatchMetadataCheckHeader(lanes, li, sm);
        if (sm.header_ok == 0u)
            return false;
        phaseMappedDispatchMetadataCompact(lanes, li, sm);
        phaseMappedDispatchMetadataFlush(lanes, li, sm);
        if (sm.valid_flag != 0u && threadIdx.x == 0u)
            __threadfence_system();
        return sm.valid_flag != 0u;
    }

    /** @brief Device-scope acquire spin-wait until `*counter >= target` (`__forceinline__`, 0 ABI call overhead). */
    static __device__ __forceinline__ void waitDeviceCountAtLeastU32(
        const std::uint32_t *counter,
        std::uint32_t target) noexcept
    {
        if (threadIdx.x == 0u)
        {
#if defined(__CUDA_ARCH__)
            std::uint32_t v = 0u;
#pragma unroll 1
            for (;;)
            {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(counter) : "memory");
                if (v >= target)
                    break;
                __nanosleep(32u);
            }
#else
            while (*counter < target) {}
#endif
        }
        __syncthreads();
    }

    /** @brief Device-scope release-acquire fetch_add on a uint32_t counter. */
    __device__ __forceinline__ std::uint32_t atomicAddAcqRelGpuU32(
        std::uint32_t *counter,
        std::uint32_t val) noexcept
    {
#if defined(__CUDA_ARCH__)
        std::uint32_t prev = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                     : "=r"(prev) : "l"(counter), "r"(val) : "memory");
        return prev;
#else
        const std::uint32_t prev = *counter;
        *counter = prev + val;
        return prev;
#endif
    }

    /** @brief Device-scope release store on a uint32_t flag. */
    __device__ __forceinline__ void storeReleaseGpuU32(
        std::uint32_t *flag,
        std::uint32_t val) noexcept
    {
#if defined(__CUDA_ARCH__)
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"(val) : "memory");
#else
        *flag = val;
#endif
    }

    __device__ __forceinline__ void copyHiddenRowCoalesced(
        const float *__restrict__ src_row,
        float *__restrict__ dst_row,
        std::size_t width) noexcept
    {
        if ((width & 3u) == 0u &&
            (((reinterpret_cast<std::uintptr_t>(src_row) | reinterpret_cast<std::uintptr_t>(dst_row)) &
              (sizeof(float4) - 1u)) == 0u))
        {
            const std::size_t vecs = width >> 2u;
            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src_row);
            auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst_row);
#pragma unroll 1
            for (std::size_t v = threadIdx.x; v < vecs; v += blockDim.x)
                dst4[v] = src4[v];
        }
        else
        {
#pragma unroll 1
            for (std::size_t c = threadIdx.x; c < width; c += blockDim.x)
                dst_row[c] = src_row[c];
        }
    }

    struct alignas(16) InlineQ8WireScratch
    {
        float4 fbuf4[64][8]; ///< 8,192 B coalesced staging for up to 64 Q8 blocks (2,048 FP32)
        uint4 qs_u4[128];    ///< 2,048 B coalesced int8 output staging (128 x 16B)
    };

    __device__ __forceinline__ std::size_t exactQ8DispatchWireBytes(std::size_t width) noexcept
    {
        return width + (width >> 5u) * sizeof(float);
    }

    /**
     * @brief True-leaf, 4-barrier coalesced 0-ULP ExactQ8 dispatch packer matching `DeviceQ8ActivationNumericalContract`.
     *
     * Processes up to 64 Q8 blocks (2,048 floats) per chunk: all 256 threads issue coalesced
     * `float4` reads into SMEM, 64 threads quantize their 32-element block in registers
     * (using bit-exact associative unsigned-int `maximumAbsoluteValue`, zero shuffles / zero
     * `-rdc=true` `CALL` spills), and 128 threads blast coalesced 16B `uint4` writes over PCIe.
     * For H=2560 (80 blocks), uses only 2 chunks (5 barriers total vs 70 in SMEM butterfly).
     */
    __device__ __forceinline__ void packHiddenRowExactQ8(
        const float *__restrict__ src_row,
        float *__restrict__ dst_row,
        std::uint32_t width,
        InlineQ8WireScratch &q8) noexcept
    {
        const std::uint32_t num_blocks = width >> 5u;
        const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(src_row);
        auto *__restrict__ dst_qs_u4 = reinterpret_cast<uint4 *>(dst_row);
        auto *__restrict__ dst_scales = reinterpret_cast<float *>(
            reinterpret_cast<std::uint8_t *>(dst_row) + width);
        const std::uint32_t tid = threadIdx.x;
        const bool src_aligned16 = ((reinterpret_cast<std::uintptr_t>(src_row) & 15u) == 0u);

        auto pack4q = [](float4 t, float inv_s) -> std::uint32_t {
            const std::uint32_t b0 = static_cast<std::uint32_t>(
                static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    device_q8_activation_contract::quantizePreparedInverse(t.x, inv_s))));
            const std::uint32_t b1 = static_cast<std::uint32_t>(
                static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    device_q8_activation_contract::quantizePreparedInverse(t.y, inv_s))));
            const std::uint32_t b2 = static_cast<std::uint32_t>(
                static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    device_q8_activation_contract::quantizePreparedInverse(t.z, inv_s))));
            const std::uint32_t b3 = static_cast<std::uint32_t>(
                static_cast<std::uint8_t>(static_cast<std::int8_t>(
                    device_q8_activation_contract::quantizePreparedInverse(t.w, inv_s))));
            return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        };

#pragma unroll 1
        for (std::uint32_t b0 = 0u; b0 < num_blocks; b0 += 64u)
        {
            const std::uint32_t chunk_blocks = ((num_blocks - b0) < 64u) ? (num_blocks - b0) : 64u;
            const std::uint32_t vecs = chunk_blocks << 3u;
            if (src_aligned16)
            {
#pragma unroll 1
                for (std::uint32_t i = tid; i < vecs; i += blockDim.x)
                    q8.fbuf4[i >> 3u][i & 7u] = src4[(b0 << 3u) + i];
            }
            else
            {
                const float *chunk_src = src_row + (b0 << 5u);
                float *dst_f = reinterpret_cast<float *>(q8.fbuf4);
                const std::uint32_t elems = chunk_blocks << 5u;
#pragma unroll 1
                for (std::uint32_t i = tid; i < elems; i += blockDim.x)
                    dst_f[i] = chunk_src[i];
            }
            __syncthreads();

            if (tid < chunk_blocks)
            {
                float abs_v = 0.0f;
#pragma unroll
                for (std::uint32_t v = 0u; v < 8u; ++v)
                {
                    const float4 t = q8.fbuf4[tid][v];
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.x);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.y);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.z);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.w);
                }
                const float s = device_q8_activation_contract::scale(abs_v);
                const float inv_s = device_fp32_contract::reciprocalPositive(s);
                dst_scales[b0 + tid] = s;
                q8.qs_u4[tid * 2u] = make_uint4(
                    pack4q(q8.fbuf4[tid][0], inv_s),
                    pack4q(q8.fbuf4[tid][1], inv_s),
                    pack4q(q8.fbuf4[tid][2], inv_s),
                    pack4q(q8.fbuf4[tid][3], inv_s));
                q8.qs_u4[tid * 2u + 1u] = make_uint4(
                    pack4q(q8.fbuf4[tid][4], inv_s),
                    pack4q(q8.fbuf4[tid][5], inv_s),
                    pack4q(q8.fbuf4[tid][6], inv_s),
                    pack4q(q8.fbuf4[tid][7], inv_s));
            }
            __syncthreads();

            const std::uint32_t q_vecs = chunk_blocks << 1u;
#pragma unroll 1
            for (std::uint32_t i = tid; i < q_vecs; i += blockDim.x)
                dst_qs_u4[(b0 << 1u) + i] = q8.qs_u4[i];
            if (b0 + 64u < num_blocks)
                __syncthreads();
        }
    }

    /**
     * @brief Copy or ExactQ8-pack live dispatch hidden rows across all CTAs (shared-physical union OR compact per-lane).
     *
     * Eliminates per-slot uncached PCIe channel-header reads by authenticating member targets
     * directly from device-resident Stage-0-validated lane descriptors. When the channel policy
     * enables ExactQ8 wire compaction (`2,880 B/row` vs `10,240 B/row` = `3.56x` smaller at H=2560),
     * packs exact `DeviceQ8ActivationNumericalContract` bytes (`0-ULP` identical on GPU followers).
     */
    static __device__ __noinline__ void phaseMappedDispatchHidden(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        int live_rows,
        void *cta_smem) noexcept
    {
        struct HiddenTaskSmem
        {
            const MappedDispatchLaneDescriptor *lanes;
            const float *src_row;
            float *dst_row;
            unsigned long long *shared_bytes_out;
            std::uint32_t lane_count;
            std::uint32_t rows_u;
            std::uint32_t width;
            std::uint32_t active;
            std::uint32_t use_q8;
            std::uint32_t task;
            std::uint32_t total_tasks;
            std::uint32_t fast_shared;
            std::uint32_t wrote_mapped;
            MoEOverlayCachedSharedMember members[16];
            InlineQ8WireScratch q8;
        };
        static_assert(sizeof(HiddenTaskSmem) <= 11264u, "HiddenTaskSmem must fit inside M=1 & multi-M CTA SMEM");
        auto &task_sm = *reinterpret_cast<HiddenTaskSmem *>(cta_smem);
        if (threadIdx.x == 0u)
        {
            const std::uint32_t rows_u = static_cast<std::uint32_t>(live_rows);
            const bool fast_shared_group =
                (lane_count > 0u && lanes[0].uses_shared_physical_hidden != 0u &&
                 lanes[0].publishes_shared_hidden != 0u &&
                 lanes[0].packet.shared_row_target_count == lane_count &&
                 lane_count <= 16u);
            task_sm.lanes = lanes;
            task_sm.lane_count = lane_count;
            task_sm.rows_u = rows_u;
            task_sm.fast_shared = fast_shared_group ? 1u : 0u;
            task_sm.total_tasks = fast_shared_group ? rows_u : (lane_count * rows_u);
            task_sm.task = blockIdx.x;
            task_sm.wrote_mapped = 0u;
        }
        __syncthreads();
        if (task_sm.fast_shared != 0u)
        {
            if (blockIdx.x >= task_sm.total_tasks)
                return;
            if (threadIdx.x < task_sm.lane_count)
            {
                const auto &ml = task_sm.lanes[threadIdx.x].packet;
                const bool is_joint = ml.joint_route_target.enabled();
                task_sm.members[threadIdx.x] = {
                    .target_participant_id = ml.target_participant_id,
                    .cohort_target = is_joint ? ml.joint_route_target.cohortTarget() : -1,
                    .is_joint = is_joint ? std::uint8_t{1u} : std::uint8_t{0u},
                };
            }
            __syncthreads();
        }

#pragma unroll 1
        while (task_sm.task < task_sm.total_tasks)
        {
            if (threadIdx.x == 0u)
            {
                task_sm.active = 0u;
                task_sm.use_q8 = 0u;
                task_sm.shared_bytes_out = nullptr;
                const std::uint32_t rows_u = task_sm.rows_u;
                const std::uint32_t t = task_sm.task;
                const std::uint32_t li = (task_sm.fast_shared != 0u) ? 0u : (t / rows_u);
                const std::uint32_t row = (task_sm.fast_shared != 0u) ? t : (t - li * rows_u);
                const auto &desc = task_sm.lanes[li];
                const auto &launch = desc.packet;
                if (task_sm.fast_shared != 0u)
                {
                    if (launch.grant->state == rawU32(MoEOverlayActivationEndpointState::Active))
                    {
                        const auto bank = static_cast<std::uint32_t>(launch.placement.ticket->selector & 1u);
                        const auto *routes = selectBank(launch.placement, bank).route_participants;
                        if (selectMoEOverlaySharedRowWithCachedMembers(
                                launch, routes, launch.grant->placement_epoch, static_cast<std::int32_t>(row),
                                task_sm.members, task_sm.lane_count) == MoEOverlaySharedRowDecision::Needed)
                        {
                            const std::uint32_t width = static_cast<std::uint32_t>(launch.packet.d_model);
                            const std::size_t row_base = static_cast<std::size_t>(row) * width;
                            task_sm.src_row = launch.hidden_rows_fp32 + row_base;
                            task_sm.dst_row = launch.packet.hidden_rows_fp32 + row_base;
                            task_sm.width = width;
                            task_sm.shared_bytes_out =
                                reinterpret_cast<unsigned long long *>(&launch.grant->published_shared_hidden_bytes);
                            task_sm.use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                launch.prefill_wire_policy, launch.grant->graph_role, launch.physical_rows) ? 1u : 0u;
                            task_sm.active = 1u;
                        }
                    }
                }
                else if (desc.uses_shared_physical_hidden != 0u)
                {
                    if (desc.publishes_shared_hidden != 0u &&
                        launch.grant->state == rawU32(MoEOverlayActivationEndpointState::Active))
                    {
                        const auto bank = static_cast<std::uint32_t>(launch.placement.ticket->selector & 1u);
                        const auto *routes = selectBank(launch.placement, bank).route_participants;
                        if (selectMoEOverlaySharedRow(
                                launch, routes, launch.grant->placement_epoch, static_cast<std::int32_t>(row)) ==
                            MoEOverlaySharedRowDecision::Needed)
                        {
                            const std::uint32_t width = static_cast<std::uint32_t>(launch.packet.d_model);
                            const std::size_t row_base = static_cast<std::size_t>(row) * width;
                            task_sm.src_row = launch.hidden_rows_fp32 + row_base;
                            task_sm.dst_row = launch.packet.hidden_rows_fp32 + row_base;
                            task_sm.width = width;
                            task_sm.shared_bytes_out =
                                reinterpret_cast<unsigned long long *>(&launch.grant->published_shared_hidden_bytes);
                            task_sm.use_q8 = moeOverlayUsesExactQ8DispatchWire(
                                launch.prefill_wire_policy, launch.grant->graph_role, launch.physical_rows) ? 1u : 0u;
                            task_sm.active = 1u;
                        }
                    }
                }
                else
                {
                    if (launch.grant->state == rawU32(MoEOverlayActivationEndpointState::Active) &&
                        row < launch.grant->live_rows)
                    {
                        const std::int32_t src_r = (launch.grant->live_rows == 1u)
                            ? launch.grant->single_row_id
                            : ldPeer(launch.packet.row_ids + row);
                        const std::uint32_t width = static_cast<std::uint32_t>(launch.packet.d_model);
                        task_sm.src_row = launch.hidden_rows_fp32 + static_cast<std::size_t>(src_r) * width;
                        task_sm.dst_row = launch.packet.hidden_rows_fp32 + static_cast<std::size_t>(row) * width;
                        task_sm.width = width;
                        task_sm.use_q8 = moeOverlayUsesExactQ8DispatchWire(
                            launch.prefill_wire_policy, launch.grant->graph_role, launch.physical_rows) ? 1u : 0u;
                        task_sm.active = 1u;
                    }
                }
            }
            __syncthreads();
            if (task_sm.active != 0u)
            {
                std::size_t wire_bytes = static_cast<std::size_t>(task_sm.width) * sizeof(float);
                if (task_sm.use_q8 != 0u && (task_sm.width & 31u) == 0u && blockDim.x <= 256u &&
                    (((reinterpret_cast<std::uintptr_t>(task_sm.src_row) |
                       reinterpret_cast<std::uintptr_t>(task_sm.dst_row)) & 15u) == 0u))
                {
                    packHiddenRowExactQ8(task_sm.src_row, task_sm.dst_row, task_sm.width, task_sm.q8);
                    wire_bytes = exactQ8DispatchWireBytes(task_sm.width);
                }
                else
                {
                    copyHiddenRowCoalesced(task_sm.src_row, task_sm.dst_row, task_sm.width);
                }
                __syncthreads();
                if (threadIdx.x == 0u)
                {
                    task_sm.wrote_mapped = 1u;
                    if (task_sm.shared_bytes_out != nullptr)
                    {
                        atomicAdd(
                            task_sm.shared_bytes_out,
                            static_cast<unsigned long long>(wire_bytes));
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0u)
                task_sm.task += gridDim.x;
            __syncthreads();
        }
        if (task_sm.wrote_mapped != 0u && threadIdx.x == 0u)
            __threadfence_system();
    }

    /**
     * @brief Check if all remote lanes can overlap `Metadata || SharedPhysicalHidden` in 1 wave
     *        (pure-leaf `__noinline__`, 0B spills).
     */
    static __device__ __noinline__ bool canOverlapMappedDispatchMetaAndHidden(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        int live_rows,
        bool has_begin_original,
        bool uses_shared_physical_hidden) noexcept
    {
        if (has_begin_original ||
            lanes == nullptr || lane_count == 0u || lane_count > 16u || live_rows <= 0)
            return false;
        if (gridDim.x < lane_count + static_cast<std::uint32_t>(live_rows))
            return false;
        const auto &l0 = lanes[0];
        const bool single_lane_m1 = (lane_count == 1u && live_rows == 1);
        if (!single_lane_m1)
        {
            if (!uses_shared_physical_hidden ||
                l0.uses_shared_physical_hidden == 0u || l0.publishes_shared_hidden == 0u ||
                l0.packet.shared_row_target_count != lane_count)
                return false;
        }
        for (std::uint32_t li = 0u; li < lane_count; ++li)
        {
            if (lanes[li].has_admission_wait != 0u || lanes[li].packet.stage_ordinal == 0u)
                return false;
        }
        return true;
    }

    /**
     * @brief Single-CTA zero-PCIe-read SharedPhysicalRows hidden copy for one row `row` (for 1-wave
     *        overlapped `Meta [0..L-1] || Hidden [L..L+M-1] || RuntimeLedger || SharedDown || Zero`).
     */
    static __device__ __noinline__ void phaseMappedDispatchHiddenSingleRow(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        std::uint32_t row,
        void *cta_smem) noexcept
    {
        struct HiddenSingleRowSmem
        {
            const float *src_row;
            float *dst_row;
            unsigned long long *shared_bytes_out;
            std::uint32_t width;
            std::uint32_t active;
            std::uint32_t use_q8;
            MoEOverlayCachedSharedMember members[16];
            InlineQ8WireScratch q8;
        };
        static_assert(sizeof(HiddenSingleRowSmem) <= 11264u);
        auto &sm = *reinterpret_cast<HiddenSingleRowSmem *>(cta_smem);
        if (threadIdx.x < lane_count)
        {
            const auto &ml = lanes[threadIdx.x].packet;
            const bool is_joint = ml.joint_route_target.enabled();
            sm.members[threadIdx.x] = {
                .target_participant_id = ml.target_participant_id,
                .cohort_target = is_joint ? ml.joint_route_target.cohortTarget() : -1,
                .is_joint = is_joint ? std::uint8_t{1u} : std::uint8_t{0u},
            };
        }
        __syncthreads();

        if (threadIdx.x == 0u)
        {
            sm.active = 0u;
            const auto &launch = lanes[0].packet;
            if (launch.grant->state == rawU32(MoEOverlayActivationEndpointState::Active))
            {
                const auto bank = static_cast<std::uint32_t>(launch.placement.ticket->selector & 1u);
                const auto *routes = selectBank(launch.placement, bank).route_participants;
                if (selectMoEOverlaySharedRowWithCachedMembers(
                        launch, routes, launch.grant->placement_epoch, static_cast<std::int32_t>(row),
                        sm.members, lane_count) == MoEOverlaySharedRowDecision::Needed)
                {
                    const std::uint32_t width = static_cast<std::uint32_t>(launch.packet.d_model);
                    const std::size_t row_base = static_cast<std::size_t>(row) * width;
                    sm.src_row = launch.hidden_rows_fp32 + row_base;
                    sm.dst_row = launch.packet.hidden_rows_fp32 + row_base;
                    sm.width = width;
                    sm.shared_bytes_out = (lanes[0].uses_shared_physical_hidden != 0u)
                        ? reinterpret_cast<unsigned long long *>(&launch.grant->published_shared_hidden_bytes)
                        : nullptr;
                    sm.use_q8 = moeOverlayUsesExactQ8DispatchWire(
                        launch.prefill_wire_policy, launch.grant->graph_role, launch.physical_rows) ? 1u : 0u;
                    sm.active = 1u;
                }
            }
        }
        __syncthreads();
        if (sm.active == 0u)
            return;

        std::size_t wire_bytes = static_cast<std::size_t>(sm.width) * sizeof(float);
        if (sm.use_q8 != 0u && (sm.width & 31u) == 0u && blockDim.x <= 256u &&
            (((reinterpret_cast<std::uintptr_t>(sm.src_row) |
               reinterpret_cast<std::uintptr_t>(sm.dst_row)) & 15u) == 0u))
        {
            packHiddenRowExactQ8(sm.src_row, sm.dst_row, sm.width, sm.q8);
            wire_bytes = exactQ8DispatchWireBytes(sm.width);
        }
        else
        {
            copyHiddenRowCoalesced(sm.src_row, sm.dst_row, sm.width);
        }
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            if (sm.shared_bytes_out != nullptr)
                atomicAdd(sm.shared_bytes_out, static_cast<unsigned long long>(wire_bytes));
            __threadfence_system();
        }
    }

    /**
     * @brief Check if all remote lanes support SMEM ExactQ8 prepack early-wake dispatch
     *        (pure-leaf `__noinline__`, 0B spills).
     */
    static __device__ __noinline__ bool canPrepackExactQ8MappedDispatch(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        int live_rows,
        bool has_begin_original,
        bool uses_shared_physical_hidden) noexcept
    {
        if (has_begin_original ||
            lanes == nullptr || lane_count == 0u || lane_count > 16u || live_rows <= 0)
            return false;
        if (gridDim.x < lane_count + static_cast<std::uint32_t>(live_rows))
            return false;
        const auto &l0 = lanes[0];
        const bool single_lane_m1 = (lane_count == 1u && live_rows == 1);
        if (!single_lane_m1)
        {
            if (!uses_shared_physical_hidden ||
                l0.uses_shared_physical_hidden == 0u || l0.publishes_shared_hidden == 0u ||
                l0.packet.shared_row_target_count != lane_count)
                return false;
        }
        for (std::uint32_t li = 0u; li < lane_count; ++li)
        {
            if (lanes[li].has_admission_wait != 0u || lanes[li].packet.stage_ordinal == 0u)
                return false;
        }
        const auto &p0 = l0.packet;
        if (!p0.grant || p0.grant->state != rawU32(MoEOverlayActivationEndpointState::Active))
            return false;
        const std::uint32_t width = static_cast<std::uint32_t>(p0.packet.d_model);
        if (width == 0u || width > 4096u || (width & 31u) != 0u)
            return false;
        if (((reinterpret_cast<std::uintptr_t>(p0.hidden_rows_fp32) |
              reinterpret_cast<std::uintptr_t>(p0.packet.hidden_rows_fp32)) & 15u) != 0u)
            return false;
        return moeOverlayUsesExactQ8DispatchWire(
            p0.prefill_wire_policy, p0.grant->graph_role, p0.physical_rows);
    }

    /** @brief Pure-leaf SMEM ExactQ8 pre-packer + conditional PCIe burst + optional completion release (`0B` spills). */
    static __device__ __noinline__ void phaseMappedDispatchHiddenPrepackAndFlushRow(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        std::uint32_t row,
        const std::uint32_t *ready_flag_u32,
        std::uint32_t *done_counter_u32,
        std::uint32_t release_on_prev,
        void *cta_smem) noexcept
    {
        struct alignas(16) PrepackHiddenSmem
        {
            const float *src_row;
            float *dst_row;
            unsigned long long *shared_bytes_out;
            std::uint32_t width;
            std::uint32_t prepacked;
            std::uint32_t needed;
            MoEOverlayCachedSharedMember members[16];
            alignas(16) float scales[128];
            alignas(16) uint4 qs_u4[256];
        };
        static_assert(sizeof(PrepackHiddenSmem) <= 11264u, "PrepackHiddenSmem must fit inside M=1 & multi-M CTA SMEM");
        auto &sm = *reinterpret_cast<PrepackHiddenSmem *>(cta_smem);
        const std::uint32_t tid = threadIdx.x;

        if (tid < lane_count)
        {
            const auto &ml = lanes[tid].packet;
            const bool is_joint = ml.joint_route_target.enabled();
            sm.members[tid] = {
                .target_participant_id = ml.target_participant_id,
                .cohort_target = is_joint ? ml.joint_route_target.cohortTarget() : -1,
                .is_joint = is_joint ? std::uint8_t{1u} : std::uint8_t{0u},
            };
        }
        if (tid == 0u)
        {
            sm.prepacked = 0u;
            sm.needed = 0u;
            const auto &launch = lanes[0].packet;
            if (launch.grant->state == rawU32(MoEOverlayActivationEndpointState::Active))
            {
                const std::uint32_t width = static_cast<std::uint32_t>(launch.packet.d_model);
                const std::size_t row_base = static_cast<std::size_t>(row) * width;
                const float *src_row = launch.hidden_rows_fp32 + row_base;
                float *dst_row = launch.packet.hidden_rows_fp32 + row_base;
                if (width > 0u && width <= 4096u && (width & 31u) == 0u &&
                    (((reinterpret_cast<std::uintptr_t>(src_row) |
                       reinterpret_cast<std::uintptr_t>(dst_row)) & 15u) == 0u))
                {
                    sm.src_row = src_row;
                    sm.dst_row = dst_row;
                    sm.shared_bytes_out = (lanes[0].uses_shared_physical_hidden != 0u)
                        ? reinterpret_cast<unsigned long long *>(&launch.grant->published_shared_hidden_bytes)
                        : nullptr;
                    sm.width = width;
                    sm.prepacked = 1u;
                }
            }
        }
        __syncthreads();

        if (sm.prepacked != 0u)
        {
            const std::uint32_t num_blocks = sm.width >> 5u;
            if (tid < num_blocks)
            {
                auto pack4q = [](float4 t, float inv_s) __attribute__((always_inline)) -> std::uint32_t {
                    const std::uint32_t b0 = static_cast<std::uint32_t>(
                        static_cast<std::uint8_t>(static_cast<std::int8_t>(
                            device_q8_activation_contract::quantizePreparedInverse(t.x, inv_s))));
                    const std::uint32_t b1 = static_cast<std::uint32_t>(
                        static_cast<std::uint8_t>(static_cast<std::int8_t>(
                            device_q8_activation_contract::quantizePreparedInverse(t.y, inv_s))));
                    const std::uint32_t b2 = static_cast<std::uint32_t>(
                        static_cast<std::uint8_t>(static_cast<std::int8_t>(
                            device_q8_activation_contract::quantizePreparedInverse(t.z, inv_s))));
                    const std::uint32_t b3 = static_cast<std::uint32_t>(
                        static_cast<std::uint8_t>(static_cast<std::int8_t>(
                            device_q8_activation_contract::quantizePreparedInverse(t.w, inv_s))));
                    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                };
                const float4 *bsrc = reinterpret_cast<const float4 *>(sm.src_row) + (tid << 3u);
                float abs_v = 0.0f;
#pragma unroll 1
                for (std::uint32_t v = 0u; v < 8u; ++v)
                {
                    const float4 t = __ldg(bsrc + v);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.x);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.y);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.z);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.w);
                }
                const float s = device_q8_activation_contract::scale(abs_v);
                const float inv_s = device_fp32_contract::reciprocalPositive(s);
                sm.scales[tid] = s;
                auto *dst_u32 = reinterpret_cast<std::uint32_t *>(sm.qs_u4) + (tid << 3u);
#pragma unroll 1
                for (std::uint32_t v = 0u; v < 8u; ++v)
                    dst_u32[v] = pack4q(__ldg(bsrc + v), inv_s);
            }
            __syncthreads();
        }

        if (tid == 0u)
        {
#if defined(__CUDA_ARCH__)
            std::uint32_t v = 0u;
#pragma unroll 1
            for (;;)
            {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready_flag_u32) : "memory");
                if (v >= 1u)
                    break;
                __nanosleep(32u);
            }
#else
            while (*ready_flag_u32 < 1u) {}
#endif
        }
        __syncthreads();

        if (sm.prepacked != 0u)
        {
            if (tid == 0u)
            {
                const auto &launch = lanes[0].packet;
                if (launch.grant->state == rawU32(MoEOverlayActivationEndpointState::Active))
                {
                    const auto bank = static_cast<std::uint32_t>(launch.placement.ticket->selector & 1u);
                    const auto *routes = selectBank(launch.placement, bank).route_participants;
                    if (selectMoEOverlaySharedRowWithCachedMembers(
                            launch, routes, launch.grant->placement_epoch, static_cast<std::int32_t>(row),
                            sm.members, lane_count) == MoEOverlaySharedRowDecision::Needed)
                    {
                        sm.needed = 1u;
                    }
                }
            }
            __syncthreads();

            if (sm.needed != 0u)
            {
                const std::uint32_t num_blocks = sm.width >> 5u;
                const std::uint32_t q_vecs = num_blocks << 1u;
                auto *__restrict__ dst_qs_u4 = reinterpret_cast<uint4 *>(sm.dst_row);
                auto *__restrict__ dst_scales = reinterpret_cast<float *>(
                    reinterpret_cast<std::uint8_t *>(sm.dst_row) + sm.width);
#pragma unroll 1
                for (std::uint32_t i = tid; i < q_vecs; i += blockDim.x)
                    dst_qs_u4[i] = sm.qs_u4[i];
                if (tid < num_blocks)
                    dst_scales[tid] = sm.scales[tid];
                __syncthreads();
                if (tid == 0u)
                {
                    if (sm.shared_bytes_out != nullptr)
                    {
                        atomicAdd(
                            sm.shared_bytes_out,
                            static_cast<unsigned long long>(exactQ8DispatchWireBytes(sm.width)));
                    }
                    __threadfence_system();
                }
            }
        }

        if (done_counter_u32 != nullptr)
        {
            __syncthreads();
            if (tid == 0u)
            {
                const std::uint32_t prev = atomicAddAcqRelGpuU32(done_counter_u32, 1u);
                if (prev == release_on_prev)
                {
                    __threadfence_system();
                    for (std::uint32_t i = 0u; i < lane_count; ++i)
                    {
                        const auto &pub = lanes[i].publication;
                        if (pub.signal != nullptr)
                            stSysRel64(pub.signal, pub.value);
                    }
                }
            }
        }
    }

    /** @brief Pure-leaf atomic completion increment + cumulative system fence + timeline release (`0B` spills). */
    static __device__ __noinline__ void phaseMappedDispatchSignalAndRelease(
        std::uint32_t *done_counter_u32,
        std::uint32_t release_on_prev,
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count) noexcept
    {
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            const std::uint32_t prev = atomicAddAcqRelGpuU32(done_counter_u32, 1u);
            if (prev == release_on_prev)
            {
                __threadfence_system();
                for (std::uint32_t i = 0u; i < lane_count; ++i)
                {
                    const auto &pub = lanes[i].publication;
                    if (pub.signal != nullptr)
                        stSysRel64(pub.signal, pub.value);
                }
            }
        }
    }

    /** @brief Release all lane dispatch timelines with system-release stores (prior CTAs already fenced before grid.sync). */
    static __device__ __noinline__ void phaseMappedDispatchReleaseTimelines(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count) noexcept
    {
        if (threadIdx.x < lane_count)
        {
            const auto &pub = lanes[threadIdx.x].publication;
            if (pub.signal != nullptr)
                stSysRel64(pub.signal, pub.value);
        }
    }

    /** @brief Cumulative system fence + timeline release on thread 0 (for decoupled zero-grid-sync dispatch). */
    static __device__ __noinline__ void phaseMappedDispatchFenceAndReleaseTimelines(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count) noexcept
    {
        if (threadIdx.x == 0u)
        {
            __threadfence_system();
            for (std::uint32_t i = 0u; i < lane_count; ++i)
            {
                const auto &pub = lanes[i].publication;
                if (pub.signal != nullptr)
                    stSysRel64(pub.signal, pub.value);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Inline Node-Local Peer Sparse Route Publish (non-root peer when MappedSparse)
    // -------------------------------------------------------------------------
    struct NodeLocalPublishSharedState
    {
        std::uint64_t next_epoch;
        std::uint32_t lane_ready;
        std::uint32_t pad;
    };

    __device__ __forceinline__ void abortNodeLocalLane(
        const MoENodeLocalRoutePeerDeviceBinding &lane,
        MoENodeLocalRouteExchangeCode code,
        std::uint64_t produced) noexcept
    {
        if (!lane.control) return;
        lane.control->code = rawU32(code);
        lane.control->state = rawU32(MoENodeLocalRouteExchangeState::Aborted);
        __threadfence_system();
        stSysRel64(&lane.control->produced_epoch, kMoENodeLocalRouteExchangeAbortEpoch);
        (void)produced;
    }

    static __device__ __noinline__ void phaseMappedNodeLocalBegin(
        const MoENodeLocalRoutePublishLaunch *launch_ptr,
        NodeLocalPublishSharedState *grid_state) noexcept
    {
        if (threadIdx.x != 0u) return;
        const auto &launch = *launch_ptr;
        const auto &lane = launch.lane;
        grid_state->lane_ready = 0u;
        grid_state->next_epoch = 0u;
        if (!launch.valid())
        {
            abortNodeLocalLane(lane, MoENodeLocalRouteExchangeCode::InvalidControl, 0u);
            return;
        }
        const auto *ctrl = lane.control;
        const bool snap_ok =
            ldPeer(&ctrl->magic) == kMoENodeLocalRouteExchangeMagic &&
            ldPeer(&ctrl->version) == kMoENodeLocalRouteExchangeVersion &&
            ldPeer(&ctrl->route_capacity) == lane.route_capacity &&
            ldPeer(&ctrl->d_model) == lane.d_model &&
            ldPeer(&ctrl->producer_participant) == lane.producer_participant;
        if (!snap_ok)
        {
            abortNodeLocalLane(lane, MoENodeLocalRouteExchangeCode::InvalidControl, 0u);
            return;
        }
        const bool aborted =
            ldPeer(&ctrl->state) != rawU32(MoENodeLocalRouteExchangeState::Ready) ||
            ldPeer(&ctrl->code) != rawU32(MoENodeLocalRouteExchangeCode::Success);
        const std::uint64_t produced = ldPeer(&ctrl->produced_epoch);
        std::uint64_t consumed = ldPeer(&ctrl->consumed_epoch);
        if (produced == kMoENodeLocalRouteExchangeAbortEpoch ||
            consumed == kMoENodeLocalRouteExchangeAbortEpoch || aborted)
        {
            abortNodeLocalLane(lane, MoENodeLocalRouteExchangeCode::PeerAborted, produced);
            return;
        }
        while (produced != consumed)
        {
            consumed = ldSysAcq64(&ctrl->consumed_epoch);
            if (consumed == kMoENodeLocalRouteExchangeAbortEpoch ||
                ldPeer(&ctrl->state) != rawU32(MoENodeLocalRouteExchangeState::Ready) ||
                ldPeer(&ctrl->code) != rawU32(MoENodeLocalRouteExchangeCode::Success))
            {
                abortNodeLocalLane(lane, MoENodeLocalRouteExchangeCode::PeerAborted, produced);
                return;
            }
#if defined(__CUDA_ARCH__)
            __nanosleep(64u);
#endif
        }
        if (produced + 1u == kMoENodeLocalRouteExchangeAbortEpoch)
        {
            abortNodeLocalLane(lane, MoENodeLocalRouteExchangeCode::EpochOverflow, produced);
            return;
        }
        grid_state->next_epoch = produced + 1u;
        grid_state->lane_ready = 1u;
    }

    static __device__ __noinline__ void phaseMappedNodeLocalPayload(
        const MoENodeLocalRoutePublishLaunch *launch_ptr,
        const NodeLocalPublishSharedState *grid_state,
        std::uint32_t live_route_slots,
        const float *shared_src,
        std::uint32_t live_rows,
        const float *cohort_route_weights = nullptr) noexcept
    {
        if (grid_state->lane_ready == 0u) return;
        const auto &launch = *launch_ptr;
        const std::uint64_t next_epoch = grid_state->next_epoch;
        const std::uint32_t width_u = static_cast<std::uint32_t>(launch.lane.d_model);
        const std::uint32_t slots =
            live_route_slots < launch.live_route_slots ? live_route_slots : launch.live_route_slots;
        const std::uint32_t cta_id = blockIdx.x;
        const std::uint32_t num_ctas = gridDim.x;
        bool wrote_peer = false;
        const std::uint32_t top_k_u =
            (live_rows > 0u && (slots % live_rows) == 0u) ? (slots / live_rows) : 0u;
        const bool prefold_cohort =
            (launch.ownership == MoENodeLocalRouteOwnership::ContinuationCohort) &&
            (cohort_route_weights != nullptr) &&
            (top_k_u >= 1u) && (top_k_u <= 32u) &&
            (live_rows > 0u);
        const bool can_prefold_rows =
            !prefold_cohort &&
            launch.payload_precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16 &&
            launch.ownership != MoENodeLocalRouteOwnership::ContinuationCohort &&
            top_k_u >= 1u && top_k_u <= 32u;

        if (prefold_cohort)
        {
            // ContinuationCohort per-row weighted pre-fold matching
            // `CUDAMappedOverlayReturnFoldGate::phasePeerRoutePublishPayload`:
            // accumulate all GPU-cohort-owned route slots for each live row in strict
            // ascending `0..top_k-1` `device_fp32_contract` order and emit ONE `[1, width_u]`
            // FP32 row per live token into `lane.route_payload[row * width_u]`, stamping
            // `lane.slot_epochs[row] = next_epoch` (0-ULP + `top_k`x less PCIe P2P traffic!).
            __shared__ std::uint8_t s_row_owned[32];
            __shared__ float s_row_weights[32];
            const bool vec4_ok =
                ((width_u & 3u) == 0u) &&
                (((reinterpret_cast<std::uintptr_t>(launch.canonical_route_contributions) |
                   reinterpret_cast<std::uintptr_t>(launch.lane.route_payload)) &
                  15u) == 0u);
            const std::uint32_t vecs = width_u >> 2u;
            wrote_peer = true;
            if (live_rows <= 16u && vec4_ok && num_ctas >= live_rows)
            {
                const std::uint32_t ctas_per_row = num_ctas / live_rows;
                const std::uint32_t row = cta_id / ctas_per_row;
                const std::uint32_t sub = cta_id - row * ctas_per_row;
                if (row < live_rows)
                {
                    const std::uint32_t vecs_per_sub = (vecs + ctas_per_row - 1u) / ctas_per_row;
                    const std::uint32_t vc_begin = sub * vecs_per_sub;
                    const std::uint32_t vc_end =
                        (vc_begin + vecs_per_sub < vecs) ? (vc_begin + vecs_per_sub) : vecs;
                    if (threadIdx.x < top_k_u)
                    {
                        const std::uint32_t slot = row * top_k_u + threadIdx.x;
                        const std::int32_t part = launch.domain_assignment.participant_ids[slot];
                        s_row_owned[threadIdx.x] = (part >= 0) ? 1u : 0u;
                        s_row_weights[threadIdx.x] = cohort_route_weights[slot];
                    }
                    __syncthreads();
                    auto *__restrict__ dst4 = reinterpret_cast<float4 *>(
                        launch.lane.route_payload + static_cast<std::size_t>(row) * width_u);
#pragma unroll 1
                    for (std::uint32_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                    {
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
                        for (std::uint32_t r = 0u; r < top_k_u; ++r)
                        {
                            if (s_row_owned[r] == 0u)
                                continue;
                            const float w = s_row_weights[r];
                            const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                launch.canonical_route_contributions +
                                static_cast<std::size_t>(row * top_k_u + r) * width_u);
                            const float4 v = src4[vc];
                            s0 = device_fp32_contract::add(s0, device_fp32_contract::multiply(v.x, w));
                            s1 = device_fp32_contract::add(s1, device_fp32_contract::multiply(v.y, w));
                            s2 = device_fp32_contract::add(s2, device_fp32_contract::multiply(v.z, w));
                            s3 = device_fp32_contract::add(s3, device_fp32_contract::multiply(v.w, w));
                        }
                        dst4[vc] = make_float4(s0, s1, s2, s3);
                    }
                    if (sub == 0u && threadIdx.x == 0u)
                        launch.lane.slot_epochs[row] = next_epoch;
                    __syncthreads();
                }
            }
            else
            {
#pragma unroll 1
                for (std::uint32_t row = cta_id; row < live_rows; row += num_ctas)
                {
                    if (threadIdx.x < top_k_u)
                    {
                        const std::uint32_t slot = row * top_k_u + threadIdx.x;
                        const std::int32_t part = launch.domain_assignment.participant_ids[slot];
                        s_row_owned[threadIdx.x] = (part >= 0) ? 1u : 0u;
                        s_row_weights[threadIdx.x] = cohort_route_weights[slot];
                    }
                    __syncthreads();
                    float *__restrict__ dst_row =
                        launch.lane.route_payload + static_cast<std::size_t>(row) * width_u;
                    if (vec4_ok)
                    {
                        auto *__restrict__ dst4 = reinterpret_cast<float4 *>(dst_row);
#pragma unroll 1
                        for (std::uint32_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                        {
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
                            for (std::uint32_t r = 0u; r < top_k_u; ++r)
                            {
                                if (s_row_owned[r] == 0u)
                                    continue;
                                const float w = s_row_weights[r];
                                const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                                    launch.canonical_route_contributions +
                                    static_cast<std::size_t>(row * top_k_u + r) * width_u);
                                const float4 v = src4[vc];
                                s0 = device_fp32_contract::add(s0, device_fp32_contract::multiply(v.x, w));
                                s1 = device_fp32_contract::add(s1, device_fp32_contract::multiply(v.y, w));
                                s2 = device_fp32_contract::add(s2, device_fp32_contract::multiply(v.z, w));
                                s3 = device_fp32_contract::add(s3, device_fp32_contract::multiply(v.w, w));
                            }
                            dst4[vc] = make_float4(s0, s1, s2, s3);
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (std::uint32_t c = threadIdx.x; c < width_u; c += blockDim.x)
                        {
                            float acc = 0.0f;
#pragma unroll 1
                            for (std::uint32_t r = 0u; r < top_k_u; ++r)
                            {
                                if (s_row_owned[r] == 0u)
                                    continue;
                                const float v = launch.canonical_route_contributions[
                                    static_cast<std::size_t>(row * top_k_u + r) * width_u + c];
                                acc = device_fp32_contract::add(
                                    acc, device_fp32_contract::multiply(v, s_row_weights[r]));
                            }
                            dst_row[c] = acc;
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u)
                        launch.lane.slot_epochs[row] = next_epoch;
                }
            }
        }
        else if (can_prefold_rows)
        {
            constexpr float kScale = 4096.0f;
            constexpr float kClamp = 16000.0f;
            auto q32 = [](float v) -> std::int32_t {
                return __float2int_rn(fmaxf(-kClamp, fminf(kClamp, v)) * kScale);
            };
            const bool base_aligned16 =
                (width_u & 3u) == 0u &&
                (((reinterpret_cast<std::uintptr_t>(launch.canonical_route_contributions) |
                   reinterpret_cast<std::uintptr_t>(launch.lane.route_payload)) & 15u) == 0u);
#pragma unroll 1
            for (std::uint32_t row = cta_id; row < live_rows; row += num_ctas)
            {
                const std::uint32_t row_slot_base = row * top_k_u;
                std::uint32_t owned_mask = 0u;
#pragma unroll 1
                for (std::uint32_t r = 0u; r < top_k_u; ++r)
                {
                    if (launch.domain_assignment.participant_ids[row_slot_base + r] ==
                        launch.lane.producer_participant)
                    {
                        owned_mask |= (std::uint32_t{1} << r);
                    }
                }
                if (owned_mask == 0u)
                    continue;
                const std::uint32_t first_r =
                    static_cast<std::uint32_t>(__ffs(static_cast<int>(owned_mask)) - 1);
                float *dst = launch.lane.route_payload +
                             static_cast<std::size_t>(row_slot_base + first_r) * width_u;
                bool is_wide = true;
                if (base_aligned16)
                {
                    const std::uint32_t vecs = width_u >> 2u;
                    int local_wide = 0;
#pragma unroll 1
                    for (std::uint32_t v = threadIdx.x; v < vecs; v += blockDim.x)
                    {
                        std::int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        std::uint32_t rem = owned_mask;
#pragma unroll 1
                        while (rem != 0u)
                        {
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            rem &= (rem - 1u);
                            const float4 fv = reinterpret_cast<const float4 *>(
                                launch.canonical_route_contributions +
                                static_cast<std::size_t>(row_slot_base + r) * width_u)[v];
                            a0 += q32(fv.x); a1 += q32(fv.y); a2 += q32(fv.z); a3 += q32(fv.w);
                        }
                        if (a0 < -32768 || a0 > 32767 || a1 < -32768 || a1 > 32767 ||
                            a2 < -32768 || a2 > 32767 || a3 < -32768 || a3 > 32767)
                            local_wide = 1;
                    }
                    is_wide = (__syncthreads_or(local_wide) != 0);
                    auto pk2 = [](std::int32_t a, std::int32_t b) -> std::uint32_t {
                        return static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(a))) |
                               (static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(b))) << 16u);
                    };
#pragma unroll 1
                    for (std::uint32_t v = threadIdx.x; v < vecs; v += blockDim.x)
                    {
                        std::int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        std::uint32_t rem = owned_mask;
#pragma unroll 1
                        while (rem != 0u)
                        {
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            rem &= (rem - 1u);
                            const float4 fv = reinterpret_cast<const float4 *>(
                                launch.canonical_route_contributions +
                                static_cast<std::size_t>(row_slot_base + r) * width_u)[v];
                            a0 += q32(fv.x); a1 += q32(fv.y); a2 += q32(fv.z); a3 += q32(fv.w);
                        }
                        if (!is_wide)
                            reinterpret_cast<uint2 *>(dst)[v] = make_uint2(pk2(a0, a1), pk2(a2, a3));
                        else
                            reinterpret_cast<int4 *>(dst)[v] = make_int4(a0, a1, a2, a3);
                    }
                }
                else
                {
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst);
#pragma unroll 1
                    for (std::uint32_t c = threadIdx.x; c < width_u; c += blockDim.x)
                    {
                        std::int32_t acc = 0;
                        std::uint32_t rem = owned_mask;
#pragma unroll 1
                        while (rem != 0u)
                        {
                            const std::uint32_t r = static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                            rem &= (rem - 1u);
                            acc += q32(launch.canonical_route_contributions[
                                static_cast<std::size_t>(row_slot_base + r) * width_u + c]);
                        }
                        dst_i32[c] = acc;
                    }
                }
                __syncthreads();
                if (threadIdx.x < top_k_u && ((owned_mask & (std::uint32_t{1} << threadIdx.x)) != 0u))
                {
                    const std::uint64_t ew = (threadIdx.x == first_r)
                        ? (next_epoch | (is_wide ? kMoENodeLocalSlotEpochWideBit : 0u))
                        : (next_epoch | kMoENodeLocalSlotEpochFoldedZeroBit);
                    launch.lane.slot_epochs[row_slot_base + threadIdx.x] = ew;
                }
                wrote_peer = true;
            }
        }
        else
        {
#pragma unroll 1
            for (std::uint32_t slot = cta_id; slot < slots; slot += num_ctas)
            {
                const std::int32_t assigned = launch.domain_assignment.participant_ids[slot];
                const bool owned =
                    launch.ownership == MoENodeLocalRouteOwnership::ContinuationCohort
                        ? (assigned >= 0)
                        : (assigned == launch.lane.producer_participant);
                if (!owned) continue;

                const std::size_t base = static_cast<std::size_t>(slot) * width_u;
                const float *src = launch.canonical_route_contributions + base;
                float *dst = launch.lane.route_payload + base;
                std::uint64_t slot_epoch_word = next_epoch;

                if (launch.payload_precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16)
                {
                    constexpr float kScale = 4096.0f;
                    constexpr float kClamp = 16000.0f;
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst);
#pragma unroll 1
                    for (std::uint32_t c = threadIdx.x; c < width_u; c += blockDim.x)
                        dst_i32[c] = __float2int_rn(fmaxf(-kClamp, fminf(kClamp, src[c])) * kScale);
                    slot_epoch_word |= kMoENodeLocalSlotEpochWideBit;
                }
                else
                {
                    copyHiddenRowCoalesced(src, dst, width_u);
                }
                __syncthreads();
                if (threadIdx.x == 0u)
                    launch.lane.slot_epochs[slot] = slot_epoch_word;
                wrote_peer = true;
            }
        }
        if (shared_src != nullptr && launch.lane.shared_payload != nullptr && live_rows > 0u)
        {
            const bool sh_vec4_ok =
                ((width_u & 3u) == 0u) &&
                (((reinterpret_cast<std::uintptr_t>(shared_src) |
                   reinterpret_cast<std::uintptr_t>(launch.lane.shared_payload)) &
                  15u) == 0u);
            if (live_rows <= 16u && sh_vec4_ok && num_ctas >= live_rows)
            {
                const std::uint32_t ctas_per_row = num_ctas / live_rows;
                const std::uint32_t row = cta_id / ctas_per_row;
                const std::uint32_t sub = cta_id - row * ctas_per_row;
                if (row < live_rows)
                {
                    wrote_peer = true;
                    const std::uint32_t vecs = width_u >> 2u;
                    const std::uint32_t vecs_per_sub = (vecs + ctas_per_row - 1u) / ctas_per_row;
                    const std::uint32_t vc_begin = sub * vecs_per_sub;
                    const std::uint32_t vc_end =
                        (vc_begin + vecs_per_sub < vecs) ? (vc_begin + vecs_per_sub) : vecs;
                    const std::size_t base = static_cast<std::size_t>(row) * width_u;
                    const auto *__restrict__ s4 = reinterpret_cast<const float4 *>(shared_src + base);
                    auto *__restrict__ d4 = reinterpret_cast<float4 *>(launch.lane.shared_payload + base);
#pragma unroll 1
                    for (std::uint32_t vc = vc_begin + threadIdx.x; vc < vc_end; vc += blockDim.x)
                        d4[vc] = s4[vc];
                }
            }
            else
            {
#pragma unroll 1
                for (std::uint32_t row = cta_id; row < live_rows; row += num_ctas)
                {
                    const std::size_t base = static_cast<std::size_t>(row) * width_u;
                    copyHiddenRowCoalesced(shared_src + base, launch.lane.shared_payload + base, width_u);
                    wrote_peer = true;
                }
            }
            __syncthreads();
        }
        if (wrote_peer)
        {
            __syncthreads();
            if (threadIdx.x == 0u)
                __threadfence_system();
        }
    }

    static __device__ __noinline__ void phaseMappedNodeLocalFinish(
        const MoENodeLocalRoutePublishLaunch *launch_ptr,
        const NodeLocalPublishSharedState *grid_state) noexcept
    {
        if (threadIdx.x != 0u || grid_state->lane_ready == 0u) return;
        __threadfence_system();
        stSysRel64(&launch_ptr->lane.control->produced_epoch, grid_state->next_epoch);
    }

    /**
     * @brief Single-CTA M=1 fused NodeLocalRoutePublish Payload + Finish (CTA 0 only).
     *
     * Eliminates 239 redundant SM `__threadfence_system()` stalls, the second full-grid
     * cooperative `grid.sync()`, and fragmented multi-SM PCIe stores when publishing a
     * single decode token (`live_rows == 1`). CTA 0's 256 threads issue contiguous coalesced
     * `float4` bursts (`2` iters/thread for `H=2048`), write `slot_epochs`, perform ONE
     * `__threadfence_system()`, and release `produced_epoch` with 0-ULP arithmetic identity.
     */
    static __device__ __noinline__ void phaseMappedNodeLocalPublishM1SingleCta(
        const MoENodeLocalRoutePublishLaunch *launch_ptr,
        const NodeLocalPublishSharedState *grid_state,
        std::uint32_t live_route_slots,
        const float *shared_src,
        const float *cohort_route_weights) noexcept
    {
        if (grid_state->lane_ready == 0u)
            return;

        const auto &launch = *launch_ptr;
        const std::uint64_t next_epoch = grid_state->next_epoch;
        const std::uint32_t width_u = static_cast<std::uint32_t>(launch.lane.d_model);
        const std::uint32_t slots =
            live_route_slots < launch.live_route_slots ? live_route_slots : launch.live_route_slots;
        const std::uint32_t top_k_u = slots;
        const bool prefold_cohort =
            (launch.ownership == MoENodeLocalRouteOwnership::ContinuationCohort) &&
            (cohort_route_weights != nullptr) &&
            (top_k_u >= 1u) && (top_k_u <= 32u);
        const bool can_prefold_rows =
            !prefold_cohort &&
            launch.payload_precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16 &&
            launch.ownership != MoENodeLocalRouteOwnership::ContinuationCohort &&
            top_k_u >= 1u && top_k_u <= 32u;

        if (prefold_cohort)
        {
            __shared__ std::uint8_t s_row_owned[32];
            __shared__ float s_row_weights[32];
            if (threadIdx.x < top_k_u)
            {
                const std::int32_t part = launch.domain_assignment.participant_ids[threadIdx.x];
                s_row_owned[threadIdx.x] = (part >= 0) ? 1u : 0u;
                s_row_weights[threadIdx.x] = cohort_route_weights[threadIdx.x];
            }
            __syncthreads();

            const bool vec4_ok =
                ((width_u & 3u) == 0u) &&
                (((reinterpret_cast<std::uintptr_t>(launch.canonical_route_contributions) |
                   reinterpret_cast<std::uintptr_t>(launch.lane.route_payload)) &
                  15u) == 0u);
            if (vec4_ok)
            {
                const std::uint32_t vecs = width_u >> 2u;
                auto *__restrict__ dst4 = reinterpret_cast<float4 *>(launch.lane.route_payload);
#pragma unroll 1
                for (std::uint32_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll 1
                    for (std::uint32_t r = 0u; r < top_k_u; ++r)
                    {
                        if (s_row_owned[r] == 0u)
                            continue;
                        const float w = s_row_weights[r];
                        const auto *__restrict__ src4 = reinterpret_cast<const float4 *>(
                            launch.canonical_route_contributions +
                            static_cast<std::size_t>(r) * width_u);
                        const float4 v = src4[vc];
                        s0 = device_fp32_contract::add(s0, device_fp32_contract::multiply(v.x, w));
                        s1 = device_fp32_contract::add(s1, device_fp32_contract::multiply(v.y, w));
                        s2 = device_fp32_contract::add(s2, device_fp32_contract::multiply(v.z, w));
                        s3 = device_fp32_contract::add(s3, device_fp32_contract::multiply(v.w, w));
                    }
                    dst4[vc] = make_float4(s0, s1, s2, s3);
                }
            }
            else
            {
#pragma unroll 1
                for (std::uint32_t c = threadIdx.x; c < width_u; c += blockDim.x)
                {
                    float acc = 0.0f;
#pragma unroll 1
                    for (std::uint32_t r = 0u; r < top_k_u; ++r)
                    {
                        if (s_row_owned[r] == 0u)
                            continue;
                        const float v = launch.canonical_route_contributions[
                            static_cast<std::size_t>(r) * width_u + c];
                        acc = device_fp32_contract::add(
                            acc, device_fp32_contract::multiply(v, s_row_weights[r]));
                    }
                    launch.lane.route_payload[c] = acc;
                }
            }
            if (threadIdx.x == 0u)
                launch.lane.slot_epochs[0] = next_epoch;
            if (shared_src != nullptr && launch.lane.shared_payload != nullptr)
            {
                const bool sh_vec4_ok =
                    ((width_u & 3u) == 0u) &&
                    (((reinterpret_cast<std::uintptr_t>(shared_src) |
                       reinterpret_cast<std::uintptr_t>(launch.lane.shared_payload)) &
                      15u) == 0u);
                if (sh_vec4_ok)
                {
                    const std::uint32_t vecs = width_u >> 2u;
                    const auto *__restrict__ s4 = reinterpret_cast<const float4 *>(shared_src);
                    auto *__restrict__ d4 = reinterpret_cast<float4 *>(launch.lane.shared_payload);
#pragma unroll 1
                    for (std::uint32_t vc = threadIdx.x; vc < vecs; vc += blockDim.x)
                        d4[vc] = s4[vc];
                }
                else
                {
#pragma unroll 1
                    for (std::uint32_t c = threadIdx.x; c < width_u; c += blockDim.x)
                        launch.lane.shared_payload[c] = shared_src[c];
                }
            }
            __syncthreads();
            if (threadIdx.x == 0u)
            {
                __threadfence_system();
                stSysRel64(&launch.lane.control->produced_epoch, next_epoch);
            }
            return;
        }

        if (can_prefold_rows)
        {
            constexpr float kScale = 4096.0f;
            constexpr float kClamp = 16000.0f;
            auto q32 = [](float v) -> std::int32_t {
                return __float2int_rn(fmaxf(-kClamp, fminf(kClamp, v)) * kScale);
            };
            std::uint32_t owned_mask = 0u;
#pragma unroll 1
            for (std::uint32_t r = 0u; r < top_k_u; ++r)
            {
                if (launch.domain_assignment.participant_ids[r] == launch.lane.producer_participant)
                    owned_mask |= (std::uint32_t{1} << r);
            }
            if (owned_mask != 0u)
            {
                const std::uint32_t first_r =
                    static_cast<std::uint32_t>(__ffs(static_cast<int>(owned_mask)) - 1);
                float *dst = launch.lane.route_payload + static_cast<std::size_t>(first_r) * width_u;
                auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst);
#pragma unroll 1
                for (std::uint32_t c = threadIdx.x; c < width_u; c += blockDim.x)
                {
                    std::int32_t acc = 0;
                    std::uint32_t rem = owned_mask;
#pragma unroll 1
                    while (rem != 0u)
                    {
                        const std::uint32_t r =
                            static_cast<std::uint32_t>(__ffs(static_cast<int>(rem)) - 1);
                        rem &= (rem - 1u);
                        acc += q32(launch.canonical_route_contributions[
                            static_cast<std::size_t>(r) * width_u + c]);
                    }
                    dst_i32[c] = acc;
                }
                if (threadIdx.x < top_k_u && ((owned_mask & (std::uint32_t{1} << threadIdx.x)) != 0u))
                {
                    const std::uint64_t ew = (threadIdx.x == first_r)
                        ? (next_epoch | kMoENodeLocalSlotEpochWideBit)
                        : (next_epoch | kMoENodeLocalSlotEpochFoldedZeroBit);
                    launch.lane.slot_epochs[threadIdx.x] = ew;
                }
            }
        }
        else
        {
#pragma unroll 1
            for (std::uint32_t slot = 0u; slot < slots; ++slot)
            {
                const std::int32_t assigned = launch.domain_assignment.participant_ids[slot];
                const bool owned =
                    launch.ownership == MoENodeLocalRouteOwnership::ContinuationCohort
                        ? (assigned >= 0)
                        : (assigned == launch.lane.producer_participant);
                if (!owned)
                    continue;
                const std::size_t base = static_cast<std::size_t>(slot) * width_u;
                const float *src = launch.canonical_route_contributions + base;
                float *dst = launch.lane.route_payload + base;
                std::uint64_t slot_epoch_word = next_epoch;
                if (launch.payload_precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16)
                {
                    constexpr float kScale = 4096.0f;
                    constexpr float kClamp = 16000.0f;
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst);
#pragma unroll 1
                    for (std::uint32_t c = threadIdx.x; c < width_u; c += blockDim.x)
                        dst_i32[c] = __float2int_rn(fmaxf(-kClamp, fminf(kClamp, src[c])) * kScale);
                    slot_epoch_word |= kMoENodeLocalSlotEpochWideBit;
                }
                else
                {
#pragma unroll 1
                    for (std::uint32_t c = threadIdx.x; c < width_u; c += blockDim.x)
                        dst[c] = src[c];
                }
                if (threadIdx.x == 0u)
                    launch.lane.slot_epochs[slot] = slot_epoch_word;
            }
        }

        if (shared_src != nullptr && launch.lane.shared_payload != nullptr)
        {
#pragma unroll 1
            for (std::uint32_t c = threadIdx.x; c < width_u; c += blockDim.x)
                launch.lane.shared_payload[c] = shared_src[c];
        }

        __syncthreads();
        if (threadIdx.x == 0u)
        {
            __threadfence_system();
            stSysRel64(&launch.lane.control->produced_epoch, next_epoch);
        }
    }

    // -------------------------------------------------------------------------
    // 1-Arg SMEM-Staged Runtime Ledger Publish & Post-MoE Scale/Zero Helpers
    // (0 extra registers in the hot 128-reg cooperative megakernel!)
    // -------------------------------------------------------------------------
    struct RuntimeLedgerArgs
    {
        DeviceMoELayerRuntime *rt;
        const DeviceMoEPlacementBank *bank;
        const std::uint8_t *local_mask;
        const float *routing_indices_out;
        const float *routing_weights_out;
        int live_rows;
        int row_capacity;
        int top_k;
        int num_experts;
        std::uint32_t flags; // bit0: filter_to_local, bit1: retain_deferred, bit2: intermediate_shard
    };

    static __device__ __noinline__ void phaseMappedPublishRuntimeLedger(const void *args_smem) noexcept
    {
        const auto &a = *reinterpret_cast<const RuntimeLedgerArgs *>(args_smem);
        DeviceMoELayerRuntime *rt = a.rt;
        if (!rt)
            return;
        const std::size_t live_slots = static_cast<std::size_t>(a.live_rows) * static_cast<std::size_t>(a.top_k);
        const std::size_t cap_slots = static_cast<std::size_t>(a.row_capacity) * static_cast<std::size_t>(a.top_k);
        const std::size_t rt_cap = static_cast<std::size_t>(rt->prefill_route_capacity);
        const std::size_t max_slots = cap_slots < rt_cap ? cap_slots : rt_cap;
        const std::size_t stride = static_cast<std::size_t>(gridDim.x) * static_cast<std::size_t>(blockDim.x);
        const std::size_t start = static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
        const int local_participant = static_cast<int>(rt->participant_id);
        const bool filter_to_local = (a.flags & 1u) != 0u;
        const bool retain_deferred = (a.flags & 2u) != 0u;
        const bool is_inter_shard = (a.flags & 4u) != 0u;
        const bool collect_decode_hist = (a.flags & 8u) != 0u;

#pragma unroll 1
        for (std::size_t s = start; s < max_slots; s += stride)
        {
            if (s < live_slots)
            {
                const std::int32_t eid = static_cast<std::int32_t>(a.routing_indices_out[s]);
                const float weight = a.routing_weights_out[s];
                int participant_id = local_participant;
                bool is_local = (a.local_mask == nullptr || (eid >= 0 && a.local_mask[eid] != 0u));
                if (filter_to_local && a.bank != nullptr && eid >= 0 && eid < a.num_experts)
                {
                    if (is_inter_shard)
                    {
                        const auto sel = selectMoEIntermediateShardMembership(
                            rt->intermediate_shard, *a.bank, eid, local_participant);
                        participant_id = sel.participant;
                        is_local = (sel.disposition == MoEIntermediateShardRowDisposition::Local);
                    }
                    else
                    {
                        participant_id = a.bank->experts[eid].owner_participant;
                        is_local = (participant_id == local_participant) && (a.bank->local_compute_mask[eid] != 0u);
                    }
                }
                const float local_w = is_local ? weight : 0.0f;
                if (rt->route_expert_ids) rt->route_expert_ids[s] = eid;
                if (rt->route_weights) rt->route_weights[s] = local_w;
                if (rt->route_participant_ids) rt->route_participant_ids[s] = participant_id;
                if (retain_deferred && s < rt->deferred_verifier_route_capacity)
                {
                    if (rt->deferred_verifier_route_expert_ids)
                        rt->deferred_verifier_route_expert_ids[s] = eid;
                    if (rt->deferred_verifier_route_participant_ids)
                        rt->deferred_verifier_route_participant_ids[s] = participant_id;
                }
                if (a.row_capacity == 1 && s < static_cast<std::size_t>(a.top_k) && s < kDeviceMoEMaxTopK)
                {
                    rt->topk_expert_ids[s] = is_local ? eid : -1;
                    rt->topk_weights[s] = local_w;
                    if (collect_decode_hist && eid >= 0 && eid < a.num_experts &&
                        eid < static_cast<std::int32_t>(kDeviceMoEMaxExperts))
                    {
                        std::uint64_t *sel_hist = nullptr;
                        std::uint64_t *loc_hist = nullptr;
                        bool admits = true;
                        if (rt->runtime_histogram_banks || rt->runtime_histogram_active_bank)
                        {
                            if (!rt->runtime_histogram_banks || !rt->runtime_histogram_active_bank)
                                asm("trap;");
                            const std::uint32_t state = *rt->runtime_histogram_active_bank;
                            if ((state & ~llaminar2::moe_runtime_abi::kHistogramWriterStateMask) != 0u)
                                asm("trap;");
                            admits =
                                (state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) == 0u;
                            const std::uint32_t bank =
                                state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask;
                            sel_hist = rt->runtime_histogram_banks[bank].selected[0];
                            loc_hist = rt->runtime_histogram_banks[bank].local[0];
                        }
                        else
                        {
                            sel_hist = rt->decode_histogram;
                            loc_hist = rt->decode_local_histogram;
                        }
                        if (admits)
                        {
                            atomicAdd(reinterpret_cast<unsigned long long *>(&sel_hist[eid]), 1ULL);
                            if (is_local)
                                atomicAdd(reinterpret_cast<unsigned long long *>(&loc_hist[eid]), 1ULL);
                        }
                    }
                }
            }
            else
            {
                if (rt->route_expert_ids) rt->route_expert_ids[s] = -1;
                if (rt->route_weights) rt->route_weights[s] = 0.0f;
                if (rt->route_participant_ids) rt->route_participant_ids[s] = -1;
            }
        }
    }

    /** @brief Single-CTA runtime route-ledger + M=1 histogram publisher for 1-wave overlapped dispatch. */
    static __device__ __noinline__ void phaseMappedPublishRuntimeLedgerSingleCta(const void *args_smem) noexcept
    {
        const auto &a = *reinterpret_cast<const RuntimeLedgerArgs *>(args_smem);
        DeviceMoELayerRuntime *rt = a.rt;
        if (!rt)
            return;
        const std::size_t live_slots = static_cast<std::size_t>(a.live_rows) * static_cast<std::size_t>(a.top_k);
        const std::size_t cap_slots = static_cast<std::size_t>(a.row_capacity) * static_cast<std::size_t>(a.top_k);
        const std::size_t rt_cap = static_cast<std::size_t>(rt->prefill_route_capacity);
        const std::size_t max_slots = cap_slots < rt_cap ? cap_slots : rt_cap;
        const int local_participant = static_cast<int>(rt->participant_id);
        const bool filter_to_local = (a.flags & 1u) != 0u;
        const bool retain_deferred = (a.flags & 2u) != 0u;
        const bool is_inter_shard = (a.flags & 4u) != 0u;
        const bool collect_decode_hist = (a.flags & 8u) != 0u;

#pragma unroll 1
        for (std::size_t s = threadIdx.x; s < max_slots; s += blockDim.x)
        {
            if (s < live_slots)
            {
                const std::int32_t eid = static_cast<std::int32_t>(a.routing_indices_out[s]);
                const float weight = a.routing_weights_out[s];
                int participant_id = local_participant;
                bool is_local = (a.local_mask == nullptr || (eid >= 0 && a.local_mask[eid] != 0u));
                if (filter_to_local && a.bank != nullptr && eid >= 0 && eid < a.num_experts)
                {
                    if (is_inter_shard)
                    {
                        const auto sel = selectMoEIntermediateShardMembership(
                            rt->intermediate_shard, *a.bank, eid, local_participant);
                        participant_id = sel.participant;
                        is_local = (sel.disposition == MoEIntermediateShardRowDisposition::Local);
                    }
                    else
                    {
                        participant_id = a.bank->experts[eid].owner_participant;
                        is_local = (participant_id == local_participant) && (a.bank->local_compute_mask[eid] != 0u);
                    }
                }
                const float local_w = is_local ? weight : 0.0f;
                if (rt->route_expert_ids) rt->route_expert_ids[s] = eid;
                if (rt->route_weights) rt->route_weights[s] = local_w;
                if (rt->route_participant_ids) rt->route_participant_ids[s] = participant_id;
                if (retain_deferred && s < rt->deferred_verifier_route_capacity)
                {
                    if (rt->deferred_verifier_route_expert_ids)
                        rt->deferred_verifier_route_expert_ids[s] = eid;
                    if (rt->deferred_verifier_route_participant_ids)
                        rt->deferred_verifier_route_participant_ids[s] = participant_id;
                }
                if (a.row_capacity == 1 && s < static_cast<std::size_t>(a.top_k) && s < kDeviceMoEMaxTopK)
                {
                    rt->topk_expert_ids[s] = is_local ? eid : -1;
                    rt->topk_weights[s] = local_w;
                    if (collect_decode_hist && eid >= 0 && eid < a.num_experts &&
                        eid < static_cast<std::int32_t>(kDeviceMoEMaxExperts))
                    {
                        std::uint64_t *sel_hist = nullptr;
                        std::uint64_t *loc_hist = nullptr;
                        bool admits = true;
                        if (rt->runtime_histogram_banks || rt->runtime_histogram_active_bank)
                        {
                            if (!rt->runtime_histogram_banks || !rt->runtime_histogram_active_bank)
                                asm("trap;");
                            const std::uint32_t state = *rt->runtime_histogram_active_bank;
                            if ((state & ~llaminar2::moe_runtime_abi::kHistogramWriterStateMask) != 0u)
                                asm("trap;");
                            admits =
                                (state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) == 0u;
                            const std::uint32_t bank =
                                state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask;
                            sel_hist = rt->runtime_histogram_banks[bank].selected[0];
                            loc_hist = rt->runtime_histogram_banks[bank].local[0];
                        }
                        else
                        {
                            sel_hist = rt->decode_histogram;
                            loc_hist = rt->decode_local_histogram;
                        }
                        if (admits)
                        {
                            atomicAdd(reinterpret_cast<unsigned long long *>(&sel_hist[eid]), 1ULL);
                            if (is_local)
                                atomicAdd(reinterpret_cast<unsigned long long *>(&loc_hist[eid]), 1ULL);
                        }
                    }
                }
            }
            else
            {
                if (rt->route_expert_ids) rt->route_expert_ids[s] = -1;
                if (rt->route_weights) rt->route_weights[s] = 0.0f;
                if (rt->route_participant_ids) rt->route_participant_ids[s] = -1;
            }
        }
    }

    /** @brief Zero non-local `route_partials` slots across a subset of CTAs during 1-wave overlapped dispatch. */
    static __device__ __noinline__ void phaseMappedZeroNonLocalSlotsRange(
        float *route_partials,
        const float *routing_indices_out,
        const std::uint8_t *local_mask,
        int total_pairs,
        int hidden,
        int zero_cta_id,
        int zero_num_ctas) noexcept
    {
        if (local_mask == nullptr || zero_cta_id < 0 || zero_num_ctas <= 0)
            return;
        const int vecs = hidden >> 2;
        const bool vec_ok = ((hidden & 3) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(route_partials) & 15u) == 0u);
#pragma unroll 1
        for (int p = zero_cta_id; p < total_pairs; p += zero_num_ctas)
        {
            const std::int32_t eid = static_cast<std::int32_t>(routing_indices_out[p]);
            if (local_mask[eid] != 0u)
                continue;
            float *dst = route_partials + static_cast<std::size_t>(p) * static_cast<unsigned>(hidden);
            if (vec_ok)
            {
                auto *dst4 = reinterpret_cast<float4 *>(dst);
                const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                for (int v = static_cast<int>(threadIdx.x); v < vecs; v += 256)
                    dst4[v] = z;
            }
            else
            {
#pragma unroll 1
                for (int c = static_cast<int>(threadIdx.x); c < hidden; c += 256)
                    dst[c] = 0.0f;
            }
        }
    }

    struct PostScaleZeroArgs
    {
        float *route_partials;
        const float *routing_indices_out;
        const float *routing_weights_out;
        const std::uint8_t *local_mask;
        int total_pairs;
        int hidden;
        std::uint32_t do_preweight;
    };

    static __device__ __noinline__ void phaseMappedPostScaleAndZero(const void *args_smem) noexcept
    {
        const auto &a = *reinterpret_cast<const PostScaleZeroArgs *>(args_smem);
        const bool do_preweight = (a.do_preweight != 0u);
        if (!do_preweight && a.local_mask == nullptr)
            return;
        const int vecs = a.hidden >> 2;
        const bool vec_ok = ((a.hidden & 3) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(a.route_partials) & 15u) == 0u);
        const int num_ctas = static_cast<int>(gridDim.x);

#pragma unroll 1
        for (int p = static_cast<int>(blockIdx.x); p < a.total_pairs; p += num_ctas)
        {
            const std::int32_t eid = static_cast<std::int32_t>(a.routing_indices_out[p]);
            const bool is_local = (a.local_mask == nullptr || a.local_mask[eid] != 0u);
            float *dst = a.route_partials + static_cast<std::size_t>(p) * static_cast<unsigned>(a.hidden);
            if (!is_local)
            {
                if (vec_ok)
                {
                    auto *dst4 = reinterpret_cast<float4 *>(dst);
                    const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
                    for (int v = static_cast<int>(threadIdx.x); v < vecs; v += 256)
                        dst4[v] = z;
                }
                else
                {
#pragma unroll 1
                    for (int c = static_cast<int>(threadIdx.x); c < a.hidden; c += 256)
                        dst[c] = 0.0f;
                }
            }
            else if (do_preweight)
            {
                const float rw = a.routing_weights_out[p];
                if (vec_ok)
                {
                    auto *dst4 = reinterpret_cast<float4 *>(dst);
#pragma unroll 1
                    for (int v = static_cast<int>(threadIdx.x); v < vecs; v += 256)
                    {
                        float4 x = dst4[v];
                        x.x = __fmul_rn(rw, x.x);
                        x.y = __fmul_rn(rw, x.y);
                        x.z = __fmul_rn(rw, x.z);
                        x.w = __fmul_rn(rw, x.w);
                        dst4[v] = x;
                    }
                }
                else
                {
#pragma unroll 1
                    for (int c = static_cast<int>(threadIdx.x); c < a.hidden; c += 256)
                        dst[c] = __fmul_rn(rw, dst[c]);
                }
            }
        }
    }

    /**
     * @brief Single-CTA leaf ticket publish (M=1..16 decode/verifier / empty bucket).
     *
     * Kept as an internal `static __device__ __noinline__` helper (rather than an
     * `extern __device__` cross-TU ABI call) so `ptxas` knows its exact register
     * footprint and preserves `0 B` register spills across `sm_80;86;89;90` inside
     * the 128-reg `__launch_bounds__(256, 2)` persistent megakernel shards.
     */
    static __device__ __noinline__ void phaseMappedTicketPublishSingleCta(
        const mapped_overlay::MappedTicketPublishBinding *tp,
        int live_rows) noexcept
    {
        if (!tp || !tp->valid())
            return;
        const int clamped_rows =
            live_rows < 0 ? 0 : (live_rows > tp->bucket_rows ? tp->bucket_rows : live_rows);
        const bool use_exact_q8 =
            (tp->hidden_wire_encoding_dst != nullptr) &&
            (clamped_rows > 0) &&
            ((tp->d_model & 31) == 0);
        if (threadIdx.x == 0u)
        {
            if (tp->logical_row_count_dst != nullptr)
            {
                const std::int32_t published_rows = tp->logical_row_count_src != nullptr
                    ? *tp->logical_row_count_src
                    : static_cast<std::int32_t>(clamped_rows);
                *tp->logical_row_count_dst = published_rows;
            }
            if (tp->residency_epoch_dst != nullptr && tp->residency_epoch_src != nullptr)
                *tp->residency_epoch_dst = *tp->residency_epoch_src;
            if (tp->hidden_wire_encoding_dst != nullptr)
                *tp->hidden_wire_encoding_dst = use_exact_q8 ? 1u : 0u;
        }
        const std::size_t route_elems =
            static_cast<std::size_t>(clamped_rows) * static_cast<std::size_t>(tp->top_k);
        if (tp->routing_indices_src != nullptr && tp->routing_weights_src != nullptr)
        {
#pragma unroll 1
            for (std::size_t i = threadIdx.x; i < route_elems; i += blockDim.x)
            {
                tp->routing_indices_dst[i] = tp->routing_indices_src[i];
                tp->routing_weights_dst[i] = tp->routing_weights_src[i];
            }
        }
        if (use_exact_q8)
        {
            // Zero-SMEM, zero-shuffle, zero-division, 0-ULP ExactQ8 wire packer matching
            // DeviceQ8ActivationNumericalContract identically across M=1 and M=2..16.
            // Eliminates CPU:0 FP32->Q8 re-quantization AND cuts PCIe hidden traffic 3.56x.
            const std::uint32_t width = static_cast<std::uint32_t>(tp->d_model);
            const std::uint32_t num_blocks = width >> 5u;
            const std::uint32_t urows = static_cast<std::uint32_t>(clamped_rows);
            const std::uint32_t stride = blockDim.x;
            auto pack4q = [](float4 t, float inv_s) __attribute__((always_inline)) -> std::uint32_t {
                const std::uint32_t b0 = static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(
                        device_q8_activation_contract::quantizePreparedInverse(t.x, inv_s))));
                const std::uint32_t b1 = static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(
                        device_q8_activation_contract::quantizePreparedInverse(t.y, inv_s))));
                const std::uint32_t b2 = static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(
                        device_q8_activation_contract::quantizePreparedInverse(t.z, inv_s))));
                const std::uint32_t b3 = static_cast<std::uint32_t>(
                    static_cast<std::uint8_t>(static_cast<std::int8_t>(
                        device_q8_activation_contract::quantizePreparedInverse(t.w, inv_s))));
                return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            };
            std::uint32_t r = 0u;
            std::uint32_t b = threadIdx.x;
#pragma unroll 1
            while (b >= num_blocks && r < urows)
            {
                b -= num_blocks;
                ++r;
            }
#pragma unroll 1
            while (r < urows)
            {
                const float *src_row = tp->hidden_rows_src + static_cast<std::size_t>(r) * width;
                float *dst_row = tp->hidden_rows_dst + static_cast<std::size_t>(r) * width;
                const float4 *bsrc = reinterpret_cast<const float4 *>(src_row) + (b << 3u);
                float abs_v = 0.0f;
#pragma unroll 1
                for (std::uint32_t v = 0u; v < 8u; ++v)
                {
                    const float4 t = __ldg(bsrc + v);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.x);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.y);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.z);
                    abs_v = device_q8_activation_contract::maximumAbsoluteValue(abs_v, t.w);
                }
                const float s = device_q8_activation_contract::scale(abs_v);
                const float inv_s = device_fp32_contract::reciprocalPositive(s);
                reinterpret_cast<float *>(
                    reinterpret_cast<std::uint8_t *>(dst_row) + width)[b] = s;
                auto *dst_u4 = reinterpret_cast<uint4 *>(dst_row) + (b << 1u);
#pragma unroll 1
                for (std::uint32_t h = 0u; h < 2u; ++h)
                {
                    const std::uint32_t v0 = h << 2u;
                    dst_u4[h] = make_uint4(
                        pack4q(__ldg(bsrc + v0 + 0u), inv_s),
                        pack4q(__ldg(bsrc + v0 + 1u), inv_s),
                        pack4q(__ldg(bsrc + v0 + 2u), inv_s),
                        pack4q(__ldg(bsrc + v0 + 3u), inv_s));
                }
                b += stride;
#pragma unroll 1
                while (b >= num_blocks && r < urows)
                {
                    b -= num_blocks;
                    ++r;
                }
            }
        }
        else
        {
            const std::size_t hidden_elems =
                static_cast<std::size_t>(clamped_rows) * static_cast<std::size_t>(tp->d_model);
            const bool vec4_ok =
                ((tp->d_model & 3) == 0) &&
                (((reinterpret_cast<std::uintptr_t>(tp->hidden_rows_src) |
                   reinterpret_cast<std::uintptr_t>(tp->hidden_rows_dst)) & 15u) == 0u);
            if (vec4_ok)
            {
                const auto *src4 = reinterpret_cast<const float4 *>(tp->hidden_rows_src);
                auto *dst4 = reinterpret_cast<float4 *>(tp->hidden_rows_dst);
                const std::size_t vecs = hidden_elems >> 2u;
#pragma unroll 1
                for (std::size_t i = threadIdx.x; i < vecs; i += blockDim.x)
                    dst4[i] = src4[i];
            }
            else
            {
#pragma unroll 1
                for (std::size_t i = threadIdx.x; i < hidden_elems; i += blockDim.x)
                    tp->hidden_rows_dst[i] = tp->hidden_rows_src[i];
            }
        }
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            __threadfence_system();
            stSysRel64(tp->publication_signal_dst, std::uint64_t{1u});
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::protocol

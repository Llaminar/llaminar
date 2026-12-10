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

    __device__ __forceinline__ bool usePrefillFixedWire(
        MoEOverlayActivationPrefillWirePolicy policy,
        MoEOverlayInferenceGraphRole role) noexcept
    {
        return policy == MoEOverlayActivationPrefillWirePolicy::FixedPoint32Adaptive16 &&
               role == MoEOverlayInferenceGraphRole::MainPrefill;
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
                    const bool current_pub = moeOverlayActivationAdmissionPublicationCurrent(
                        sm.identity.epoch_generation,
                        [&]() { return ldSysAcq64(&control->identity.epoch_generation); },
                        [&]() { return ldSysAcq64(&control->admission.ready_signal); });
                    const auto st = static_cast<MoEOverlayActivationEndpointState>(sm.status.state);
                    bool ctrl_ok =
                        sm.channel.magic == kMoEOverlayActivationMagic &&
                        sm.channel.abi_version == kMoEOverlayActivationABIVersion &&
                        sm.channel.channel_nonce != 0u &&
                        sm.channel.buffer_count == kMoEOverlayActivationBufferCount &&
                        sm.channel.stage_count != 0u &&
                        launch.stage_ordinal < sm.channel.stage_count &&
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
                        admittedPhysicalRows(sm.identity) == static_cast<std::uint64_t>(launch.physical_rows) &&
                        (launch.target_participant_id < 0 ||
                         sm.channel.target_participant_id == launch.target_participant_id) &&
                        sameDigest(sm.identity.digest, sm.admission.digest) &&
                        sameDigest(sm.status.digest, sm.identity.digest) &&
                        sm.status.generation == sm.identity.epoch_generation &&
                        (st == MoEOverlayActivationEndpointState::Armed ||
                         st == MoEOverlayActivationEndpointState::Active);
                    if (ctrl_ok)
                        ctrl_ok = sameDigest(sm.identity.digest, moeOverlayActivationIdentityDigest(sm.identity));

                    if (ctrl_ok && sm.identity.epoch_generation > sm.previous_generation)
                    {
                        sm.loop_done = 1u;
                    }
                    else if (moeOverlayActivationAdmissionWaitAborted(
                                 ldSysAcq64(&control->admission.ready_signal),
                                 [&]() { return ldSysAcq32(&control->admission.state); }))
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
                        !sbank.valid() || static_cast<std::uint64_t>(*sbank.epoch) != t_epoch ||
                        (launch.physical_rows > 1 &&
                         usePrefillFixedWire(
                             launch.prefill_wire_policy,
                             static_cast<MoEOverlayInferenceGraphRole>(sm.identity.graph_role))))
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

    /** @brief Stage-0 OriginalNativeBegin across all remote lanes (1 CTA per lane, all-thread coalesced PCIe bursts). */
    static __device__ __noinline__ void phaseMappedDispatchBeginOriginal(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        void *cta_smem) noexcept
    {
        struct BeginSmem
        {
            MoEOverlayActivationEpochIdentity identity;
            std::uint64_t timeout_ns;
            std::uint32_t selected;
            std::uint32_t ok_flag;
            std::uint32_t abort_code;
        };
        auto &sm = *reinterpret_cast<BeginSmem *>(cta_smem);
        const std::uint32_t num_ctas = gridDim.x;

#pragma unroll 1
        for (std::uint32_t li = blockIdx.x; li < lane_count; li += num_ctas)
        {
            if (lanes[li].has_begin_original == 0u)
                continue;

            const auto &launch = lanes[li].begin_original;
            auto *control = launch.control;
            if (threadIdx.x == 0u)
            {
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

            if (sm.selected != kMoEOverlayNativeInvocationNoSlot)
            {
                const auto *record = launch.original_invocations.original_slots + sm.selected;
                // Cooperative all-thread coalesced PCIe burst read of identity (~1 RTT instead of 16+ serial).
                snapshotPeerBlock(&sm.identity, &record->identity);
                __syncthreads();

                if (threadIdx.x == 0u)
                {
                    const auto gen = ldSysAcq64(&record->published_generation);
                    sm.timeout_ns = record->timeout_not_before_ns;
                    bool ok =
                        record->abi_version == kMoEOverlayNativeInvocationABIVersion &&
                        record->reserved == 0u &&
                        record->original_slot_index == sm.selected &&
                        sm.identity.original_slot_index == sm.selected &&
                        sm.identity.stage_count == launch.retained_stage_count &&
                        sm.timeout_ns != 0u &&
                        ldSysAcq64(&record->cancelled_generation) == 0u &&
                        moeOverlayNativeInvocationAdmissionMatches(
                            sm.identity, gen, control->channel, launch.physical_rows);

                    const auto pg = launch.grant->generation;
                    // Poll only the single blocking follower retirement word first while spinning (7x less PCIe traffic!).
                    while (ok)
                    {
                        bool retired = false;
                        if (pg == 0u)
                        {
                            retired = (ldSysAcq64(&control->identity.epoch_generation) == 0u);
                        }
                        else if (ldSysAcq64(&control->follower_status.payload_retired_generation) == pg &&
                                 ldSysAcq64(&control->continuation_status.payload_retired_generation) == pg &&
                                 ldSysAcq64(&control->identity.epoch_generation) == pg)
                        {
                            const auto stages = ldPeer(&control->identity.stage_count);
                            retired = (stages != 0u);
#pragma unroll 1
                            for (std::uint32_t bank = 0u; retired && bank < kMoEOverlayActivationBufferCount; ++bank)
                            {
                                if (bank >= stages) continue;
                                auto last = stages - 1u;
                                if (moeOverlayActivationBufferIndex(last) != bank) --last;
                                const auto exp = moeOverlayActivationLeasedTimelineValue(moeOverlayActivationBufferVisit(last));
                                if (ldSysAcq64(&control->buffers[bank].dispatch_signal.value) != exp ||
                                    ldSysAcq64(&control->buffers[bank].return_signal.value) != exp)
                                    retired = false;
                            }
                        }
                        if (retired)
                            break;
                        if (nativeLaneAborted(control) || ldSysAcq64(&record->cancelled_generation) != 0u)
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
                        const auto st = ldSysAcq32(&control->admission.state);
                        ok = moeOverlayNativeInvocationRearmStateAllowed(st) &&
                             casSys32(&control->admission.state, st, rawU32(MoEOverlayActivationAdmissionState::Idle));
                    }
                    if (ok)
                    {
                        ok = closeMoEOverlayActivationAdmissionPublication(
                            [&]() { return ldSysAcq64(&control->admission.ready_signal); },
                            [&](std::uint64_t expected, std::uint64_t desired) {
                                return casSys64(&control->admission.ready_signal, expected, desired);
                            });
                    }
                    sm.ok_flag = ok ? 1u : 0u;
                }
                __syncthreads();

                if (sm.ok_flag != 0u)
                {
                    // Cooperative all-thread coalesced PCIe zeroing + identity flush (~2 bursts instead of 40+ scalar).
#pragma unroll 1
                    for (std::uint32_t bank = 0u; bank < kMoEOverlayActivationBufferCount; ++bank)
                    {
                        zeroPeerWordsBlock(&control->buffers[bank].dispatch_descriptor);
                        zeroPeerWordsBlock(&control->buffers[bank].return_descriptor);
                    }
                    flushPeerBlock(&control->identity, &sm.identity);
                    __syncthreads();

                    if (threadIdx.x == 0u)
                    {
#pragma unroll 1
                        for (std::uint32_t bank = 0u; bank < kMoEOverlayActivationBufferCount; ++bank)
                        {
                            stSysRel64(&control->buffers[bank].dispatch_signal.value, 0u);
                            stSysRel64(&control->buffers[bank].return_signal.value, 0u);
                        }
#pragma unroll 1
                        for (int ep = 0; ep < 2; ++ep)
                        {
                            auto *ep_status = (ep == 0)
                                ? &control->continuation_status
                                : &control->follower_status;
                            nativeArmEndpoint(*ep_status, sm.identity);
                        }
                        control->admission.timeout_not_before_ns = sm.timeout_ns;
                        control->admission.observed_timeout_ns = 0u;
                        control->admission.digest = sm.identity.digest;
                        stSysRel64(&control->admission.last_generation, sm.identity.epoch_generation);
                        const auto code = ldSysAcq32(&control->admission.code);
                        bool ok =
                            (code == rawU32(MoEOverlayActivationStatusCode::Idle) ||
                             code == rawU32(MoEOverlayActivationStatusCode::Success)) &&
                            casSys32(&control->admission.code, code, rawU32(MoEOverlayActivationStatusCode::Success)) &&
                            ldSysAcq64(&record->cancelled_generation) == 0u &&
                            casSys32(&control->admission.state,
                                     rawU32(MoEOverlayActivationAdmissionState::Idle),
                                     rawU32(MoEOverlayActivationAdmissionState::Armed)) &&
                            publishMoEOverlayActivationAdmissionPublication(
                                [&](std::uint64_t expected, std::uint64_t desired) {
                                    return casSys64(&control->admission.ready_signal, expected, desired);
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
                if (control != nullptr)
                    nativeAbortLane(control, static_cast<MoEOverlayActivationStatusCode>(sm.abort_code));
            }
            __syncthreads();
        }
    }

    /**
     * @brief Compact route metadata for every remote lane in parallel (1 CTA per lane).
     *
     * Handles arbitrary `live_rows <= 16` (`live_rows * top_k <= 256` entries fit trivially
     * in CTA SMEM). All threads decode and validate route slots in parallel, compact in SMEM,
     * and flush both `dispatch_descriptor` and compact arrays in coalesced PCIe bursts.
     */
    static __device__ __noinline__ void phaseMappedDispatchMetadata(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        void *cta_smem) noexcept
    {
        struct MetaSmem
        {
            std::int32_t row_ids[32];
            std::int32_t entry_offsets[33];
            std::int32_t expert_ids[512];
            float route_weights[512];
            std::int32_t orig_slots[512];
            std::int32_t compact_slots[512];
            std::int32_t slot_eid[256];
            float slot_w[256];
            std::uint8_t slot_match[256];
            MoEOverlayActivationPayloadDescriptor desc_buf;
            const std::int32_t *route_participants;
            std::int32_t active_rows;
            std::uint32_t bank;
            std::uint32_t compact_rows;
            std::uint32_t compact_entries;
            std::uint32_t header_ok;
            std::uint32_t slot_invalid;
            std::uint32_t valid_flag;
        };
        auto &sm = *reinterpret_cast<MetaSmem *>(cta_smem);
        const std::uint32_t cta_id = blockIdx.x;
        const std::uint32_t num_ctas = gridDim.x;

        bool wrote_mapped = false;
#pragma unroll 1
        for (std::uint32_t li = cta_id; li < lane_count; li += num_ctas)
        {
            const auto &desc = lanes[li];
            const auto &launch = desc.packet;
            if (threadIdx.x == 0u)
            {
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
            if (sm.header_ok == 0u)
                continue;

            const std::int32_t active_rows = sm.active_rows;
            const std::int32_t top_k = launch.packet.top_k;
            const std::uint32_t total_slots = static_cast<std::uint32_t>(active_rows * top_k);

            if (total_slots <= 256u)
            {
                // All threads validate & classify every (row, slot) in parallel (1 step vs 160 serial!).
                if (threadIdx.x < total_slots)
                {
                    const std::size_t rs = threadIdx.x;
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
                    sm.slot_eid[rs] = eid;
                    sm.slot_w[rs] = rw;
                    sm.slot_match[rs] = matched;
                }
                __syncthreads();
            }

            if (threadIdx.x == 0u)
            {
                std::uint32_t crows = 0u;
                std::uint32_t centries = 0u;
                std::int32_t first_row = -1;
                bool ok = (sm.slot_invalid == 0u);
                sm.entry_offsets[0] = 0;

                if (total_slots <= 256u)
                {
                    for (std::int32_t row = 0; row < active_rows && ok; ++row)
                    {
                        const std::uint32_t row_begin = centries;
                        const std::uint32_t base_rs = static_cast<std::uint32_t>(row * top_k);
                        for (std::int32_t slot = 0; slot < top_k; ++slot)
                        {
                            const std::uint32_t rs = base_rs + static_cast<std::uint32_t>(slot);
                            if (sm.slot_match[rs] == 0u)
                                continue;
                            if (centries >= launch.packet.entry_capacity || centries >= 512u)
                            {
                                ok = false;
                                break;
                            }
                            sm.expert_ids[centries] = sm.slot_eid[rs];
                            sm.route_weights[centries] = sm.slot_w[rs];
                            sm.orig_slots[centries] = static_cast<std::int32_t>(rs);
                            sm.compact_slots[centries] = static_cast<std::int32_t>(
                                static_cast<std::uint64_t>(crows) *
                                    static_cast<std::uint64_t>(top_k) +
                                (centries - row_begin));
                            ++centries;
                        }
                        if (!ok) break;
                        if (centries == row_begin) continue;
                        if (crows >= launch.packet.row_capacity || crows >= 32u)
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
                }
                else
                {
                    const std::int32_t *route_participants = sm.route_participants;
                    for (std::int32_t row = 0; row < active_rows && ok; ++row)
                    {
                        const std::uint32_t row_begin = centries;
                        for (std::int32_t slot = 0; slot < top_k; ++slot)
                        {
                            const std::size_t route_slot =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(top_k) +
                                static_cast<std::size_t>(slot);
                            const float ef = launch.route_expert_ids_fp32[route_slot];
                            const float rw = launch.route_weights[route_slot];
                            if (!isfinite(ef) || ef < 0.0f ||
                                ef >= static_cast<float>(launch.placement.expert_count) ||
                                truncf(ef) != ef || !isfinite(rw))
                            {
                                ok = false;
                                break;
                            }
                            const std::int32_t eid = static_cast<std::int32_t>(ef);
                            const std::int32_t rp = route_participants[eid];
                            std::int32_t resolved_part = -1;
                            if (MoEOverlayRouteTarget::fromWord(rp).isCohort() &&
                                moeOverlayJointRouteWeightIsZero(rw))
                            {
                                resolved_part = -1;
                            }
                            else if (!launch.joint_route_target.resolve(eid, rp, &resolved_part))
                            {
                                ok = false;
                                break;
                            }
                            if (resolved_part != launch.target_participant_id)
                                continue;
                            if (centries >= launch.packet.entry_capacity || centries >= 512u)
                            {
                                ok = false;
                                break;
                            }
                            sm.expert_ids[centries] = eid;
                            sm.route_weights[centries] = rw;
                            sm.orig_slots[centries] = static_cast<std::int32_t>(route_slot);
                            sm.compact_slots[centries] = static_cast<std::int32_t>(
                                static_cast<std::uint64_t>(crows) *
                                    static_cast<std::uint64_t>(top_k) +
                                (centries - row_begin));
                            ++centries;
                        }
                        if (!ok) break;
                        if (centries == row_begin) continue;
                        if (crows >= launch.packet.row_capacity || crows >= 32u)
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
                }

                if (!ok)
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
                        launch.grant->live_rows = crows;
                        launch.grant->live_entries = centries;
                        launch.grant->single_row_id = (crows == 1u) ? first_row : -1;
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
                        sm.compact_rows = crows;
                        sm.compact_entries = centries;
                        sm.valid_flag = 1u;
                    }
                }
            }
            __syncthreads();
            if (sm.valid_flag == 0u)
                continue;

            // Coalesced mapped PCIe flush of dispatch_descriptor + row_ids, entry_offsets, and compact route arrays.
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
            wrote_mapped = true;
            __syncthreads();
        }
        // Each CTA that wrote system-mapped PCIe metadata must flush at system scope before
        // `grid.sync()` so CTA 0's timeline release orders every CTA's writes under PTX MCM.
        if (wrote_mapped && threadIdx.x == 0u)
            __threadfence_system();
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

    /**
     * @brief Copy live FP32 dispatch hidden rows across all CTAs (shared-physical union OR compact per-lane).
     *
     * GroupedMTPVerifier lanes always use canonical FP32 hidden wire (`FixedPoint32Adaptive16`
     * is MainPrefill-only and rejected at Stage-0 grant acquisition in this verifier kernel).
     * Eliminates per-slot uncached PCIe channel-header reads by authenticating member targets
     * directly from device-resident Stage-0-validated lane descriptors (or 1 coalesced CTA burst).
     */
    static __device__ __noinline__ void phaseMappedDispatchHidden(
        const MappedDispatchLaneDescriptor *lanes,
        std::uint32_t lane_count,
        int live_rows,
        void *cta_smem) noexcept
    {
        struct HiddenTaskSmem
        {
            const float *src_row;
            float *dst_row;
            unsigned long long *shared_bytes_out;
            std::size_t width;
            std::uint32_t active;
            MoEOverlayCachedSharedMember members[16];
            std::uint32_t member_count;
            std::uint32_t members_valid;
        };
        const std::uint32_t rows_u = static_cast<std::uint32_t>(live_rows);
        const std::uint32_t cta_id = blockIdx.x;
        const std::uint32_t num_ctas = gridDim.x;
        auto &task_sm = *reinterpret_cast<HiddenTaskSmem *>(cta_smem);
        bool wrote_mapped = false;

        // Fast zero-PCIe-read path when lane 0 publishes shared physical rows for the whole lane group.
        if (lane_count > 0u && lanes[0].uses_shared_physical_hidden != 0u &&
            lanes[0].publishes_shared_hidden != 0u &&
            lanes[0].packet.shared_row_target_count == lane_count &&
            lane_count <= 16u)
        {
            // Only active row CTAs (`cta_id < rows_u`) do any work.
            if (cta_id < rows_u)
            {
                const auto &launch = lanes[0].packet;
                const bool grant_active =
                    (launch.grant->state == rawU32(MoEOverlayActivationEndpointState::Active));
                if (grant_active)
                {
                    // Populate immutable member targets directly from device-resident `lanes[]`
                    // (authenticated against `control->channel` at Stage 0 -> ZERO PCIe reads!).
                    if (threadIdx.x < lane_count)
                    {
                        const auto &ml = lanes[threadIdx.x].packet;
                        const bool is_joint = ml.joint_route_target.enabled();
                        task_sm.members[threadIdx.x] = {
                            .target_participant_id = ml.target_participant_id,
                            .cohort_target = is_joint ? ml.joint_route_target.cohortTarget() : -1,
                            .is_joint = is_joint ? std::uint8_t{1u} : std::uint8_t{0u},
                        };
                    }
                    __syncthreads();

                    const auto bank = static_cast<std::uint32_t>(launch.placement.ticket->selector & 1u);
                    const auto *routes = selectBank(launch.placement, bank).route_participants;
                    const std::uint64_t pe = launch.grant->placement_epoch;
                    const std::size_t width = static_cast<std::size_t>(launch.packet.d_model);
#pragma unroll 1
                    for (std::uint32_t row = cta_id; row < rows_u; row += num_ctas)
                    {
                        if (threadIdx.x == 0u)
                        {
                            task_sm.active =
                                (selectMoEOverlaySharedRowWithCachedMembers(
                                     launch, routes, pe, static_cast<std::int32_t>(row),
                                     task_sm.members, lane_count) == MoEOverlaySharedRowDecision::Needed)
                                    ? 1u
                                    : 0u;
                        }
                        __syncthreads();
                        if (task_sm.active == 0u)
                            continue;
                        const std::size_t row_base = static_cast<std::size_t>(row) * width;
                        copyHiddenRowCoalesced(
                            launch.hidden_rows_fp32 + row_base,
                            launch.packet.hidden_rows_fp32 + row_base,
                            width);
                        wrote_mapped = true;
                        __syncthreads();
                        if (threadIdx.x == 0u)
                        {
                            atomicAdd(
                                reinterpret_cast<unsigned long long *>(&launch.grant->published_shared_hidden_bytes),
                                static_cast<unsigned long long>(width * sizeof(float)));
                        }
                    }
                }
            }
            if (wrote_mapped && threadIdx.x == 0u)
                __threadfence_system();
            return;
        }

        // General path: CompactRows or multi-group SharedPhysicalRows.
        const std::uint32_t total_tasks = lane_count * rows_u;
#pragma unroll 1
        for (std::uint32_t task = cta_id; task < total_tasks; task += num_ctas)
        {
            const std::uint32_t li = task / rows_u;
            const std::uint32_t row = task - li * rows_u;

            if (threadIdx.x == 0u)
            {
                task_sm.active = 0u;
                task_sm.shared_bytes_out = nullptr;
                const auto &desc = lanes[li];
                const auto &launch = desc.packet;
                if (desc.uses_shared_physical_hidden != 0u)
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
                            const std::size_t width = static_cast<std::size_t>(launch.packet.d_model);
                            const std::size_t row_base = static_cast<std::size_t>(row) * width;
                            task_sm.src_row = launch.hidden_rows_fp32 + row_base;
                            task_sm.dst_row = launch.packet.hidden_rows_fp32 + row_base;
                            task_sm.width = width;
                            task_sm.shared_bytes_out =
                                reinterpret_cast<unsigned long long *>(&launch.grant->published_shared_hidden_bytes);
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
                        const std::size_t width = static_cast<std::size_t>(launch.packet.d_model);
                        task_sm.src_row = launch.hidden_rows_fp32 + static_cast<std::size_t>(src_r) * width;
                        task_sm.dst_row = launch.packet.hidden_rows_fp32 + static_cast<std::size_t>(row) * width;
                        task_sm.width = width;
                        task_sm.active = 1u;
                    }
                }
            }
            __syncthreads();
            if (task_sm.active == 0u)
                continue;

            copyHiddenRowCoalesced(task_sm.src_row, task_sm.dst_row, task_sm.width);
            wrote_mapped = true;
            __syncthreads();
            if (threadIdx.x == 0u && task_sm.shared_bytes_out != nullptr)
            {
                atomicAdd(
                    task_sm.shared_bytes_out,
                    static_cast<unsigned long long>(task_sm.width * sizeof(float)));
            }
        }
        if (wrote_mapped && threadIdx.x == 0u)
            __threadfence_system();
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
        std::uint32_t live_rows) noexcept
    {
        if (grid_state->lane_ready == 0u) return;
        const auto &launch = *launch_ptr;
        const std::uint64_t next_epoch = grid_state->next_epoch;
        const std::size_t width = static_cast<std::size_t>(launch.lane.d_model);
        const std::uint32_t slots =
            live_route_slots < launch.live_route_slots ? live_route_slots : launch.live_route_slots;
        const std::uint32_t cta_id = blockIdx.x;
        const std::uint32_t num_ctas = gridDim.x;
        bool wrote_peer = false;

#pragma unroll 1
        for (std::uint32_t slot = cta_id; slot < slots; slot += num_ctas)
        {
            const std::int32_t assigned = launch.domain_assignment.participant_ids[slot];
            const bool owned =
                launch.ownership == MoENodeLocalRouteOwnership::ContinuationCohort
                    ? (assigned >= 0)
                    : (assigned == launch.lane.producer_participant);
            if (!owned) continue;

            const std::size_t base = static_cast<std::size_t>(slot) * width;
            const float *src = launch.canonical_route_contributions + base;
            float *dst = launch.lane.route_payload + base;
            std::uint64_t slot_epoch_word = next_epoch;

            if (launch.payload_precision == MoENodeLocalRoutePayloadPrecision::FixedPoint32Adaptive16)
            {
                constexpr float kScale = 4096.0f;
                constexpr float kClamp = 16000.0f;
                const bool fast_aligned =
                    (width & 7u) == 0u && width <= static_cast<std::size_t>(blockDim.x) * 16u &&
                    (((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) & 15u) == 0u);
                if (fast_aligned)
                {
                    const std::size_t chunks = width >> 3u;
                    const auto *src4 = reinterpret_cast<const float4 *>(src);
                    std::int32_t qb[2][8];
                    int local_wide = 0;
                    auto q32 = [](float v) -> std::int32_t {
                        return __float2int_rn(fmaxf(-kClamp, fminf(kClamp, v)) * kScale);
                    };
                    for (std::size_t pass = 0u; pass < 2u; ++pass)
                    {
                        const std::size_t c = threadIdx.x + pass * blockDim.x;
                        if (c < chunks)
                        {
                            const float4 lo = src4[c * 2u];
                            const float4 hi = src4[c * 2u + 1u];
                            qb[pass][0] = q32(lo.x); qb[pass][1] = q32(lo.y);
                            qb[pass][2] = q32(lo.z); qb[pass][3] = q32(lo.w);
                            qb[pass][4] = q32(hi.x); qb[pass][5] = q32(hi.y);
                            qb[pass][6] = q32(hi.z); qb[pass][7] = q32(hi.w);
#pragma unroll
                            for (int j = 0; j < 8; ++j)
                                if (qb[pass][j] < -32768 || qb[pass][j] > 32767) local_wide = 1;
                        }
                    }
                    if (!__syncthreads_or(local_wide))
                    {
                        auto *dst_u4 = reinterpret_cast<uint4 *>(dst);
                        auto pk2 = [](std::int32_t a, std::int32_t b) -> std::uint32_t {
                            return static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(a))) |
                                   (static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(b))) << 16u);
                        };
                        for (std::size_t pass = 0u; pass < 2u; ++pass)
                        {
                            const std::size_t c = threadIdx.x + pass * blockDim.x;
                            if (c < chunks)
                                dst_u4[c] = make_uint4(pk2(qb[pass][0], qb[pass][1]), pk2(qb[pass][2], qb[pass][3]),
                                                       pk2(qb[pass][4], qb[pass][5]), pk2(qb[pass][6], qb[pass][7]));
                        }
                    }
                    else
                    {
                        auto *dst_i4 = reinterpret_cast<int4 *>(dst);
                        for (std::size_t pass = 0u; pass < 2u; ++pass)
                        {
                            const std::size_t c = threadIdx.x + pass * blockDim.x;
                            if (c < chunks)
                            {
                                dst_i4[c * 2u] = make_int4(qb[pass][0], qb[pass][1], qb[pass][2], qb[pass][3]);
                                dst_i4[c * 2u + 1u] = make_int4(qb[pass][4], qb[pass][5], qb[pass][6], qb[pass][7]);
                            }
                        }
                        slot_epoch_word |= (std::uint64_t{1} << 63u);
                    }
                }
                else
                {
                    auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst);
                    for (std::size_t c = threadIdx.x; c < width; c += blockDim.x)
                        dst_i32[c] = __float2int_rn(fmaxf(-kClamp, fminf(kClamp, src[c])) * kScale);
                    slot_epoch_word |= (std::uint64_t{1} << 63u);
                }
            }
            else
            {
                copyHiddenRowCoalesced(src, dst, width);
            }
            __syncthreads();
            if (threadIdx.x == 0u)
                launch.lane.slot_epochs[slot] = slot_epoch_word;
            wrote_peer = true;
        }
        if (shared_src != nullptr && launch.lane.shared_payload != nullptr)
        {
#pragma unroll 1
            for (std::uint32_t row = cta_id; row < live_rows; row += num_ctas)
            {
                const std::size_t base = static_cast<std::size_t>(row) * width;
                copyHiddenRowCoalesced(shared_src + base, launch.lane.shared_payload + base, width);
                wrote_peer = true;
            }
            __syncthreads();
        }
        if (wrote_peer && threadIdx.x == 0u)
            __threadfence_system();
    }

    static __device__ __noinline__ void phaseMappedNodeLocalFinish(
        const MoENodeLocalRoutePublishLaunch *launch_ptr,
        const NodeLocalPublishSharedState *grid_state) noexcept
    {
        if (threadIdx.x != 0u || grid_state->lane_ready == 0u) return;
        __threadfence_system();
        stSysRel64(&launch_ptr->lane.control->produced_epoch, grid_state->next_epoch);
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
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn::protocol

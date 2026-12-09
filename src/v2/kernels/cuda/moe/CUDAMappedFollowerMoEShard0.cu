/**
 * @file CUDAMappedFollowerMoEShard0.cu
 * @brief Shard 0 of resident CUDA mapped follower megakernel: standard K-quants, legacy, Q8_0, MXFP4, Q2_0, Stage-0 grant kernel, and host launch bridge.
 */
#include "kernels/cuda/moe/CUDAMappedFollowerMoEBody.cuh"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <sstream>
#include <stdexcept>
#include <string>

namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::mapped_follower_moe
{
    const void *cudaMappedFollowerMoEShard0Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        using namespace detail;
        std::uint8_t g = 0u;
        std::uint8_t d = 0u;
        if (!extractSingleCodebookBit(gate_mask, g) || !extractSingleCodebookBit(down_mask, d))
            return nullptr;

#define LLAMINAR_CUDA_FOLLOWER_PAIR(G, D) \
    if (g == (G) && d == (D))             \
        return reinterpret_cast<const void *>(&cudaMappedFollowerMoEKernel<(G), (D)>);

        // Primary Q4_K / Q5_K / Q6_K / Q8_0 mixed and homogeneous pairs.
        LLAMINAR_CUDA_FOLLOWER_PAIR(5u, 7u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(5u, 19u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(7u, 19u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(5u, 8u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(7u, 8u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(8u, 19u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(5u, 5u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(7u, 7u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(8u, 8u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(19u, 19u)

        // Legacy and remaining K-quant / MXFP4 / Q2_0 homogeneous & mixed pairs.
        LLAMINAR_CUDA_FOLLOWER_PAIR(0u, 0u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(6u, 6u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(9u, 9u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(10u, 10u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(kNativeQuantisedMXFP4Codebook, kNativeQuantisedMXFP4Codebook)
        LLAMINAR_CUDA_FOLLOWER_PAIR(kNativeQuantisedQ2_0Codebook, kNativeQuantisedQ2_0Codebook)
        LLAMINAR_CUDA_FOLLOWER_PAIR(9u, 5u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(9u, 7u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(9u, 8u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(10u, 5u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(10u, 7u)
        LLAMINAR_CUDA_FOLLOWER_PAIR(10u, 8u)

#undef LLAMINAR_CUDA_FOLLOWER_PAIR
        return nullptr;
    }

    namespace
    {
        using ChannelRecord = decltype(MoEOverlayActivationEpochControl::channel);
        using IdentityRecord = decltype(MoEOverlayActivationEpochControl::identity);
        using AdmissionRecord = decltype(MoEOverlayActivationEpochControl::admission);
        using StatusRecord = decltype(MoEOverlayActivationEpochControl::follower_status);

        /** @brief Coalesced `__shared__` staging for Stage 0 grant acquisition (zero local memory). */
        struct alignas(64) Stage0GrantShared
        {
            alignas(64) std::uint64_t channel_words[sizeof(ChannelRecord) / sizeof(std::uint64_t)];
            alignas(64) std::uint64_t identity_words[sizeof(IdentityRecord) / sizeof(std::uint64_t)];
            alignas(64) std::uint64_t admission_words[sizeof(AdmissionRecord) / sizeof(std::uint64_t)];
            alignas(64) std::uint64_t status_words[sizeof(StatusRecord) / sizeof(std::uint64_t)];
        };

        template <typename Record>
        __device__ __forceinline__ void warpSnapshotPeer(
            const Record *src,
            std::uint64_t *dst_words,
            unsigned lane) noexcept
        {
            static_assert(sizeof(Record) % sizeof(std::uint64_t) == 0u);
            constexpr unsigned kWords = static_cast<unsigned>(sizeof(Record) / sizeof(std::uint64_t));
            const auto *raw_src = reinterpret_cast<const std::uint64_t *>(src);
            for (unsigned w = lane; w < kWords; w += 32u)
                dst_words[w] = detail::loadPeerPublished(raw_src + w);
        }

        __device__ __forceinline__ std::uint64_t stage0PlacementAcquireEvidence(
            const MoEOverlayRoutePlacementDeviceBinding &placement) noexcept
        {
            if (!placement.status)
                return 0u;
            const DeviceMoEOverlayEpochStatus status = *placement.status;
            const std::uint64_t ticket_epoch = placement.ticket ? placement.ticket->epoch : 0u;
            const std::uint32_t ticket_bank = placement.ticket
                ? static_cast<std::uint32_t>(placement.ticket->selector & 1u)
                : kDeviceMoEOverlayInvalidBank;
            const auto selected = (ticket_bank < kDeviceMoEOverlayEpochBankCount)
                ? (ticket_bank == 0u ? placement.banks[0] : placement.banks[1])
                : MoEOverlayRoutePlacementBankDeviceView{};
            const std::uint64_t bank_epoch =
                selected.epoch ? static_cast<std::uint64_t>(*selected.epoch) : 0u;
            return ((status.epoch & 0xffffull) << 48u) |
                   ((ticket_epoch & 0xffffull) << 32u) |
                   ((bank_epoch & 0xffffull) << 16u) |
                   (static_cast<std::uint64_t>(status.operation & 0xffu) << 8u) |
                   static_cast<std::uint64_t>(status.code & 0xffu);
        }

        /**
         * @brief Dedicated 1-warp Stage 0 admission & grant initializer (`STACK=0, LOCAL=0`).
         *
         * Runs once per request before Layer 0, isolating the 512B mapped control
         * snapshot and 128-bit identity digest from the resident 256-thread follower
         * megakernel so every codebook specialization compiles with zero spills.
         */
        __global__ __launch_bounds__(32) void acquireCUDAMappedFollowerStage0GrantKernel(
            const __grid_constant__ MoEOverlayActivationTimelineWaitDeviceBinding admission_acquire,
            const __grid_constant__ MoEOverlayActivationDispatchConsumeLaunch dispatch_pkt)
        {
            if (blockIdx.x != 0u)
                return;
            __shared__ Stage0GrantShared sh;
            const unsigned lane = threadIdx.x;

            auto *control = const_cast<MoEOverlayActivationEpochControl *>(dispatch_pkt.control);
            auto *grant = dispatch_pkt.grant;
            if (!control || !grant || dispatch_pkt.physical_rows <= 0)
            {
                if (lane == 0u)
                {
                    detail::followerPublishFailureGranted(
                        control, grant, MoEOverlayActivationOperation::ConsumeDispatch,
                        MoEOverlayActivationStatusCode::InvalidControl,
                        dispatch_pkt.stage_ordinal, dispatch_pkt.model_layer_index, 0u);
                }
                return;
            }

            if (lane == 0u)
                detail::waitSystemAcquire64(admission_acquire);
            __syncwarp(0xffffffffu);

            const std::uint64_t previous_generation =
                __shfl_sync(0xffffffffu, lane == 0u ? grant->generation : 0ull, 0);

            int loop_state = 0; // 0 = retry, 1 = acquired, -1 = aborted
            while (loop_state == 0)
            {
                const std::uint64_t admission_timeline =
                    (lane == 0u) ? detail::loadSystemAcquire64(&control->admission.ready_signal) : 0ull;
                warpSnapshotPeer(&control->channel, sh.channel_words, lane);
                warpSnapshotPeer(&control->identity, sh.identity_words, lane);
                warpSnapshotPeer(&control->admission, sh.admission_words, lane);
                warpSnapshotPeer(&control->follower_status, sh.status_words, lane);
                __syncwarp(0xffffffffu);

                if (lane == 0u)
                {
                    const auto &ch = *reinterpret_cast<const ChannelRecord *>(sh.channel_words);
                    const auto &id = *reinterpret_cast<const IdentityRecord *>(sh.identity_words);
                    const auto &adm = *reinterpret_cast<const AdmissionRecord *>(sh.admission_words);
                    const auto &st = *reinterpret_cast<const StatusRecord *>(sh.status_words);
                    const bool current_pub = moeOverlayActivationAdmissionPublicationCurrent(
                        id.epoch_generation,
                        [&]() { return detail::loadSystemAcquire64(&control->identity.epoch_generation); },
                        [&]() { return detail::loadSystemAcquire64(&control->admission.ready_signal); });
                    const std::uint64_t admitted_rows =
                        static_cast<std::uint64_t>(id.request_count) *
                        static_cast<std::uint64_t>(id.physical_rows_per_request);
                    const auto ep_state = static_cast<MoEOverlayActivationEndpointState>(st.state);

                    const bool control_ok =
                        ch.magic == kMoEOverlayActivationMagic &&
                        ch.abi_version == kMoEOverlayActivationABIVersion &&
                        ch.channel_nonce != 0u &&
                        ch.buffer_count == kMoEOverlayActivationBufferCount &&
                        ch.stage_count != 0u &&
                        dispatch_pkt.stage_ordinal < ch.stage_count &&
                        admission_timeline == kMoEOverlayActivationAdmissionTimeline &&
                        adm.ready_signal == kMoEOverlayActivationAdmissionTimeline &&
                        current_pub &&
                        adm.state == detail::rawEnum(MoEOverlayActivationAdmissionState::Armed) &&
                        id.epoch_generation != 0u &&
                        id.stage_count == ch.stage_count &&
                        id.lane_ordinal == ch.lane_ordinal &&
                        id.return_role == ch.return_role &&
                        id.cohort_target == ch.cohort_target &&
                        moeOverlayActivationReturnRoleValid(id.return_role) &&
                        id.channel_nonce == ch.channel_nonce &&
                        id.workspace_generation == ch.workspace_generation &&
                        id.stage_manifest_digest == ch.stage_manifest_digest &&
                        id.source_world_rank == ch.source_world_rank &&
                        id.target_world_rank == ch.target_world_rank &&
                        id.source_participant_id == ch.source_participant_id &&
                        id.target_participant_id == ch.target_participant_id &&
                        id.source_tier_priority == ch.source_tier_priority &&
                        id.target_tier_priority == ch.target_tier_priority &&
                        id.source_domain_ordinal == ch.source_domain_ordinal &&
                        id.target_domain_ordinal == ch.target_domain_ordinal &&
                        id.graph_role < 32u &&
                        (ch.graph_role_mask & (std::uint32_t{1} << id.graph_role)) != 0u &&
                        admitted_rows == static_cast<std::uint64_t>(dispatch_pkt.physical_rows) &&
                        detail::sameDigest(id.digest, adm.digest) &&
                        detail::sameDigest(id.digest, moeOverlayActivationIdentityDigest(id)) &&
                        detail::sameDigest(st.digest, id.digest) &&
                        st.generation == id.epoch_generation &&
                        (ep_state == MoEOverlayActivationEndpointState::Armed ||
                         ep_state == MoEOverlayActivationEndpointState::Active);

                    if (control_ok && id.epoch_generation > previous_generation)
                    {
                        loop_state = 1;
                    }
                    else if (moeOverlayActivationAdmissionWaitAborted(
                                 detail::loadSystemAcquire64(&control->admission.ready_signal),
                                 [&]() { return detail::loadSystemAcquire32(&control->admission.state); }))
                    {
                        loop_state = -1;
                    }
                    else
                    {
#if defined(__CUDA_ARCH__)
                        __nanosleep(64u);
#endif
                    }
                }
                loop_state = __shfl_sync(0xffffffffu, loop_state, 0);
            }

            if (lane != 0u)
                return;

            const auto &id_final = *reinterpret_cast<const IdentityRecord *>(sh.identity_words);
            bool ok = (loop_state == 1) && dispatch_pkt.placement.valid();
            std::uint64_t placement_epoch = 0u;
            if (ok)
            {
                const std::uint64_t ticket_epoch = dispatch_pkt.placement.ticket->epoch;
                const std::uint64_t ticket_selector = dispatch_pkt.placement.ticket->selector;
                const std::uint32_t bank_idx = static_cast<std::uint32_t>(ticket_selector & 1u);
                const std::uint64_t sel_gen = ticket_selector >> 1u;
                const auto selected = (bank_idx == 0u)
                    ? dispatch_pkt.placement.banks[0]
                    : dispatch_pkt.placement.banks[1];
                ok = ticket_epoch != 0u &&
                     ticket_epoch >= id_final.placement_epoch_floor &&
                     sel_gen != 0u &&
                     bank_idx < kDeviceMoEOverlayEpochBankCount &&
                     selected.valid() &&
                     static_cast<std::uint64_t>(*selected.epoch) == ticket_epoch;
                placement_epoch = ticket_epoch;
            }

            if (!ok)
            {
                detail::followerPublishFailureGranted(
                    control, grant, MoEOverlayActivationOperation::ConsumeDispatch,
                    MoEOverlayActivationStatusCode::InvalidControl,
                    dispatch_pkt.stage_ordinal, dispatch_pkt.model_layer_index,
                    stage0PlacementAcquireEvidence(dispatch_pkt.placement));
                return;
            }

            grant->digest = id_final.digest;
            grant->generation = id_final.epoch_generation;
            grant->placement_epoch = placement_epoch;
            grant->published_payload_bytes = 0u;
            grant->published_live_rows = 0u;
            grant->published_live_entries = 0u;
            grant->published_stage_count = 0u;
            grant->published_shared_hidden_bytes = 0u;
            grant->live_rows = 0u;
            grant->live_entries = 0u;
            grant->stage_count = id_final.stage_count;
            grant->physical_rows = dispatch_pkt.physical_rows;
            grant->last_published_stage = -1;
            grant->last_consumed_stage = -1;
            grant->single_row_id = -1;
            grant->endpoint = detail::rawEnum(MoEOverlayActivationEndpoint::Follower);
            grant->state = detail::rawEnum(MoEOverlayActivationEndpointState::Active);
            grant->code = detail::rawEnum(MoEOverlayActivationStatusCode::Success);
            grant->graph_role = static_cast<MoEOverlayInferenceGraphRole>(id_final.graph_role);
            grant->original_slot_index = id_final.original_slot_index;
            grant->channel_cohort_target = id_final.cohort_target;
            grant->channel_return_role = id_final.return_role;
        }
    } // namespace

    PreparedMappedFollowerMoE prepareMappedFollowerMoE(
        DeviceId device,
        const MappedFollowerMoEArgs &args,
        std::uint64_t generation)
    {
        if (!device.is_cuda() || device.ordinal < 0 || !generation || isGraphCaptureActive())
            throw std::invalid_argument("CUDAMappedFollowerMoE requires cold preparation on its exact CUDA device");
        if (!args.scratch_header || !args.scratch_row_ids || !args.scratch_entry_offsets ||
            !args.scratch_entry_row || !args.scratch_entry_expert || !args.scratch_entry_weight ||
            !args.scratch_entry_orig_slot || !args.scratch_hidden_q8_codes ||
            !args.scratch_hidden_q8_scales || !args.scratch_swiglu_q8_codes ||
            !args.scratch_swiglu_q8_scales || !args.runtime ||
            !args.dispatch.valid() || !args.returned.valid() ||
            !args.dispatch_acquire.valid() || !args.return_publication.valid() ||
            (args.has_admission_acquire != 0u && !args.admission_acquire.valid()) ||
            args.hidden_columns <= 0 || args.routed_columns <= 0 ||
            (args.hidden_columns & 31) != 0 || (args.routed_columns & 31) != 0 ||
            args.experts <= 0 || args.top_k <= 0 || args.top_k > kMaxTopK ||
            args.physical_rows <= 0)
        {
            throw std::invalid_argument("CUDAMappedFollowerMoE received invalid aligned operands");
        }

        if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
            throw std::runtime_error("CUDAMappedFollowerMoE failed to initialize device IQ lookup tables");

        const void *fn = cudaMappedFollowerMoEKernelFunction(
            args.gate_execution_mask, args.down_execution_mask);
        if (!fn)
            throw std::invalid_argument("CUDAMappedFollowerMoE has no compiled kernel for execution masks");

        const bool is_compat = isCUDAMappedFollowerMoECompatFunction(fn);
        if (is_compat)
        {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed))
            {
                std::ostringstream oss;
                oss << std::hex << "0x" << args.gate_execution_mask << "/0x" << args.down_execution_mask;
                LOG_WARN("[CUDAMappedFollowerMoE] Guarded 19-codebook compat dispatch on CUDA:"
                         << device.ordinal << " (masks gate/down=" << oss.str() << ")");
            }
            std::ostringstream oss;
            oss << std::hex << "0x" << args.gate_execution_mask << "/0x" << args.down_execution_mask;
            PerfStatsCollector::Tags tags;
            tags.emplace("masks", oss.str());
            PerfStatsCollector::addCounter(
                "forward_graph", "cuda_mapped_follower_compat_codebook_dispatches", 1.0, "prepare",
                "CUDA:" + std::to_string(device.ordinal), std::move(tags));
        }

        // Reserve SMs for concurrent dynamic expert movement & peer transfers so
        // cooperative grid barriers never stall maintenance streams.
        const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
        const unsigned sms = static_cast<unsigned>(hardware.sm_count);
        const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
            sms > 8u ? 4u : (sms > 4u ? 2u : 0u));

        const auto adm = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
            device, fn, detail::kFollowerThreads, /*dynamic_shared=*/0u, generation,
            NativeResidentLaunchPolicy::Cooperative, co_residency);
        if (adm.resources().private_bytes != 0u)
            throw std::runtime_error("CUDAMappedFollowerMoE requires zero private memory and zero register spills");

        if (args.has_admission_acquire != 0u)
        {
            cudaFuncAttributes grant_attr{};
            const cudaError_t attr_err = cudaFuncGetAttributes(
                &grant_attr, reinterpret_cast<const void *>(&acquireCUDAMappedFollowerStage0GrantKernel));
            if (attr_err != cudaSuccess || grant_attr.localSizeBytes != 0u)
                throw std::runtime_error("CUDAMappedFollowerMoE Stage 0 grant kernel failed zero-spill admission");
        }

        const unsigned grid = std::max(1u, adm.maximumGrid());
        return PreparedMappedFollowerMoE{
            .device = device,
            .generation = generation,
            .fn = fn,
            .grid = grid,
            .admission = adm,
            .is_compat = is_compat,
        };
    }

    void launchMappedFollowerMoE(
        const PreparedMappedFollowerMoE &program,
        const MappedFollowerMoEArgs &args,
        void *stream,
        std::uint64_t generation)
    {
        if (!program.fn || !program.grid || !stream || generation != program.generation)
            throw std::invalid_argument("CUDAMappedFollowerMoE launch received invalid program, stream, or generation");

        const auto cuda_stream = static_cast<cudaStream_t>(stream);
        if (cuda_stream == cudaStreamLegacy || cuda_stream == cudaStreamPerThread)
            throw std::invalid_argument("CUDAMappedFollowerMoE forbids legacy/default streams");

        if (args.has_admission_acquire != 0u)
        {
            acquireCUDAMappedFollowerStage0GrantKernel<<<dim3(1u, 1u, 1u), dim3(32u, 1u, 1u), 0u, cuda_stream>>>(
                args.admission_acquire, args.dispatch);
            const cudaError_t grant_err = cudaGetLastError();
            if (grant_err != cudaSuccess)
                throw std::runtime_error(
                    std::string("CUDAMappedFollowerMoE Stage 0 grant launch failed: ") +
                    cudaGetErrorString(grant_err));
        }

        auto launch_args = args;
        void *params[] = {&launch_args};
        NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
            program.admission, params, program.grid, stream, generation);
    }

} // namespace llaminar2::cuda::mapped_follower_moe

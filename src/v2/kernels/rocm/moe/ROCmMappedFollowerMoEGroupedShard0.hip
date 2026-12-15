/**
 * @file ROCmMappedFollowerMoEGroupedShard0.hip
 * @brief Shard 0 of grouped M=2..16 and prefill M=17..512 resident ROCm mapped follower megakernels:
 *        standard K-quants, legacy codebooks, and host admission/launch bridges.
 */
#include "ROCmMappedFollowerMoEGroupedBody.hip.inc"
#include "ROCmMappedFollowerMoEPrefillBody.hip.inc"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm
{
    const void *fastMappedFollowerMoEGroupedShard0Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        using namespace mapped_follower_moe;
        using namespace mapped_follower_moe_grouped;
        std::uint8_t g = 0u, d = 0u;
        bool exp = false;
        if (!decodeFollowerKey(gate_mask, down_mask, g, d, exp) || exp)
            return nullptr;

#define LLAMINAR_GFOLLOWER_PAIR(G, D) \
    if (g == (G) && d == (D)) \
        return reinterpret_cast<const void *>(&fastMappedFollowerMoEGroupedKernel<(G), (D)>);

        // Primary Q4_K / Q5_K / Q6_K / Q8_0 mixed and homogeneous pairs.
        LLAMINAR_GFOLLOWER_PAIR(5u, 7u)
        LLAMINAR_GFOLLOWER_PAIR(5u, 19u)
        LLAMINAR_GFOLLOWER_PAIR(7u, 19u)
        LLAMINAR_GFOLLOWER_PAIR(5u, 8u)
        LLAMINAR_GFOLLOWER_PAIR(7u, 8u)
        LLAMINAR_GFOLLOWER_PAIR(8u, 19u)
        LLAMINAR_GFOLLOWER_PAIR(5u, 5u)
        LLAMINAR_GFOLLOWER_PAIR(7u, 7u)
        LLAMINAR_GFOLLOWER_PAIR(8u, 8u)
        LLAMINAR_GFOLLOWER_PAIR(19u, 19u)

        // Legacy and remaining K-quant homogeneous & mixed pairs.
        LLAMINAR_GFOLLOWER_PAIR(0u, 0u)
        LLAMINAR_GFOLLOWER_PAIR(6u, 6u)
        LLAMINAR_GFOLLOWER_PAIR(9u, 9u)
        LLAMINAR_GFOLLOWER_PAIR(10u, 10u)
        LLAMINAR_GFOLLOWER_PAIR(kNativeQuantisedMXFP4Codebook, kNativeQuantisedMXFP4Codebook)
        LLAMINAR_GFOLLOWER_PAIR(kNativeQuantisedQ2_0Codebook, kNativeQuantisedQ2_0Codebook)
        LLAMINAR_GFOLLOWER_PAIR(9u, 5u)
        LLAMINAR_GFOLLOWER_PAIR(9u, 7u)
        LLAMINAR_GFOLLOWER_PAIR(9u, 8u)
        LLAMINAR_GFOLLOWER_PAIR(10u, 5u)
        LLAMINAR_GFOLLOWER_PAIR(10u, 7u)
        LLAMINAR_GFOLLOWER_PAIR(10u, 8u)

#undef LLAMINAR_GFOLLOWER_PAIR
        return nullptr;
    }

    namespace
    {
        /** @brief Dedicated 1-wave Stage 0 admission and grant initializer for grouped follower. */
        __global__ __launch_bounds__(64) void acquireGroupedFollowerStage0GrantKernel(
            MoEOverlayActivationTimelineWaitDeviceBinding admission_acquire,
            MoEOverlayActivationDispatchConsumeLaunch dispatch_pkt)
        {
            if (blockIdx.x != 0u || threadIdx.x != 0u)
                return;
            moe_activation_packet_device::waitSystemAcquire64(admission_acquire);
            auto *control = const_cast<MoEOverlayActivationEpochControl *>(dispatch_pkt.control);
            if (!moe_activation_packet_device::acquireOrValidateGrant(
                    control,
                    dispatch_pkt.grant,
                    MoEOverlayActivationEndpoint::Follower,
                    MoEOverlayActivationOperation::ConsumeDispatch,
                    dispatch_pkt.stage_ordinal,
                    dispatch_pkt.physical_rows,
                    /*expected_target_participant=*/-1,
                    dispatch_pkt.placement))
            {
                moe_activation_packet_device::publishFailure(
                    control,
                    dispatch_pkt.grant,
                    MoEOverlayActivationEndpoint::Follower,
                    MoEOverlayActivationOperation::ConsumeDispatch,
                    MoEOverlayActivationStatusCode::InvalidControl,
                    dispatch_pkt.stage_ordinal,
                    dispatch_pkt.model_layer_index,
                    moe_activation_packet_device::placementAcquireEvidence(dispatch_pkt.placement));
            }
        }

        ResidentMoEPartitionPolicy makeGroupedFollowerUniformOrderedPolicy(int reduction)
        {
            const unsigned parts = MoEProjectionNumericalContract::orderedKPartitionsForWidth(reduction);
            if (parts == 0u || parts > 16u)
                throw std::invalid_argument("ROCm grouped mapped follower MoE requires valid ordered K-partition count");
            const std::uint64_t word = 0x0101010101010101ULL * static_cast<std::uint64_t>(parts);
            return ResidentMoEPartitionPolicy{word, word, word, word, parts};
        }

        void validateInSwitchP2PBinding(
            const MappedFollowerInSwitchP2PBinding &p2p,
            int physical_rows,
            const char *who)
        {
            if (p2p.peer_count == 0u)
                return;
            if (p2p.peer_count < 2u || p2p.peer_count > kMaxMappedFollowerP2PPeers ||
                p2p.my_peer_id >= p2p.peer_count ||
                p2p.clique_size < p2p.peer_count || p2p.clique_size > kMaxMappedFollowerP2PPeers ||
                p2p.my_clique_id >= p2p.clique_size ||
                p2p.max_rows < static_cast<std::uint32_t>(physical_rows))
            {
                throw std::invalid_argument(std::string(who) + " received malformed in-switch P2P peer geometry");
            }
            if (static_cast<std::uint32_t>(p2p.peer_clique_ids[p2p.my_peer_id]) != p2p.my_clique_id)
                throw std::invalid_argument(std::string(who) + " in-switch P2P self clique_id mismatch");
            for (std::uint32_t i = 0u; i < p2p.peer_count; ++i)
            {
                if (!p2p.peer_slabs[i] ||
                    (reinterpret_cast<std::uintptr_t>(p2p.peer_slabs[i]) & 63u) != 0u ||
                    static_cast<std::uint32_t>(p2p.peer_clique_ids[i]) >= p2p.clique_size)
                {
                    throw std::invalid_argument(std::string(who) + " received unaligned or null in-switch P2P peer slab");
                }
                for (std::uint32_t j = 0u; j < i; ++j)
                {
                    if (p2p.peer_slabs[i] == p2p.peer_slabs[j] ||
                        p2p.peer_clique_ids[i] == p2p.peer_clique_ids[j])
                    {
                        throw std::invalid_argument(std::string(who) + " received aliased in-switch P2P peer entries");
                    }
                }
            }
        }
    } // namespace

    PreparedMappedFollowerMoE prepareMappedFollowerMoEGrouped(
        DeviceId device,
        MappedFollowerMoEGroupedArgs &args,
        std::uint64_t generation)
    {
        if (!device.is_rocm() || !generation || isGraphCaptureActive())
            throw std::invalid_argument("ROCm grouped mapped follower MoE requires cold preparation on its exact ROCm device");
        if (!args.barrier_state || !args.scratch_header || !args.scratch_hidden_q8 || !args.scratch_gate_partials ||
            !args.scratch_row_fixed32 ||
            !args.runtime || !args.dispatch_packet.valid() || !args.dispatch_acquire.valid() ||
            !args.return_packet.valid() || !args.return_publication.valid() ||
            args.physical_rows < 2 || args.physical_rows > kMaxMappedFollowerSmallGroupedRows ||
            args.dispatch_packet.physical_rows != args.physical_rows ||
            args.return_packet.physical_rows != args.physical_rows ||
            args.hidden_columns <= 0 || args.routed_columns <= 0 ||
            (args.hidden_columns & 31) != 0 || (args.routed_columns & 31) != 0 ||
            args.experts <= 0 || args.top_k <= 0 || args.top_k > kMaxMappedFollowerGroupedTopK)
            throw std::invalid_argument("ROCm grouped mapped follower MoE requires valid aligned grouped operands");
        validateInSwitchP2PBinding(args.p2p, args.physical_rows, "ROCm grouped mapped follower MoE");

        args.routed_gate_policy = makeGroupedFollowerUniformOrderedPolicy(args.hidden_columns);
        args.routed_down_policy = makeGroupedFollowerUniformOrderedPolicy(args.routed_columns);
        args.max_group_c = 4u;

        const auto &hardware = rocmHardwareMetadata().at(device.ordinal);
        const std::uint64_t clock_rate_khz = static_cast<std::uint64_t>(rocmServiceWallClockRateKHz(hardware));
        args.wall_clock_ns_per_tick_q32 = clock_rate_khz > 0u
            ? (((std::uint64_t{1000000u} << 32) + clock_rate_khz - 1u) / clock_rate_khz)
            : 0u;

        const void *fn = fastMappedFollowerMoEGroupedKernelFunction(args.gate_execution_mask, args.down_execution_mask);
        if (!fn)
            throw std::invalid_argument("ROCm grouped mapped follower MoE has no compiled specialized kernel for execution masks");
        if (isFastMappedFollowerMoEGroupedCompatFunction(fn))
        {
            const std::string masks =
                llaminar2::kernels::formatCompatHexMask(args.gate_execution_mask) + "/" +
                llaminar2::kernels::formatCompatHexMask(args.down_execution_mask);
            llaminar2::kernels::warnGeneralCompatDispatch(
                "ROCmMappedFollowerMoEGrouped",
                llaminar2::kernels::formatCompatDeviceLabel("ROCm", device.ordinal),
                "gate/down=" + masks);
            PerfStatsCollector::Tags tags;
            tags.emplace("masks", masks);
            PerfStatsCollector::addCounter(
                "forward_graph", "rocm_mapped_follower_grouped_compat_codebook_dispatches", 1.0, "prepare",
                "ROCm:" + std::to_string(device.ordinal), std::move(tags));
        }

        NativeEmbeddingIQTables iq_tables{};
        if (!rocmNativeEmbeddingIQTableView(device.ordinal, &iq_tables))
            throw std::runtime_error("ROCm grouped mapped follower MoE could not resolve cold IQ grid addresses");

        const unsigned cus = static_cast<unsigned>(hardware.compute_units);
        const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
            cus > 8u ? 6u : (cus > 4u ? 4u : 0u));

        const auto adm = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(
            device, fn, 256u, /*dynamic_bytes=*/0u, generation,
            NativeResidentLaunchPolicy::Ordinary, co_residency);
        if (adm.resources().private_bytes != 0u)
            throw std::runtime_error("ROCm grouped mapped follower MoE requires zero private memory and zero register spills");

        const unsigned grid = std::max(1u, std::min(adm.maximumGrid(), adm.availableProcessors() * 4u));
        return PreparedMappedFollowerMoE{
            .device = device,
            .generation = generation,
            .fn = fn,
            .grid = grid,
            .block_dim = 256u,
            .dynamic_bytes = 0u,
            .resources = adm.resources(),
            .iq_tables = iq_tables,
        };
    }

    void launchMappedFollowerMoEGrouped(
        const PreparedMappedFollowerMoE &program,
        const MappedFollowerMoEGroupedArgs &args,
        void *stream,
        std::uint64_t generation)
    {
        if (!program.fn || !program.grid || !stream || generation != program.generation)
            throw std::invalid_argument("ROCm grouped mapped follower MoE launch received invalid program, stream, or generation");

        hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
        if (args.has_admission_acquire != 0u)
        {
            hipLaunchKernelGGL(
                acquireGroupedFollowerStage0GrantKernel,
                dim3(1u, 1u, 1u),
                dim3(64u, 1u, 1u),
                0u,
                hip_stream,
                args.admission_acquire,
                args.dispatch_packet);
            const hipError_t grant_err = hipGetLastError();
            if (grant_err != hipSuccess)
                throw std::runtime_error(
                    std::string("ROCm grouped mapped follower Stage 0 grant launch failed: ") +
                    hipGetErrorString(grant_err));
        }

        auto launch_args = args;
        auto iq_tables = program.iq_tables;
        void *params[] = {&launch_args, &iq_tables};
        const hipError_t err = hipLaunchKernel(
            program.fn,
            dim3(program.grid, 1u, 1u),
            dim3(program.block_dim, 1u, 1u),
            params,
            0u,
            hip_stream);
        if (err != hipSuccess)
            throw std::runtime_error(std::string("ROCm grouped mapped follower MoE launch failed: ") + hipGetErrorString(err));
    }

    const void *fastMappedFollowerMoEPrefillShard0Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        using namespace mapped_follower_moe;
        using namespace mapped_follower_moe_prefill;
        std::uint8_t g = 0u, d = 0u;
        bool exp = false;
        if (!decodeFollowerKey(gate_mask, down_mask, g, d, exp) || exp)
            return nullptr;

#define LLAMINAR_PFOLLOWER_PAIR(G, D) \
    if (g == (G) && d == (D)) \
        return reinterpret_cast<const void *>(&fastMappedFollowerMoEPrefillKernel<(G), (D)>);

        // Primary K-quant & Q8_0 pairs (UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, Q8_0, plus legacy).
        LLAMINAR_PFOLLOWER_PAIR(5u, 7u)
        LLAMINAR_PFOLLOWER_PAIR(5u, 19u)
        LLAMINAR_PFOLLOWER_PAIR(7u, 19u)
        LLAMINAR_PFOLLOWER_PAIR(5u, 8u)
        LLAMINAR_PFOLLOWER_PAIR(7u, 8u)
        LLAMINAR_PFOLLOWER_PAIR(8u, 19u)
        LLAMINAR_PFOLLOWER_PAIR(5u, 5u)
        LLAMINAR_PFOLLOWER_PAIR(7u, 7u)
        LLAMINAR_PFOLLOWER_PAIR(8u, 8u)
        LLAMINAR_PFOLLOWER_PAIR(19u, 19u)
        LLAMINAR_PFOLLOWER_PAIR(0u, 0u)
        LLAMINAR_PFOLLOWER_PAIR(6u, 6u)
        LLAMINAR_PFOLLOWER_PAIR(9u, 9u)
        LLAMINAR_PFOLLOWER_PAIR(9u, 5u)
        LLAMINAR_PFOLLOWER_PAIR(9u, 7u)
        LLAMINAR_PFOLLOWER_PAIR(9u, 8u)
        LLAMINAR_PFOLLOWER_PAIR(kNativeQuantisedMXFP4Codebook, kNativeQuantisedMXFP4Codebook)
        LLAMINAR_PFOLLOWER_PAIR(kNativeQuantisedQ2_0Codebook, kNativeQuantisedQ2_0Codebook)

#undef LLAMINAR_PFOLLOWER_PAIR
        return nullptr;
    }

    PreparedMappedFollowerMoE prepareMappedFollowerMoEPrefill(
        DeviceId device,
        MappedFollowerMoEPrefillArgs &args,
        std::uint64_t generation)
    {
        if (!device.is_rocm() || !generation || isGraphCaptureActive())
            throw std::invalid_argument("ROCm prefill mapped follower MoE requires cold preparation on its exact ROCm device");
        if (!args.barrier_state || !args.scratch_header ||
            !args.scratch_hidden_q8 || !args.scratch_hidden_sc || !args.scratch_hidden_sm ||
            !args.scratch_act_q8 || !args.scratch_act_sc || !args.scratch_act_sm ||
            !args.scratch_row_fixed32 || !args.runtime ||
            !args.dispatch_packet.valid() || !args.dispatch_acquire.valid() ||
            !args.return_packet.valid() || !args.return_publication.valid() ||
            args.physical_rows <= kMaxMappedFollowerSmallGroupedRows ||
            args.physical_rows > kMaxMappedFollowerGroupedRows ||
            args.dispatch_packet.physical_rows != args.physical_rows ||
            args.return_packet.physical_rows != args.physical_rows ||
            args.hidden_columns <= 0 || args.routed_columns <= 0 ||
            (args.hidden_columns & 31) != 0 || (args.routed_columns & 31) != 0 ||
            args.experts <= 0 || args.experts > kMaxMappedFollowerPrefillExperts ||
            args.top_k <= 0 || args.top_k > kMaxMappedFollowerGroupedTopK)
            throw std::invalid_argument("ROCm prefill mapped follower MoE requires valid aligned prefill operands");
        validateInSwitchP2PBinding(args.p2p, args.physical_rows, "ROCm prefill mapped follower MoE");

        const auto &hardware = rocmHardwareMetadata().at(device.ordinal);
        const std::uint64_t clock_rate_khz = static_cast<std::uint64_t>(rocmServiceWallClockRateKHz(hardware));
        args.wall_clock_ns_per_tick_q32 = clock_rate_khz > 0u
            ? (((std::uint64_t{1000000u} << 32) + clock_rate_khz - 1u) / clock_rate_khz)
            : 0u;

        const void *fn = fastMappedFollowerMoEPrefillKernelFunction(args.gate_execution_mask, args.down_execution_mask);
        if (!fn)
            throw std::invalid_argument("ROCm prefill mapped follower MoE has no compiled kernel for execution masks");
        if (isFastMappedFollowerMoEPrefillCompatFunction(fn))
        {
            const std::string masks =
                llaminar2::kernels::formatCompatHexMask(args.gate_execution_mask) + "/" +
                llaminar2::kernels::formatCompatHexMask(args.down_execution_mask);
            llaminar2::kernels::warnGeneralCompatDispatch(
                "ROCmMappedFollowerMoEPrefill",
                llaminar2::kernels::formatCompatDeviceLabel("ROCm", device.ordinal),
                "gate/down=" + masks);
            PerfStatsCollector::Tags tags;
            tags.emplace("masks", masks);
            PerfStatsCollector::addCounter(
                "forward_graph", "rocm_mapped_follower_prefill_compat_codebook_dispatches", 1.0, "prepare",
                "ROCm:" + std::to_string(device.ordinal), std::move(tags));
        }

        NativeEmbeddingIQTables iq_tables{};
        if (!rocmNativeEmbeddingIQTableView(device.ordinal, &iq_tables))
            throw std::runtime_error("ROCm prefill mapped follower MoE could not resolve cold IQ grid addresses");

        const unsigned cus = static_cast<unsigned>(hardware.compute_units);
        const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
            cus > 8u ? 6u : (cus > 4u ? 4u : 0u));

        const auto adm = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(
            device, fn, 256u, /*dynamic_bytes=*/0u, generation,
            NativeResidentLaunchPolicy::Ordinary, co_residency);
        if (adm.resources().private_bytes != 0u)
            throw std::runtime_error("ROCm prefill mapped follower MoE requires zero private memory and zero register spills");

        const unsigned grid = std::max(1u, std::min(adm.maximumGrid(), adm.availableProcessors() * 3u));
        return PreparedMappedFollowerMoE{
            .device = device,
            .generation = generation,
            .fn = fn,
            .grid = grid,
            .block_dim = 256u,
            .dynamic_bytes = 0u,
            .resources = adm.resources(),
            .iq_tables = iq_tables,
        };
    }

    void launchMappedFollowerMoEPrefill(
        const PreparedMappedFollowerMoE &program,
        const MappedFollowerMoEPrefillArgs &args,
        void *stream,
        std::uint64_t generation)
    {
        if (!program.fn || !program.grid || !stream || generation != program.generation)
            throw std::invalid_argument("ROCm prefill mapped follower MoE launch received invalid program, stream, or generation");

        hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
        if (args.has_admission_acquire != 0u)
        {
            hipLaunchKernelGGL(
                acquireGroupedFollowerStage0GrantKernel,
                dim3(1u, 1u, 1u),
                dim3(64u, 1u, 1u),
                0u,
                hip_stream,
                args.admission_acquire,
                args.dispatch_packet);
            const hipError_t grant_err = hipGetLastError();
            if (grant_err != hipSuccess)
                throw std::runtime_error(
                    std::string("ROCm prefill mapped follower Stage 0 grant launch failed: ") +
                    hipGetErrorString(grant_err));
        }

        auto launch_args = args;
        auto iq_tables = program.iq_tables;
        void *params[] = {&launch_args, &iq_tables};
        const hipError_t err = hipLaunchKernel(
            program.fn,
            dim3(program.grid, 1u, 1u),
            dim3(256u, 1u, 1u),
            params,
            0u,
            hip_stream);
        if (err != hipSuccess)
            throw std::runtime_error(std::string("ROCm prefill mapped follower MoE launch failed: ") + hipGetErrorString(err));
    }

} // namespace llaminar2::rocm

/**
 * @file ROCmMappedFollowerMoEShard0.hip
 * @brief Shard 0 of 1-kernel resident ROCm mapped follower megakernel: standard K-quants, legacy, and host launch bridge.
 */
#include "ROCmMappedFollowerMoEBody.hip.inc"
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
    const void *fastMappedFollowerMoEShard0Function(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        using namespace mapped_follower_moe;
        std::uint8_t g = 0u, d = 0u;
        bool exp = false;
        if (!decodeFollowerKey(gate_mask, down_mask, g, d, exp) || exp)
            return nullptr;

#define LLAMINAR_FOLLOWER_PAIR(G, D) \
    if (g == (G) && d == (D)) \
        return reinterpret_cast<const void *>(&fastMappedFollowerMoEKernel<(G), (D)>);

        // Primary Q4_K / Q5_K / Q6_K / Q8_0 mixed and homogeneous pairs.
        LLAMINAR_FOLLOWER_PAIR(5u, 7u)
        LLAMINAR_FOLLOWER_PAIR(5u, 19u)
        LLAMINAR_FOLLOWER_PAIR(7u, 19u)
        LLAMINAR_FOLLOWER_PAIR(5u, 8u)
        LLAMINAR_FOLLOWER_PAIR(7u, 8u)
        LLAMINAR_FOLLOWER_PAIR(8u, 19u)
        LLAMINAR_FOLLOWER_PAIR(5u, 5u)
        LLAMINAR_FOLLOWER_PAIR(7u, 7u)
        LLAMINAR_FOLLOWER_PAIR(8u, 8u)
        LLAMINAR_FOLLOWER_PAIR(19u, 19u)

        // Legacy and remaining K-quant homogeneous & mixed pairs.
        LLAMINAR_FOLLOWER_PAIR(0u, 0u)
        LLAMINAR_FOLLOWER_PAIR(6u, 6u)
        LLAMINAR_FOLLOWER_PAIR(9u, 9u)
        LLAMINAR_FOLLOWER_PAIR(10u, 10u)
        LLAMINAR_FOLLOWER_PAIR(kNativeQuantisedMXFP4Codebook, kNativeQuantisedMXFP4Codebook)
        LLAMINAR_FOLLOWER_PAIR(kNativeQuantisedQ2_0Codebook, kNativeQuantisedQ2_0Codebook)
        LLAMINAR_FOLLOWER_PAIR(9u, 5u)
        LLAMINAR_FOLLOWER_PAIR(9u, 7u)
        LLAMINAR_FOLLOWER_PAIR(9u, 8u)
        LLAMINAR_FOLLOWER_PAIR(10u, 5u)
        LLAMINAR_FOLLOWER_PAIR(10u, 7u)
        LLAMINAR_FOLLOWER_PAIR(10u, 8u)

#undef LLAMINAR_FOLLOWER_PAIR
        return nullptr;
    }

    namespace
    {
        /** @brief Dedicated 1-wave Stage 0 admission and grant initializer. */
        __global__ __launch_bounds__(64) void acquireMappedFollowerStage0GrantKernel(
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

        ResidentMoEPartitionPolicy makeFollowerUniformOrderedPolicy(int reduction)
        {
            const unsigned parts = MoEProjectionNumericalContract::orderedKPartitionsForWidth(reduction);
            if (parts == 0u || parts > 16u)
                throw std::invalid_argument("ROCm mapped follower MoE requires valid ordered K-partition count");
            const std::uint64_t word = 0x0101010101010101ULL * static_cast<std::uint64_t>(parts);
            return ResidentMoEPartitionPolicy{word, word, word, word, parts};
        }
    } // namespace

    unsigned fastMappedFollowerMoEKernelBlockDim(
        std::uint32_t gate_mask, std::uint32_t down_mask) noexcept
    {
        using namespace mapped_follower_moe;
        std::uint8_t g = 0u, d = 0u;
        bool exp = false;
        if (decodeFollowerKey(gate_mask, down_mask, g, d, exp) && !exp &&
            fastMappedFollowerMoESpecializedFunction(gate_mask, down_mask) != nullptr &&
            kM1UseWideBlock512(g, d, g))
        {
            return 512u;
        }
        return 256u;
    }

    PreparedMappedFollowerMoE prepareMappedFollowerMoE(
        DeviceId device,
        MappedFollowerMoEArgs &args,
        std::uint64_t generation)
    {
        if (!device.is_rocm() || !generation || isGraphCaptureActive())
            throw std::invalid_argument("ROCm mapped follower MoE requires cold preparation on its exact ROCm device");
        if (!args.barrier_state || !args.scratch_header || !args.scratch_hidden_q8 || !args.scratch_gate_partials ||
            !args.runtime || !args.dispatch_launch.valid() || !args.return_launch.valid() ||
            (args.return_launch.packet.prefill_wire_policy ==
                 MoEOverlayActivationPrefillWirePolicy::ExactQ8AndFixedPointAllRoles &&
             !args.scratch_row_fixed32) ||
            args.hidden_columns <= 0 || args.routed_columns <= 0 ||
            (args.hidden_columns & 31) != 0 || (args.routed_columns & 31) != 0 ||
            args.experts <= 0 || args.top_k <= 0 || args.top_k > 16)
            throw std::invalid_argument("ROCm mapped follower MoE requires valid aligned single-row operands");

        args.routed_gate_policy = makeFollowerUniformOrderedPolicy(args.hidden_columns);
        args.routed_down_policy = makeFollowerUniformOrderedPolicy(args.routed_columns);

        const auto &hardware = rocmHardwareMetadata().at(device.ordinal);
        const std::uint64_t clock_rate_khz = static_cast<std::uint64_t>(rocmServiceWallClockRateKHz(hardware));
        args.wall_clock_ns_per_tick_q32 = clock_rate_khz > 0u
            ? (((std::uint64_t{1000000u} << 32) + clock_rate_khz - 1u) / clock_rate_khz)
            : 0u;

        const void *fn = fastMappedFollowerMoEKernelFunction(args.gate_execution_mask, args.down_execution_mask);
        if (!fn)
            throw std::invalid_argument("ROCm mapped follower MoE has no compiled specialized kernel for execution masks");
        if (isFastMappedFollowerMoECompatFunction(fn))
        {
            const std::string masks =
                llaminar2::kernels::formatCompatHexMask(args.gate_execution_mask) + "/" +
                llaminar2::kernels::formatCompatHexMask(args.down_execution_mask);
            llaminar2::kernels::warnGeneralCompatDispatch(
                "ROCmMappedFollowerMoE",
                llaminar2::kernels::formatCompatDeviceLabel("ROCm", device.ordinal),
                "gate/down=" + masks);
            PerfStatsCollector::Tags tags;
            tags.emplace("masks", masks);
            PerfStatsCollector::addCounter(
                "forward_graph", "rocm_mapped_follower_compat_codebook_dispatches", 1.0, "prepare",
                "ROCm:" + std::to_string(device.ordinal), std::move(tags));
        }

        NativeEmbeddingIQTables iq_tables{};
        if (!rocmNativeEmbeddingIQTableView(device.ordinal, &iq_tables))
            throw std::runtime_error("ROCm mapped follower MoE could not resolve cold IQ grid addresses");

        // Declaratively reserve up to 6 CUs so concurrent dynamic expert movement
        // and peer transfer lanes never stall resident grid barriers.
        const unsigned cus = static_cast<unsigned>(hardware.compute_units);
        const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
            cus > 8u ? 6u : (cus > 4u ? 4u : 0u));

        const unsigned block_dim = fastMappedFollowerMoEKernelBlockDim(
            args.gate_execution_mask, args.down_execution_mask);
        const auto adm = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(
            device, fn, block_dim, /*dynamic_bytes=*/0u, generation,
            NativeResidentLaunchPolicy::Ordinary, co_residency);
        if (adm.resources().private_bytes != 0u)
            throw std::runtime_error("ROCm mapped follower MoE requires zero private memory and zero register spills");

        const unsigned target_ctas_per_cu = (block_dim >= 512u) ? 2u : 3u;
        const unsigned grid = std::max(1u, std::min(adm.maximumGrid(), adm.availableProcessors() * target_ctas_per_cu));
        return PreparedMappedFollowerMoE{
            .device = device,
            .generation = generation,
            .fn = fn,
            .grid = grid,
            .block_dim = block_dim,
            .dynamic_bytes = 0u,
            .resources = adm.resources(),
            .iq_tables = iq_tables,
        };
    }

    void launchMappedFollowerMoE(
        const PreparedMappedFollowerMoE &program,
        const MappedFollowerMoEArgs &args,
        void *stream,
        std::uint64_t generation)
    {
        if (!program.fn || !program.grid || !program.block_dim || !stream || generation != program.generation)
            throw std::invalid_argument("ROCm mapped follower MoE launch received invalid program, stream, or generation");

        hipStream_t hip_stream = reinterpret_cast<hipStream_t>(stream);
        if (args.has_admission_acquire != 0u)
        {
            hipLaunchKernelGGL(
                acquireMappedFollowerStage0GrantKernel,
                dim3(1u, 1u, 1u),
                dim3(64u, 1u, 1u),
                0u,
                hip_stream,
                args.admission_acquire,
                args.dispatch_launch.packet);
            const hipError_t grant_err = hipGetLastError();
            if (grant_err != hipSuccess)
                throw std::runtime_error(
                    std::string("ROCm mapped follower Stage 0 grant launch failed: ") +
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
            throw std::runtime_error(std::string("ROCm mapped follower MoE launch failed: ") + hipGetErrorString(err));
    }

} // namespace llaminar2::rocm

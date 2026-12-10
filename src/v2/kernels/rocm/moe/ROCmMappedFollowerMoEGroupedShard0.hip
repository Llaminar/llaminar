/**
 * @file ROCmMappedFollowerMoEGroupedShard0.hip
 * @brief Shard 0 of grouped M=2..16 resident ROCm mapped follower megakernel:
 *        standard K-quants, legacy codebooks, and host admission/launch bridge.
 */
#include "ROCmMappedFollowerMoEGroupedBody.hip.inc"
#include "ROCmMappedFollowerMoEPrefillBody.hip.inc"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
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
        if (!decodeFollowerKey(gate_mask, down_mask, g, d, exp))
            return nullptr;

#define LLAMINAR_GFOLLOWER_PAIR(G, D, EXP) \
    if (g == (G) && d == (D) && exp == (EXP)) \
        return reinterpret_cast<const void *>(&fastMappedFollowerMoEGroupedKernel<(G), (D), (EXP)>);

        // Primary Q4_K / Q5_K / Q6_K / Q8_0 mixed and homogeneous pairs (with dynamic promotion).
        LLAMINAR_GFOLLOWER_PAIR(5u, 7u, false)
        LLAMINAR_GFOLLOWER_PAIR(5u, 7u, true)
        LLAMINAR_GFOLLOWER_PAIR(5u, 19u, false)
        LLAMINAR_GFOLLOWER_PAIR(5u, 19u, true)
        LLAMINAR_GFOLLOWER_PAIR(7u, 19u, false)
        LLAMINAR_GFOLLOWER_PAIR(7u, 19u, true)
        LLAMINAR_GFOLLOWER_PAIR(5u, 8u, false)
        LLAMINAR_GFOLLOWER_PAIR(5u, 8u, true)
        LLAMINAR_GFOLLOWER_PAIR(7u, 8u, false)
        LLAMINAR_GFOLLOWER_PAIR(7u, 8u, true)
        LLAMINAR_GFOLLOWER_PAIR(8u, 19u, false)
        LLAMINAR_GFOLLOWER_PAIR(8u, 19u, true)
        LLAMINAR_GFOLLOWER_PAIR(5u, 5u, false)
        LLAMINAR_GFOLLOWER_PAIR(5u, 5u, true)
        LLAMINAR_GFOLLOWER_PAIR(7u, 7u, false)
        LLAMINAR_GFOLLOWER_PAIR(7u, 7u, true)
        LLAMINAR_GFOLLOWER_PAIR(8u, 8u, false)
        LLAMINAR_GFOLLOWER_PAIR(8u, 8u, true)
        LLAMINAR_GFOLLOWER_PAIR(19u, 19u, false)
        LLAMINAR_GFOLLOWER_PAIR(19u, 19u, true)

        // Legacy and remaining K-quant homogeneous & mixed pairs.
        LLAMINAR_GFOLLOWER_PAIR(0u, 0u, false)
        LLAMINAR_GFOLLOWER_PAIR(6u, 6u, false)
        LLAMINAR_GFOLLOWER_PAIR(9u, 9u, false)
        LLAMINAR_GFOLLOWER_PAIR(10u, 10u, false)
        LLAMINAR_GFOLLOWER_PAIR(kNativeQuantisedMXFP4Codebook, kNativeQuantisedMXFP4Codebook, false)
        LLAMINAR_GFOLLOWER_PAIR(kNativeQuantisedQ2_0Codebook, kNativeQuantisedQ2_0Codebook, false)
        LLAMINAR_GFOLLOWER_PAIR(9u, 5u, false)
        LLAMINAR_GFOLLOWER_PAIR(9u, 7u, false)
        LLAMINAR_GFOLLOWER_PAIR(9u, 8u, false)
        LLAMINAR_GFOLLOWER_PAIR(10u, 5u, false)
        LLAMINAR_GFOLLOWER_PAIR(10u, 7u, false)
        LLAMINAR_GFOLLOWER_PAIR(10u, 8u, false)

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
    } // namespace

    PreparedMappedFollowerMoE prepareMappedFollowerMoEGrouped(
        DeviceId device,
        MappedFollowerMoEGroupedArgs &args,
        std::uint64_t generation)
    {
        if (!device.is_rocm() || !generation || isGraphCaptureActive())
            throw std::invalid_argument("ROCm grouped mapped follower MoE requires cold preparation on its exact ROCm device");
        if (!args.barrier_state || !args.scratch_header || !args.scratch_hidden_q8 || !args.scratch_gate_partials ||
            !args.runtime || !args.dispatch_packet.valid() || !args.dispatch_acquire.valid() ||
            !args.return_packet.valid() || !args.return_publication.valid() ||
            args.physical_rows < 2 || args.physical_rows > kMaxMappedFollowerSmallGroupedRows ||
            args.dispatch_packet.physical_rows != args.physical_rows ||
            args.return_packet.physical_rows != args.physical_rows ||
            args.hidden_columns <= 0 || args.routed_columns <= 0 ||
            (args.hidden_columns & 31) != 0 || (args.routed_columns & 31) != 0 ||
            args.experts <= 0 || args.top_k <= 0 || args.top_k > kMaxMappedFollowerGroupedTopK)
            throw std::invalid_argument("ROCm grouped mapped follower MoE requires valid aligned grouped operands");

        args.routed_gate_policy = makeGroupedFollowerUniformOrderedPolicy(args.hidden_columns);
        args.routed_down_policy = makeGroupedFollowerUniformOrderedPolicy(args.routed_columns);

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
            std::ostringstream mask_oss;
            mask_oss << std::hex << "0x" << args.gate_execution_mask << "/0x" << args.down_execution_mask;
            LOG_WARN("[ROCmMappedFollowerMoEGrouped] Slow compatibility-layer codebook dispatch on ROCm:"
                     << device.ordinal << " (masks gate/down=" << mask_oss.str()
                     << "). Add a specialized grouped follower shard for production models.");
            PerfStatsCollector::Tags tags;
            tags.emplace("masks", mask_oss.str());
            PerfStatsCollector::addCounter(
                "forward_graph", "rocm_mapped_follower_grouped_compat_codebook_dispatches", 1.0, "prepare",
                "ROCm:" + std::to_string(device.ordinal), std::move(tags));
        }

        constexpr std::size_t static_lds = sizeof(mapped_follower_moe_grouped::MappedFollowerGroupedStaticLds);
        if (hardware.compute_units <= 0 || hardware.lds_per_block <= static_lds)
            throw std::invalid_argument("ROCm grouped mapped follower MoE exceeds device LDS capacity");
        const std::size_t max_dynamic = (hardware.lds_per_block - static_lds) & ~std::size_t(15u);

        const std::size_t H = static_cast<std::size_t>(args.hidden_columns);
        const std::size_t F = static_cast<std::size_t>(args.routed_columns);
        const std::size_t hidden_q8_bytes = (H / 32u) * sizeof(fast_full_hc_ffn::FastQ8Block48);
        const std::size_t hidden_row_q8_bytes = (hidden_q8_bytes + 63u) & ~std::size_t(63u);
        const std::size_t down_row_q8_bytes = ((F / 32u) * sizeof(fast_full_hc_ffn::FastQ8Block48) + 15u) & ~std::size_t(15u);
        const std::size_t phase0_bytes =
            (hidden_row_q8_bytes + sizeof(mapped_follower_moe_grouped::GroupedPhase0BurstLds) + 15u) & ~std::size_t(15u);
        // Select largest multi-row group size c in {2, 1} fitting 3 CTAs/CU (<= 20,480 B dynamic LDS -> 162 CTAs = 12w/CU!).
        // Phase 1 uses 4 full Wave64s (Gate_lo, Gate_hi, Up_lo, Up_hi) on 64 consecutive cols (ZERO divergence, 1 barrier/tile!).
        const std::size_t three_cta_budget = std::min<std::size_t>(max_dynamic, 20480u);
        const auto compute_dyn_for_c = [&](std::uint32_t c) -> std::size_t {
            const std::size_t p1_rows = std::size_t(c) * hidden_q8_bytes;
            const std::size_t p1_parts = std::size_t(c) * (2u * 8u + 1u) * 64u * sizeof(float);
            const std::size_t p1 = (p1_rows + p1_parts + 15u) & ~std::size_t(15u);
            const std::size_t p2_rows = std::size_t(c) * down_row_q8_bytes;
            const std::size_t p2_stage = 4u * 64u * sizeof(float);
            const std::size_t p2 = (p2_rows + p2_stage + 15u) & ~std::size_t(15u);
            return std::max({phase0_bytes, p1, p2});
        };
        std::uint32_t chosen_c = 1u;
        std::size_t dynamic_bytes = compute_dyn_for_c(1u);
        for (const std::uint32_t cand_c : {2u, 1u})
        {
            const std::size_t bytes = compute_dyn_for_c(cand_c);
            if (bytes <= three_cta_budget)
            {
                chosen_c = cand_c;
                dynamic_bytes = bytes;
                break;
            }
        }
        args.max_group_c = chosen_c;
        if (!dynamic_bytes || dynamic_bytes > max_dynamic || (dynamic_bytes & 15u))
            throw std::invalid_argument("ROCm grouped mapped follower MoE dynamic LDS exceeds device capacity");

        NativeEmbeddingIQTables iq_tables{};
        if (!rocmNativeEmbeddingIQTableView(device.ordinal, &iq_tables))
            throw std::runtime_error("ROCm grouped mapped follower MoE could not resolve cold IQ grid addresses");

        const unsigned cus = static_cast<unsigned>(hardware.compute_units);
        const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
            cus > 8u ? 6u : (cus > 4u ? 4u : 0u));

        const auto adm = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(
            device, fn, 256u, dynamic_bytes, generation,
            NativeResidentLaunchPolicy::Ordinary, co_residency);
        if (adm.resources().private_bytes != 0u)
            throw std::runtime_error("ROCm grouped mapped follower MoE requires zero private memory and zero register spills");

        const unsigned grid = std::max(1u, std::min(adm.maximumGrid(), adm.availableProcessors() * 3u));
        return PreparedMappedFollowerMoE{
            .device = device,
            .generation = generation,
            .fn = fn,
            .grid = grid,
            .dynamic_bytes = static_cast<unsigned>(dynamic_bytes),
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
        unsigned dyn_bytes = program.dynamic_bytes;
        auto iq_tables = program.iq_tables;
        void *params[] = {&launch_args, &dyn_bytes, &iq_tables};
        const hipError_t err = hipLaunchKernel(
            program.fn,
            dim3(program.grid, 1u, 1u),
            dim3(256u, 1u, 1u),
            params,
            program.dynamic_bytes,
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
            std::ostringstream mask_oss;
            mask_oss << std::hex << "0x" << args.gate_execution_mask << "/0x" << args.down_execution_mask;
            LOG_WARN("[ROCmMappedFollowerMoEPrefill] Slow compatibility-layer codebook dispatch on ROCm:"
                     << device.ordinal << " (masks gate/down=" << mask_oss.str()
                     << "). Add a specialized prefill follower shard for production models.");
            PerfStatsCollector::Tags tags;
            tags.emplace("masks", mask_oss.str());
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

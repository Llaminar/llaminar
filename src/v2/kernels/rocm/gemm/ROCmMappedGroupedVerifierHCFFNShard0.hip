/**
 * @file ROCmMappedGroupedVerifierHCFFNShard0.hip
 * @brief Shard 0 specializations (core K-quants & Q8_0) + cold admission & launch bridge
 *        for the 256-thread single-kernel ROCm mapped Grouped Verifier (M=1..16) HC+FFN megakernel.
 */
#include "ROCmMappedGroupedVerifierHCFFNBody.hip.inc"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm
{
    namespace
    {
        ResidentMoEPartitionPolicy makeGroupedOrderedPolicy(int reduction)
        {
            const unsigned parts = MoEProjectionNumericalContract::orderedKPartitionsForWidth(reduction);
            if (parts == 0u || parts > 16u)
                throw std::invalid_argument("ROCm mapped grouped verifier HC/FFN requires valid ordered K-partition count");
            const std::uint64_t word = 0x0101010101010101ULL * static_cast<std::uint64_t>(parts);
            return ResidentMoEPartitionPolicy{word, word, word, word, parts};
        }
    } // namespace

    const void *fastMappedGroupedVerifierHCFFNShard0Function(
        const ResidentMoEFFNExecutionMasks &execution) noexcept
    {
        using namespace fast_full_hc_ffn;
        std::uint8_t g = 0u, d = 0u, s = 0u;
        bool exp = false;
        if (!decodeFastKey(execution, g, d, s, exp) || exp)
            return nullptr;

#define LLAMINAR_FAST_MAPPED_GV_TRIPLE(G, D, S) \
    if (g == (G) && d == (D) && s == (S)) \
        return reinterpret_cast<const void *>(&fastMappedGroupedVerifierHCFFNKernel<(G), (D), (S), false>);

        LLAMINAR_FAST_MAPPED_GV_TRIPLE(5u, 7u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(5u, 19u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(7u, 19u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(5u, 8u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(7u, 8u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(8u, 19u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(5u, 5u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(7u, 7u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(8u, 8u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(19u, 19u, 19u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(5u, 5u, 5u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(7u, 7u, 7u)
        LLAMINAR_FAST_MAPPED_GV_TRIPLE(8u, 8u, 8u)

#undef LLAMINAR_FAST_MAPPED_GV_TRIPLE
        return nullptr;
    }

    PreparedMappedGroupedVerifierHCFFN prepareMappedGroupedVerifierHCFFN(
        DeviceId device,
        MappedGroupedVerifierHCFFNArgs &args,
        std::uint64_t generation,
        bool dispatch_batch_is_stage0)
    {
        if (!device.is_rocm() || !generation || isGraphCaptureActive())
            throw std::invalid_argument("ROCm mapped grouped verifier HC/FFN requires cold preparation on its exact ROCm device");

        const auto &hc = args.hc;
        const auto isValidMainEncoding = [](grouped_verifier::WeightEncoding enc) noexcept {
            return enc == grouped_verifier::WeightEncoding::NativeQuantised ||
                   enc == grouped_verifier::WeightEncoding::FP16 ||
                   enc == grouped_verifier::WeightEncoding::BF16 ||
                   enc == grouped_verifier::WeightEncoding::FP32;
        };
        if (!args.scratch ||
            (hc.has_previous_write && (!hc.prev_write_residual || !hc.prev_write_block || !hc.prev_write_gates)) ||
            !hc.trunk_out || !hc.norm_gain || !hc.normalized_out ||
            !hc.raw_down_out || !hc.read_logits_out || !hc.mixed_out ||
            hc.hidden <= 0 || (hc.hidden & 31) != 0 ||
            hc.low_rank <= 0 || (hc.low_rank & 31) != 0 ||
            !isValidMainEncoding(hc.hc_down.encoding) ||
            !isValidMainEncoding(hc.hc_up.encoding) ||
            args.row_capacity < 1 || args.row_capacity > grouped_verifier::kMaxRows ||
            !args.runtime || !args.router_weights ||
            !args.router_indices || !args.router_weights_output ||
            !args.route_contributions || !args.shared_output ||
            args.experts <= 0 || args.top_k <= 0 || args.top_k > 16 ||
            args.routed_columns <= 0 || args.shared_columns <= 0 ||
            (args.routed_columns & 31) != 0 || (args.shared_columns & 31) != 0)
        {
            throw std::invalid_argument("ROCm mapped grouped verifier HC/FFN requires valid aligned M=1..16 operands");
        }

        // Mirror legacy NativeQuantised shared descriptors into VerifierMatrixOperand when callers
        // populate only `shared_{gate,up,down}`.
        const auto mirrorLegacyShared = [](const DeviceNativeQuantisedMatrixDesc &legacy,
                                           int n, int k, int kb,
                                           grouped_verifier::VerifierMatrixOperand &op) {
            if (op.encoding == grouped_verifier::WeightEncoding::Absent && legacy.valid())
            {
                op.encoding = grouped_verifier::WeightEncoding::NativeQuantised;
                op.quantised = legacy;
                op.floating_weights = nullptr;
                op.n = n;
                op.k = k;
                op.k_partitions = kb;
            }
        };

        args.routed_gate_policy = makeGroupedOrderedPolicy(hc.hidden);
        args.routed_down_policy = makeGroupedOrderedPolicy(args.routed_columns);
        args.shared_gate_policy = makeGroupedOrderedPolicy(hc.hidden);
        args.shared_down_policy = makeGroupedOrderedPolicy(args.shared_columns);

        mirrorLegacyShared(args.shared_gate, args.shared_columns, hc.hidden,
                           static_cast<int>(args.shared_gate_policy.maximum), args.shared_gate_op);
        mirrorLegacyShared(args.shared_up, args.shared_columns, hc.hidden,
                           static_cast<int>(args.shared_gate_policy.maximum), args.shared_up_op);
        mirrorLegacyShared(args.shared_down, hc.hidden, args.shared_columns,
                           static_cast<int>(args.shared_down_policy.maximum), args.shared_down_op);

        const bool floating_routed = deviceMoEWeightFormatIsFloating(args.routed_weight_format);
        const bool floating_shared =
            (args.shared_gate_op.encoding != grouped_verifier::WeightEncoding::Absent &&
             args.shared_gate_op.encoding != grouped_verifier::WeightEncoding::NativeQuantised) ||
            (args.shared_up_op.encoding != grouped_verifier::WeightEncoding::Absent &&
             args.shared_up_op.encoding != grouped_verifier::WeightEncoding::NativeQuantised) ||
            (args.shared_down_op.encoding != grouped_verifier::WeightEncoding::Absent &&
             args.shared_down_op.encoding != grouped_verifier::WeightEncoding::NativeQuantised);
        const bool has_floating_main =
            floating_routed || floating_shared ||
            (hc.hc_down.encoding != grouped_verifier::WeightEncoding::NativeQuantised) ||
            (hc.hc_up.encoding != grouped_verifier::WeightEncoding::NativeQuantised) ||
            (!hc.two_term_up);

        const std::size_t required_scratch = mappedGroupedVerifierHCFFNScratchBytes(
            args.row_capacity, hc.hidden, hc.low_rank, args.experts, args.top_k,
            args.routed_columns, args.shared_columns, floating_routed, floating_shared);
        if (args.scratch_bytes < required_scratch)
            throw std::invalid_argument("ROCm mapped grouped verifier HC/FFN scratch bank is undersized");

        const auto &hardware = rocmHardwareMetadata().at(device.ordinal);

        if (has_floating_main)
        {
            const auto isQ8OrFloat = [](const grouped_verifier::VerifierMatrixOperand &op) noexcept {
                return op.encoding != grouped_verifier::WeightEncoding::NativeQuantised ||
                       op.quantised.codebook_id == 19u;
            };
            const bool shared_valid =
                isValidMainEncoding(args.shared_gate_op.encoding) &&
                isValidMainEncoding(args.shared_up_op.encoding) &&
                isValidMainEncoding(args.shared_down_op.encoding) &&
                (args.shared_gate_op.encoding == args.shared_up_op.encoding);
            const bool routed_ok =
                floating_routed ||
                (args.execution.routed_gate == (std::uint32_t{1} << 19u) &&
                 args.execution.routed_down == (std::uint32_t{1} << 19u));
            if (!shared_valid || !routed_ok ||
                !isQ8OrFloat(hc.hc_down) || !isQ8OrFloat(hc.hc_up) || !isQ8OrFloat(hc.injection) ||
                !isQ8OrFloat(args.shared_gate_op) || !isQ8OrFloat(args.shared_up_op) ||
                !isQ8OrFloat(args.shared_down_op))
            {
                throw std::invalid_argument(
                    "ROCm mapped grouped verifier HC/FFN floating shard requires Q8_0 or floating {FP16,BF16,FP32} weights");
            }
            const void *fn_float = fastMappedGroupedVerifierHCFFNShardFloatFunction(floating_routed);
            if (!fn_float)
                throw std::logic_error("ROCm mapped grouped verifier HC/FFN floating shard unavailable");
            if (hipSetDevice(device.ordinal) != hipSuccess)
                throw std::runtime_error("ROCm mapped grouped verifier HC/FFN floating shard hipSetDevice failed");
            hipFuncAttributes attr{};
            if (hipFuncGetAttributes(&attr, fn_float) != hipSuccess || attr.localSizeBytes != 0u)
                throw std::logic_error("ROCm mapped grouped verifier HC/FFN floating shard requires zero-spill kernel");
            int max_active = 0;
            if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_active, fn_float, 1024, 0) != hipSuccess ||
                max_active < 1)
                throw std::logic_error("ROCm mapped grouped verifier HC/FFN floating shard occupancy < 1 CTA/CU");
            NativeEmbeddingIQTables iq_tables{};
            (void)rocmNativeEmbeddingIQTableView(device.ordinal, &iq_tables);
            args.iq_tables = iq_tables;
            args.dynamic_lds_bytes = 0u;
            args.dispatch_batch_lanes = nullptr;
            args.dispatch_batch_lane_count = 0u;

            // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
            // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with cross-CTA barriers.
            const int usable_cus = rocmSafe1WGPerCUPersistentCUs(
                rocmHardwareArchMajor(hardware), hardware.native_wave_width, hardware.compute_units);
            PreparedMappedGroupedVerifierHCFFN out{};
            out.device = device;
            out.generation = generation;
            out.kernel_fn = fn_float;
            out.grid = static_cast<unsigned>(std::max(1, usable_cus));
            out.block_threads = 1024u;
            out.dynamic_bytes = 0u;
            out.handles_inline_dispatch_batch = false;
            out.iq_tables = iq_tables;
            out.is_compat = false;
            return out;
        }

        const std::uint8_t hc_dn_cb = hc.hc_down.quantised.codebook_id;
        const std::uint8_t hc_up_cb = hc.hc_up.quantised.codebook_id;
        const bool hc_is_q8 = (hc_dn_cb == 19u && hc_up_cb == 19u);
        const bool ffn_has_iq4nl =
            ((args.execution.routed_gate | args.execution.routed_down | args.execution.shared_gate) &
             (std::uint32_t{1} << 4u)) != 0u;
        const bool ffn_is_q5k =
            args.execution.routed_gate == (std::uint32_t{1} << 7u) &&
            args.execution.routed_down == (std::uint32_t{1} << 7u) &&
            args.execution.shared_gate == (std::uint32_t{1} << 7u) &&
            args.execution.shared_down == (std::uint32_t{1} << 7u);
        const bool hc_specialized_ok =
            hc_is_q8 || (hc_dn_cb == 4u && hc_up_cb == 4u && ffn_has_iq4nl) ||
            (hc_dn_cb == 7u && hc_up_cb == 7u && ffn_is_q5k);
        const void *kernel_fn = hc_specialized_ok
            ? fastMappedGroupedVerifierHCFFNKernelFunction(args.execution)
            : fastMappedGroupedVerifierHCFFNCompatFunction(args.execution);
        if (!kernel_fn)
            throw std::invalid_argument("ROCm mapped grouped verifier HC/FFN has no compiled kernel for execution masks");
        const bool is_compat = isFastMappedGroupedVerifierHCFFNCompatFunction(kernel_fn);
        if (is_compat)
        {
            const auto &exec = args.execution;
            const std::string masks =
                llaminar2::kernels::formatCompatHexMask(exec.routed_gate) + "/" +
                llaminar2::kernels::formatCompatHexMask(exec.routed_down) + "/" +
                llaminar2::kernels::formatCompatHexMask(exec.shared_gate) + "/" +
                llaminar2::kernels::formatCompatHexMask(exec.shared_down);
            llaminar2::kernels::warnGeneralCompatDispatch(
                "ROCmMappedGroupedVerifierHCFFN",
                llaminar2::kernels::formatCompatDeviceLabel("ROCm", device.ordinal),
                "routed_gate/routed_down/shared_gate/shared_down=" + masks);
            PerfStatsCollector::Tags tags;
            tags.emplace("masks", masks);
            tags.emplace("path", "mapped_grouped_compat_dynamic");
            PerfStatsCollector::addCounter(
                "forward_graph", "rocm_hcffn_compat_codebook_dispatches", 1.0, "prepare",
                "ROCm:" + std::to_string(device.ordinal), std::move(tags));
        }

        // Fast-path 1024-thread L1I-resident M=1 TP=4 (Fr=Fs=160, Q8_0) mapped megakernel on MI50
        // (56 CTAs = 16 waves/CU, strictly within Vega20's 56-CU CWSR limit, 0B spills, 0-ULP!).
        {
            std::uint8_t kg = 0u, kd = 0u, ks = 0u;
            bool kexp = false;
            const bool fast_key_ok =
                fast_full_hc_ffn::decodeFastKey(args.execution, kg, kd, ks, kexp) && !kexp;
            const bool is_q8_triple = fast_key_ok && kg == 19u && kd == 19u && ks == 19u;
            const bool is_q6k_gu_q8_triple = fast_key_ok && kg == 8u && kd == 19u && ks == 19u;
            const bool is_qfn_geom =
                hc.hidden == 2560 && hc.low_rank == 320 &&
                args.experts == 512 && args.top_k == 10 &&
                args.routed_columns == 160 && args.shared_columns == 160 &&
                (args.routed_down_policy.maximum == 1u || args.routed_down_policy.maximum >= 5u) &&
                (args.shared_down_policy.maximum == 1u || args.shared_down_policy.maximum >= 5u);
            const bool is_qwen4_geom =
                hc.hidden == 2048 && hc.low_rank == 256 &&
                args.experts == 256 && args.top_k == 8 &&
                args.routed_columns == 128 && args.shared_columns == 128 &&
                (args.routed_down_policy.maximum == 1u || args.routed_down_policy.maximum >= 4u) &&
                (args.shared_down_policy.maximum == 1u || args.shared_down_policy.maximum >= 4u);
            const int expected_inj_k = 4 * hc.hidden;
            const bool inj_ok =
                (hc.injection.encoding == grouped_verifier::WeightEncoding::Absent) ||
                (hc.injection.encoding == grouped_verifier::WeightEncoding::NativeQuantised &&
                 hc.injection.quantised.codebook_id == 19u &&
                 hc.injection.n == 4 && hc.injection.k == expected_inj_k &&
                 hc.injection.k_partitions == 16) ||
                (hc.injection.encoding == grouped_verifier::WeightEncoding::FP32 &&
                 hc.injection.n == 4 && hc.injection.k == expected_inj_k);
            const bool router_ok =
                (args.router_weight_type == MappedGroupedRouterWeightType::FP16 ||
                 args.router_weight_type == MappedGroupedRouterWeightType::FP32);
            if (rocmHardwareArchMajor(hardware) == 9 && hardware.native_wave_width == 64 && hardware.compute_units == 60 &&
                args.row_capacity >= 1 && args.row_capacity <= (is_qwen4_geom ? 16 : 8) && args.intermediate_shard_runtime &&
                (is_qfn_geom || (is_qwen4_geom && is_q8_triple)) && hc_is_q8 &&
                hc.hc_down.k_partitions == 16 && hc.hc_up.k_partitions == 1 && inj_ok &&
                (is_q8_triple || is_q6k_gu_q8_triple) && router_ok &&
                args.routed_gate_policy.maximum == 16u && args.shared_gate_policy.maximum == 16u)
            {
                const bool r_fp16 = (args.router_weight_type == MappedGroupedRouterWeightType::FP16);
                const void *fn1024 = is_qwen4_geom
                                         ? ((args.row_capacity == 1)
                                                ? fastMappedGroupedVerifierHCFFNM1TP4Qwen4Q8Function(r_fp16)
                                                : fastMappedGroupedVerifierHCFFNCompact8TP4Qwen4Q8Function(r_fp16))
                                         : (is_q8_triple
                                                ? ((args.row_capacity == 1)
                                                       ? fastMappedGroupedVerifierHCFFNM1TP4Q8Function(r_fp16)
                                                       : fastMappedGroupedVerifierHCFFNCompact8TP4Q8Function(r_fp16))
                                                : fastMappedGroupedVerifierHCFFNCompact8TP4Q6KFunction(r_fp16));
                if (fn1024)
                {
                    if (hipSetDevice(device.ordinal) != hipSuccess)
                        throw std::runtime_error("ROCm mapped M1-1024 HC/FFN hipSetDevice failed");
                    hipFuncAttributes attr{};
                    if (hipFuncGetAttributes(&attr, fn1024) != hipSuccess || attr.localSizeBytes != 0u)
                        throw std::logic_error("ROCm mapped M1-1024 HC/FFN requires zero-spill resident kernel");
                    int max_active = 0;
                    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_active, fn1024, 1024, 0) != hipSuccess ||
                        max_active < 1)
                        throw std::logic_error("ROCm mapped M1-1024 HC/FFN occupancy < 1 CTA/CU");
                    NativeEmbeddingIQTables iq_tables{};
                    (void)rocmNativeEmbeddingIQTableView(device.ordinal, &iq_tables);
                    args.iq_tables = iq_tables;
                    args.dynamic_lds_bytes = 0u;

                    PreparedMappedGroupedVerifierHCFFN out{};
                    out.device = device;
                    out.generation = generation;
                    out.kernel_fn = fn1024;
                    if (is_qwen4_geom && args.row_capacity > 8)
                    {
                        const void *fn_c2 = fastMappedGroupedVerifierHCFFNCompact8TP4Qwen4Q8Chunk2Function(r_fp16);
                        hipFuncAttributes attr2{};
                        if (!fn_c2 || hipFuncGetAttributes(&attr2, fn_c2) != hipSuccess || attr2.localSizeBytes != 0u)
                            throw std::logic_error("ROCm mapped Compact8 chunk-2 HC/FFN requires zero-spill resident kernel");
                        out.chunk2_kernel_fn = fn_c2;
                    }
                    out.grid = 56u; // 4 SE x 14 CUs = Vega20 CWSR-safe 1 WG/CU persistent grid
                    out.block_threads = 1024u;
                    out.dynamic_bytes = 0u;
                    out.handles_inline_dispatch_batch = !dispatch_batch_is_stage0;
                    if (dispatch_batch_is_stage0)
                    {
                        // Stage 0 runs standalone DispatchPackBatch for full cold identity/digest
                        // admission; stages 1..N-1 run 100% inline inside M1-1024 / Compact8 (`cap <= 8`)
                        // and Compact8 chunk-2 (`cap == 9..16`) with 0B spills!
                        args.dispatch_batch_lanes = nullptr;
                        args.dispatch_batch_lane_count = 0u;
                    }
                    out.iq_tables = iq_tables;
                    out.is_compat = false;
                    return out;
                }
            }
        }

        constexpr std::size_t static_lds_cap = sizeof(fast_full_hc_ffn::FastMappedGroupedVerifierShared);
        if (hardware.compute_units <= 0 || hardware.lds_per_block <= static_lds_cap)
            throw std::invalid_argument("ROCm mapped grouped verifier HC/FFN exceeds device LDS capacity");
        const std::size_t max_dynamic = (hardware.lds_per_block - static_lds_cap) & ~std::size_t(15u);

        const std::size_t H = static_cast<std::size_t>(hc.hidden);
        const std::size_t F = static_cast<std::size_t>(args.routed_columns);
        const std::size_t S = static_cast<std::size_t>(args.shared_columns);
        // HC prefix needs up to 512 * 10 * 4 = 20,480 B (and 256 + H floats for BranchRMSNorm).
        const std::size_t hc_lds_bytes = std::max<std::size_t>(20480u, ((256u + H) * sizeof(float) + 15u) & ~std::size_t(15u));
        const std::size_t h2_bytes = ((H * 2u) + 15u) & ~std::size_t(15u);
        const std::size_t fp32_router_bytes =
            (args.router_weight_type == MappedGroupedRouterWeightType::FP32)
                ? (((H * sizeof(float) + 4u * 72u * sizeof(float4)) + 15u) & ~std::size_t(15u))
                : 0u;
        const std::size_t hidden_q8_bytes = (H / 32u) * sizeof(fast_full_hc_ffn::FastQ8Block48) + 2048u;
        const std::size_t down_q8_bytes = (std::max(F, S) / 32u) * sizeof(fast_full_hc_ffn::FastQ8Block48);
        const std::size_t dynamic_bytes = std::max({hc_lds_bytes, h2_bytes, fp32_router_bytes, hidden_q8_bytes, down_q8_bytes});
        if (!dynamic_bytes || dynamic_bytes > max_dynamic || (dynamic_bytes & 15u))
            throw std::invalid_argument("ROCm mapped grouped verifier HC/FFN dynamic LDS exceeds device capacity");
        args.dynamic_lds_bytes = static_cast<std::uint32_t>(dynamic_bytes);

        NativeEmbeddingIQTables iq_tables{};
        if (!rocmNativeEmbeddingIQTableView(device.ordinal, &iq_tables))
            throw std::runtime_error("ROCm mapped grouped verifier HC/FFN could not resolve cold IQ grid addresses");
        args.iq_tables = iq_tables;

        const unsigned cus = static_cast<unsigned>(hardware.compute_units);
        const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
            cus > 8u ? 6u : (cus > 4u ? 4u : 0u));

        const auto adm = NativeCooperativeKernelBoundary<NativeCooperativeBackend::ROCm>::prepare(
            device, kernel_fn, 256u, dynamic_bytes, generation,
            NativeResidentLaunchPolicy::Ordinary, co_residency);
        if (adm.resources().private_bytes != 0u)
            throw std::logic_error("ROCm mapped grouped verifier HC/FFN requires zero-spill resident kernels");

        const unsigned max_resident = std::min(adm.maximumGrid(), adm.availableProcessors() * 2u);
        const unsigned grid = std::max(1u, std::min(max_resident, 128u));

        PreparedMappedGroupedVerifierHCFFN out{};
        out.device = device;
        out.generation = generation;
        out.kernel_fn = kernel_fn;
        out.grid = grid;
        out.block_threads = 256u;
        out.dynamic_bytes = static_cast<unsigned>(dynamic_bytes);
        out.resources = adm.resources();
        out.iq_tables = iq_tables;
        out.is_compat = is_compat;
        return out;
    }

    void launchMappedGroupedVerifierHCFFN(
        const PreparedMappedGroupedVerifierHCFFN &program,
        const MappedGroupedVerifierHCFFNArgs &args,
        void *stream,
        std::uint64_t generation)
    {
        if (!program.kernel_fn || !program.grid || generation != program.generation || !stream ||
            stream == hipStreamLegacy || stream == hipStreamPerThread)
        {
            throw std::logic_error("ROCm mapped grouped verifier HC/FFN launch contract or stream is invalid");
        }
        auto hip_stream = static_cast<hipStream_t>(stream);
        MappedGroupedVerifierHCFFNArgs copy = args;
        copy.iq_tables = program.iq_tables;
        copy.dynamic_lds_bytes = program.dynamic_bytes;
        if (program.chunk2_kernel_fn != nullptr)
        {
            copy.ticket_publish = {};
            copy.dispatch_batch_lanes = nullptr;
            copy.dispatch_batch_lane_count = 0u;
        }
        void *argv[]{&copy};
        hipError_t status = hipLaunchKernel(
            program.kernel_fn, dim3(program.grid), dim3(program.block_threads),
            argv, program.dynamic_bytes, hip_stream);
        if (status != hipSuccess)
        {
            throw std::runtime_error(
                std::string("ROCm mapped grouped verifier HC/FFN launch failed: ") + hipGetErrorString(status));
        }
        if (program.chunk2_kernel_fn != nullptr)
        {
            MappedGroupedVerifierHCFFNArgs copy2 = args;
            copy2.iq_tables = program.iq_tables;
            copy2.dynamic_lds_bytes = program.dynamic_bytes;
            void *argv2[]{&copy2};
            status = hipLaunchKernel(
                program.chunk2_kernel_fn, dim3(program.grid), dim3(program.block_threads),
                argv2, program.dynamic_bytes, hip_stream);
            if (status != hipSuccess)
            {
                throw std::runtime_error(
                    std::string("ROCm mapped grouped verifier HC/FFN chunk-2 launch failed: ") +
                    hipGetErrorString(status));
            }
        }
    }

} // namespace llaminar2::rocm

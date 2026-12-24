/**
 * @file ROCmRetainedPrefillHCFFN.hip
 * @brief Dispatch, scratch sizing, admission, and router Q8 quantizer for the
 *        sharded ROCm persistent prefill HC+FFN megakernel.
 */
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <atomic>
#include <cstdio>
#include <string>

#include "ROCmRetainedPrefillHCFFNLayout.hip.inc"
} // namespace

const void *prefillHCFFNShardQ45aFunction(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardQ45bFunction(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardIQaFunction(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardIQbFunction(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardIQcFunction(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardQ6Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask, bool skip_hc) noexcept;
const void *prefillHCFFNShardIQdFunction(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask, bool skip_hc) noexcept;
const void *prefillHCFFNShardIQ2Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardHomA1Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardHomA2Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardHomB1Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardHomB2Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardIQ1Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardFlexIQ12Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardFlexIQ23Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardFlexQ4Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardFlexQ58Function(
    bool short_chunk, std::uint64_t gu_mask, std::uint64_t dn_mask) noexcept;
const void *prefillHCFFNShardFloatFunction(bool short_chunk, bool floating_routed) noexcept;
const void *prefillHCFFNShardGenFunction(bool short_chunk) noexcept;

namespace
{
    bool isSupportedQuantisedCodebook(int cb) noexcept
    {
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 ||
               cb == kNativeQuantisedIQ4XSSourceScaleCodebook ||
               cb == kNativeQuantisedMXFP4Codebook ||
               cb == kNativeQuantisedQ2_0Codebook;
    }

    bool isQuantisedOperandValid(const MatrixOperand &op, int n, int k) noexcept
    {
        return op.encoding == WeightEncoding::NativeQuantised &&
               op.n == n && op.k == k &&
               op.quantised.valid() && op.quantised.n == n && op.quantised.k == k &&
               isSupportedQuantisedCodebook(op.quantised.codebook_id);
    }

    bool isFloatingOrQuantisedValid(const MatrixOperand &op, int n, int k, bool allow_absent) noexcept
    {
        if (op.encoding == WeightEncoding::Absent) return allow_absent;
        if (op.n != n || op.k != k) return false;
        if (op.encoding == WeightEncoding::NativeQuantised)
            return isQuantisedOperandValid(op, n, k);
        return op.floating_weights != nullptr &&
               (op.encoding == WeightEncoding::FP16 ||
                op.encoding == WeightEncoding::BF16 ||
                op.encoding == WeightEncoding::FP32);
    }
    bool isGFX9IsaTarget(const std::string &isa) noexcept
    {
        return isa.size() >= 4u && isa.compare(0u, 4u, "gfx9") == 0;
    }

    bool deviceNeedsRoutedFP32GateUpScratch(int device) noexcept
    {
        try
        {
            const auto &meta = llaminar2::rocmHardwareMetadata();
            if (device >= 0)
            {
                if (static_cast<std::size_t>(device) >= meta.size())
                    return true;
                return !isGFX9IsaTarget(meta.at(device).isa_target);
            }
            if (meta.size() == 0u)
                return true;
            for (std::size_t i = 0u; i < meta.size(); ++i)
            {
                if (!isGFX9IsaTarget(meta.at(static_cast<int>(i)).isa_target))
                    return true;
            }
            return false;
        }
        catch (...)
        {
            return true;
        }
    }
} // namespace

std::size_t retainedROCmPrefillHCFFNScratchBytes(
    int row_capacity,
    int hidden,
    int low_rank,
    int num_experts,
    int top_k,
    int routed_intermediate,
    int shared_intermediate,
    bool floating_routed) noexcept
{
    return computeScratchLayout(
        row_capacity, hidden, low_rank, num_experts,
        top_k, routed_intermediate, shared_intermediate,
        deviceNeedsRoutedFP32GateUpScratch(-1), floating_routed).total_bytes;
}

hipError_t prepareROCmRetainedPrefillHCFFN(
    const PrefillHCFFNInvocation &invocation,
    int device,
    PrefillHCFFNAdmission &admission)
{
    admission = {};
    if (device < 0 ||
        invocation.row_capacity <= 0 ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        invocation.low_rank <= 0 || (invocation.low_rank % 32) != 0 ||
        invocation.num_experts <= 0 || invocation.num_experts > kDeviceMoEMaxExperts ||
        invocation.top_k <= 0 || invocation.top_k > kDeviceMoEMaxTopK ||
        invocation.routed_intermediate <= 0 || (invocation.routed_intermediate % 32) != 0 ||
        invocation.shared_intermediate <= 0 || (invocation.shared_intermediate % 32) != 0)
        return hipErrorInvalidValue;

    if (!invocation.trunk_out || !invocation.hc_norm_gain || !invocation.hc_normalized_out ||
        !invocation.hc_activated_down_out || !invocation.hc_read_logits_out ||
        !invocation.hc_mixed_out || !invocation.routing_indices_out ||
        !invocation.routing_weights_out || !invocation.shared_output ||
        !invocation.route_partials || !invocation.scratch)
        return hipErrorInvalidValue;
    if (!invocation.mapped_route_slots_mode &&
        (!invocation.shared_gate_inp || !invocation.combined_out))
        return hipErrorInvalidValue;
    if (invocation.mapped_route_slots_mode &&
        (invocation.hc_mixed_internal_fp16 || invocation.route_partials_internal_fp16 ||
         !invocation.runtime_layer))
        return hipErrorInvalidValue;

    if (!invocation.skip_hc_prefix && invocation.has_previous_write &&
        (!invocation.prev_write_residual || !invocation.prev_write_block || !invocation.prev_write_gates))
        return hipErrorInvalidValue;

    const bool floating_routed = deviceMoEWeightFormatIsFloating(invocation.routed_weight_format);
    if (!invocation.runtime_layer)
    {
        if (floating_routed)
        {
            if (!invocation.direct_floating_gate_descs ||
                !invocation.direct_floating_up_descs ||
                !invocation.direct_floating_down_descs)
                return hipErrorInvalidValue;
        }
        else if (!invocation.direct_gate_descs || !invocation.direct_up_descs || !invocation.direct_down_descs)
        {
            return hipErrorInvalidValue;
        }
    }

    // 32-bit saddr byte offsets require each single activation/weight matrix span <= UINT32_MAX.
    const auto fitsU32 = [](std::size_t a, std::size_t b) noexcept {
        return a <= (static_cast<std::size_t>(0xFFFFFFFFu) / (b ? b : 1u));
    };
    const std::size_t uH = static_cast<std::size_t>(invocation.hidden);
    const std::size_t uR = static_cast<std::size_t>(invocation.low_rank);
    const std::size_t uM = static_cast<std::size_t>(invocation.row_capacity);
    const std::size_t uFr = static_cast<std::size_t>(invocation.routed_intermediate);
    const std::size_t uFs = static_cast<std::size_t>(invocation.shared_intermediate);
    if (!fitsU32(uM, 4u * uH) || !fitsU32(4u * uH, uR) ||
        !fitsU32(uH, uFr) || !fitsU32(uH, uFs))
        return hipErrorInvalidValue;

    const int H = invocation.hidden;
    const int R = invocation.low_rank;
    if (!isFloatingOrQuantisedValid(invocation.hc_down, R, 4 * H, false) ||
        !isFloatingOrQuantisedValid(invocation.hc_up, 4 * H, R, false) ||
        !isFloatingOrQuantisedValid(invocation.shared_gate, invocation.shared_intermediate, H, false) ||
        !isFloatingOrQuantisedValid(invocation.shared_up, invocation.shared_intermediate, H, false) ||
        !isFloatingOrQuantisedValid(invocation.shared_down, H, invocation.shared_intermediate, false) ||
        !isFloatingOrQuantisedValid(invocation.hc_injection, 4, 4 * H, true))
        return hipErrorInvalidValue;

    if (invocation.router_weights.encoding == WeightEncoding::NativeQuantised)
    {
        if (!isQuantisedOperandValid(invocation.router_weights, invocation.num_experts, H))
            return hipErrorInvalidValue;
    }
    else
    {
        if (invocation.router_weights.encoding != WeightEncoding::FP32 &&
            invocation.router_weights.encoding != WeightEncoding::FP16 &&
            invocation.router_weights.encoding != WeightEncoding::BF16)
            return hipErrorInvalidValue;
        if (invocation.hc_mixed_internal_fp16 &&
            (invocation.router_weights.encoding != WeightEncoding::FP16 || (H & 31) != 0))
            return hipErrorInvalidValue;
        if (!invocation.router_weights.floating_weights ||
            invocation.router_weights.n != invocation.num_experts ||
            invocation.router_weights.k != H)
            return hipErrorInvalidValue;
    }

    if (invocation.route_partials_internal_fp16 && (H & 3) != 0)
        return hipErrorInvalidValue;

    const ScratchLayout L = computeScratchLayout(
        invocation.row_capacity, H, R, invocation.num_experts,
        invocation.top_k, invocation.routed_intermediate, invocation.shared_intermediate,
        deviceNeedsRoutedFP32GateUpScratch(device), floating_routed);
    if (invocation.scratch_bytes < L.total_bytes || L.total_bytes > 0xFFFFFFFFu)
        return hipErrorInvalidValue;

    PrefillHCFFNInvocation sealed = invocation;
    if (sealed.skip_hc_prefix)
    {
        // PeerPushAllGatherRowsFP32 delivers FP32 hc_mixed_out; FP16 router packs half2 on the fly (0-ULP).
        sealed.hc_mixed_internal_fp16 = false;
    }
    sealed.scratch_off[kOffCtrl] = static_cast<std::uint32_t>(L.ctrl_off);
    sealed.scratch_off[kOffMixedQ8] = static_cast<std::uint32_t>(L.mixed_q8_off);
    sealed.scratch_off[kOffMixedScales] = static_cast<std::uint32_t>(L.mixed_scales_off);
    sealed.scratch_off[kOffMixedSums] = static_cast<std::uint32_t>(L.mixed_sums_off);
    sealed.scratch_off[kOffSharedGateSc] = static_cast<std::uint32_t>(L.shared_gate_sc_off);
    sealed.scratch_off[kOffInjPartials] = static_cast<std::uint32_t>(L.inj_partials_off);
    sealed.scratch_off[kOffNormQ8] = static_cast<std::uint32_t>(L.norm_q8_off);
    sealed.scratch_off[kOffNormScales] = static_cast<std::uint32_t>(L.norm_scales_off);
    sealed.scratch_off[kOffDownPartials] = static_cast<std::uint32_t>(L.down_partials_off);
    sealed.scratch_off[kOffDownP] = static_cast<std::uint32_t>(L.down_p_off);
    sealed.scratch_off[kOffDownR] = static_cast<std::uint32_t>(L.down_r_off);
    sealed.scratch_off[kOffDownPs] = static_cast<std::uint32_t>(L.down_ps_off);
    sealed.scratch_off[kOffDownRs] = static_cast<std::uint32_t>(L.down_rs_off);
    sealed.scratch_off[kOffExpertCounts] = static_cast<std::uint32_t>(L.expert_counts_off);
    sealed.scratch_off[kOffExpertOffsets] = static_cast<std::uint32_t>(L.expert_offsets_off);
    sealed.scratch_off[kOffWriteHeads] = static_cast<std::uint32_t>(L.write_heads_off);
    sealed.scratch_off[kOffCompactTiles] = static_cast<std::uint32_t>(L.compact_tiles_off);
    sealed.scratch_off[kOffGroupedSlotIds] = static_cast<std::uint32_t>(L.grouped_slot_ids_off);
    sealed.scratch_off[kOffSharedGatePartials] = static_cast<std::uint32_t>(L.shared_gate_partials_off);
    sealed.scratch_off[kOffSharedUpPartials] = static_cast<std::uint32_t>(L.shared_up_partials_off);
    sealed.scratch_off[kOffSharedActQ8] = static_cast<std::uint32_t>(L.shared_act_q8_off);
    sealed.scratch_off[kOffSharedActScales] = static_cast<std::uint32_t>(L.shared_act_scales_off);
    sealed.scratch_off[kOffRouterPartials] = static_cast<std::uint32_t>(L.router_partials_off);
    sealed.scratch_off[kOffRoutedGateOut] = static_cast<std::uint32_t>(L.routed_gate_out_off);
    if (!rocmNativeEmbeddingIQTableView(device, &sealed.iq_tables))
        return hipErrorInvalidValue;

    const bool short_chunk = (sealed.row_capacity <= 128);
    const std::uint64_t gu_mask = sealed.routed_gate_up_codebook_mask;
    const std::uint64_t dn_mask = sealed.routed_down_codebook_mask;
    const bool has_floating_main =
        floating_routed ||
        (sealed.hc_down.encoding != WeightEncoding::NativeQuantised) ||
        (sealed.hc_up.encoding != WeightEncoding::NativeQuantised) ||
        (!sealed.hc_up_two_term) ||
        (sealed.shared_gate.encoding != WeightEncoding::NativeQuantised) ||
        (sealed.shared_up.encoding != WeightEncoding::NativeQuantised) ||
        (sealed.shared_down.encoding != WeightEncoding::NativeQuantised);
    const auto isQ8OrFloat = [](const MatrixOperand &op) noexcept {
        return op.encoding != WeightEncoding::NativeQuantised || op.quantised.codebook_id == 19;
    };
    const bool float_shard_ok =
        has_floating_main &&
        isQ8OrFloat(sealed.hc_down) &&
        isQ8OrFloat(sealed.hc_up) &&
        isQ8OrFloat(sealed.hc_injection) &&
        isQ8OrFloat(sealed.router_weights) &&
        isQ8OrFloat(sealed.shared_gate) &&
        isQ8OrFloat(sealed.shared_up) &&
        isQ8OrFloat(sealed.shared_down) &&
        (floating_routed || (gu_mask == (std::uint64_t{1} << 19) && dn_mask == (std::uint64_t{1} << 19)));
    if (has_floating_main && !float_shard_ok)
        return hipErrorInvalidValue;

    const PrefillHCFFNCodebookShard shard = float_shard_ok
        ? PrefillHCFFNCodebookShard::ShardFloat
        : selectPrefillHCFFNCodebookShard(
              sealed.hc_down.quantised.codebook_id,
              sealed.hc_up.quantised.codebook_id,
              sealed.shared_gate.quantised.codebook_id,
              sealed.shared_up.quantised.codebook_id,
              sealed.shared_down.quantised.codebook_id,
              gu_mask,
              dn_mask,
              (!sealed.skip_hc_prefix && sealed.hc_injection.encoding == WeightEncoding::NativeQuantised),
              sealed.router_weights.encoding == WeightEncoding::NativeQuantised,
              sealed.router_weights.encoding == WeightEncoding::NativeQuantised
                  ? sealed.router_weights.quantised.codebook_id
                  : 19,
              sealed.hc_injection.encoding == WeightEncoding::NativeQuantised
                  ? sealed.hc_injection.quantised.codebook_id
                  : -1);

    const void *fn = nullptr;
    switch (shard)
    {
    case PrefillHCFFNCodebookShard::ShardQ45a:
        fn = prefillHCFFNShardQ45aFunction(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardQ45b:
        fn = prefillHCFFNShardQ45bFunction(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardIQa:
        fn = prefillHCFFNShardIQaFunction(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardIQb:
        fn = prefillHCFFNShardIQbFunction(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardIQc:
        fn = prefillHCFFNShardIQcFunction(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardQ6:
        fn = prefillHCFFNShardQ6Function(short_chunk, gu_mask, dn_mask, sealed.skip_hc_prefix);
        break;
    case PrefillHCFFNCodebookShard::ShardIQd:
        fn = prefillHCFFNShardIQdFunction(short_chunk, gu_mask, dn_mask, sealed.skip_hc_prefix);
        break;
    case PrefillHCFFNCodebookShard::ShardIQ2:
        fn = prefillHCFFNShardIQ2Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardHomA1:
        fn = prefillHCFFNShardHomA1Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardHomA2:
        fn = prefillHCFFNShardHomA2Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardHomB1:
        fn = prefillHCFFNShardHomB1Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardHomB2:
        fn = prefillHCFFNShardHomB2Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardIQ1:
        fn = prefillHCFFNShardIQ1Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardFlexIQ12:
        fn = prefillHCFFNShardFlexIQ12Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardFlexIQ23:
        fn = prefillHCFFNShardFlexIQ23Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardFlexQ4:
        fn = prefillHCFFNShardFlexQ4Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardFlexQ58:
        fn = prefillHCFFNShardFlexQ58Function(short_chunk, gu_mask, dn_mask);
        break;
    case PrefillHCFFNCodebookShard::ShardFloat:
        fn = prefillHCFFNShardFloatFunction(short_chunk, floating_routed);
        break;
    case PrefillHCFFNCodebookShard::GeneralCompat:
        break;
    }

    const bool general = (fn == nullptr) || isPrefillHCFFNCompatShard(shard);
    if (general)
    {
        fn = prefillHCFFNShardGenFunction(short_chunk);
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmRetainedPrefillHCFFN",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device),
            "hc=(" + std::to_string(sealed.hc_down.quantised.codebook_id) + "," +
                std::to_string(sealed.hc_up.quantised.codebook_id) + ") sh=(" +
                std::to_string(sealed.shared_gate.quantised.codebook_id) + "," +
                std::to_string(sealed.shared_up.quantised.codebook_id) + "," +
                std::to_string(sealed.shared_down.quantised.codebook_id) + ") gu=" +
                llaminar2::kernels::formatCompatHexMask(gu_mask) +
                " dn=" + llaminar2::kernels::formatCompatHexMask(dn_mask));
        llaminar2::PerfStatsCollector::Tags tags;
        tags.emplace("hc_down_cb", std::to_string(sealed.hc_down.quantised.codebook_id));
        tags.emplace("hc_up_cb", std::to_string(sealed.hc_up.quantised.codebook_id));
        tags.emplace("sh_gate_cb", std::to_string(sealed.shared_gate.quantised.codebook_id));
        tags.emplace("sh_down_cb", std::to_string(sealed.shared_down.quantised.codebook_id));
        llaminar2::PerfStatsCollector::addCounter(
            "forward_graph",
            "rocm_prefill_hcffn_compat_codebook_dispatches",
            1.0,
            "prepare",
            "ROCm:" + std::to_string(device),
            std::move(tags));
    }

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (prev_dev != device)
    {
        const hipError_t st = hipSetDevice(device);
        if (st != hipSuccess) return st;
    }

    int active_blocks_per_cu = 0;
    hipError_t st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks_per_cu, fn, kThreads, 0);
    if (st == hipSuccess)
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device);
        const int cu_count = hw.compute_units;
        if (active_blocks_per_cu > 0 && cu_count > 0)
        {
            // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
            // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with `prefillGridSync`.
            const int safe_cus = (active_blocks_per_cu == 1)
                ? llaminar2::rocmSafe1WGPerCUPersistentCUs(hw)
                : cu_count;
            // Reserve 14 CUs when co-resident DispatchPackBatch (<= 10 CUs) overlaps with
            // PrefillHCFFN (46 CUs) so 46 + 10 = 56 CUs stays strictly <= Vega20's 56-CU CWSR limit.
            const int reserved_cus = (sealed.routes_ready_flag != nullptr && cu_count > 16)
                ? 14
                : ((sealed.mapped_route_slots_mode && cu_count > 8)
                       ? 6
                       : ((sealed.mapped_route_slots_mode && cu_count > 4) ? 4 : 0));
            const int usable_cus = std::min(safe_cus, (cu_count > reserved_cus) ? (cu_count - reserved_cus) : 1);
            const int max_grid = active_blocks_per_cu * usable_cus;
            admission.invocation = sealed;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(max_grid);
            admission.general_codebooks = general;
            admission.shard = general ? PrefillHCFFNCodebookShard::GeneralCompat : shard;
        }
        else if (st == hipSuccess)
        {
            st = hipErrorInvalidConfiguration;
        }
    }

    if (prev_dev >= 0 && prev_dev != device)
        (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t launchROCmRetainedPrefillHCFFN(
    const PrefillHCFFNAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    PrefillHCFFNInvocation arg = admission.invocation;
    void *args[1] = {&arg};
    return hipLaunchKernel(admission.function, dim3(admission.grid), dim3(kThreads), args, 0, stream);
}

namespace
{
    /** @brief Quantize FP32 [E, K] router gate into block-major Q8_0 [K/32, E] (8 K32 blocks per CTA). */
    __global__ __launch_bounds__(256, 4)
    void rocmQuantizeRouterGateTransposedQ8Kernel(
        const float *__restrict__ src_fp32,
        std::int8_t *__restrict__ dst_q8,
        std::uint16_t *__restrict__ dst_scales_f16,
        int num_experts,
        int hidden)
    {
        const int bpr = hidden >> 5;
        const int sg = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int blk_idx = static_cast<int>(blockIdx.x) * 8 + sg;
        if (blk_idx >= num_experts * bpr) return;
        const int e = blk_idx / bpr;
        const int b = blk_idx - e * bpr;
        const float v = src_fp32[static_cast<std::size_t>(e) * hidden + b * 32 + lane];
        float amax = fabsf(v);
        amax = fmaxf(amax, shflXor32(amax, 16));
        amax = fmaxf(amax, shflXor32(amax, 8));
        amax = fmaxf(amax, shflXor32(amax, 4));
        amax = fmaxf(amax, shflXor32(amax, 2));
        amax = fmaxf(amax, shflXor32(amax, 1));
        const __half hscale = __float2half(amax * (1.0f / 127.0f));
        const float scale = __half2float(hscale);
        const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        const int qi = max(-127, min(127, static_cast<int>(rintf(v * inv))));
        const std::size_t dst_blk = static_cast<std::size_t>(b) * num_experts + e;
        dst_q8[dst_blk * 32u + lane] = static_cast<std::int8_t>(qi);
        if (lane == 0)
            dst_scales_f16[dst_blk] = __half_as_ushort(hscale);
    }
} // namespace

hipError_t launchROCmQuantizeRouterGateTransposedQ8(
    const float *src_fp32,
    std::int8_t *dst_q8,
    std::uint16_t *dst_scales_f16,
    int num_experts,
    int hidden,
    hipStream_t stream) noexcept
{
    if (!src_fp32 || !dst_q8 || !dst_scales_f16 ||
        num_experts <= 0 || hidden <= 0 || (hidden % 32) != 0 ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    const int total_blocks = num_experts * (hidden >> 5);
    const unsigned grid = static_cast<unsigned>((total_blocks + 7) / 8);
    void *args[5] = {
        const_cast<float **>(&src_fp32),
        &dst_q8,
        &dst_scales_f16,
        &num_experts,
        &hidden
    };
    return hipLaunchKernel(
        reinterpret_cast<const void *>(rocmQuantizeRouterGateTransposedQ8Kernel),
        dim3(grid), dim3(256), args, 0, stream);
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn

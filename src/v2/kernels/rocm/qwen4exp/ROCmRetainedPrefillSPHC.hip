/**
 * @file ROCmRetainedPrefillSPHC.hip
 * @brief Fast Q8_0 persistent cooperative ROCm SP-HC megakernel, WriteOnly terminal kernel,
 *        and host admission/launch dispatcher (0-ULP, 0B spills across gfx906 & gfx1100).
 */
#define LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHCCommon.hip.inc"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::retained_prefill_sp_hc
{
namespace
{
    bool isSupportedQuantised(const MatrixOperand &op, int n, int k) noexcept
    {
        if (op.encoding != WeightEncoding::NativeQuantised ||
            op.n != n || op.k != k || !op.quantised.valid() ||
            op.quantised.n != n || op.quantised.k != k)
            return false;
        const int cb = op.quantised.codebook_id;
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 ||
               cb == kNativeQuantisedIQ4XSSourceScaleCodebook ||
               cb == kNativeQuantisedMXFP4Codebook ||
               cb == kNativeQuantisedQ2_0Codebook;
    }

    bool isSupportedFlex(const MatrixOperand &op, int n, int k, bool allow_absent) noexcept
    {
        if (op.encoding == WeightEncoding::Absent) return allow_absent;
        if (op.encoding == WeightEncoding::NativeQuantised) return isSupportedQuantised(op, n, k);
        return op.n == n && op.k == k && op.floating_weights != nullptr &&
               (op.encoding == WeightEncoding::FP16 ||
                op.encoding == WeightEncoding::BF16 ||
                op.encoding == WeightEncoding::FP32);
    }

    /** @brief Terminal write-only residual write (with optional fused PeerPush RS + Trunk AllGather, 0B spills). */
    __global__ __launch_bounds__(kThreads, 4)
    void rocmRetainedPrefillSPHCWriteOnlyKernel(PrefillSPHCInvocation inv)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        __shared__ llaminar2::rocm::peer_push_row_sharded::PeerPushMode3Shared peer_smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int global_live = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (global_live <= 0)
            return;

        if (phase0PeerPushReduceScatter(inv, peer_smem, global_live))
            return;

        const auto slice = computeQwen4ExpSPRowSlice(global_live, inv.rank, inv.participants);
        const int local_live = __builtin_amdgcn_readfirstlane(slice.row_count);
        if (local_live > 0)
        {
            const unsigned lane = static_cast<unsigned>(freshTid());
            const unsigned uH = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(inv.hidden));
            const unsigned vh = uH >> 2;
            const std::size_t k4 = static_cast<std::size_t>(4u) * uH;
            const bool read_glob = __builtin_amdgcn_readfirstlane(inv.read_global_trunk_offset ? 1 : 0) != 0;
            const bool read_glob_blk = __builtin_amdgcn_readfirstlane(inv.read_global_block_offset ? 1 : 0) != 0;
            const float *res_base = read_glob
                ? (inv.prev_write_residual + static_cast<std::size_t>(slice.row_start) * k4)
                : inv.prev_write_residual;
            const float *blk_base = read_glob_blk
                ? (inv.prev_write_block + static_cast<std::size_t>(slice.row_start) * uH)
                : inv.prev_write_block;
            const int total_tasks = local_live * 4;

            #pragma unroll 1
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
            {
                const int row = task >> 2;
                const std::size_t base = static_cast<std::size_t>(task) * uH;
                const float g0 = qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[task]);
                const auto *res4 = reinterpret_cast<const float4 *>(res_base + base);
                const auto *blk4 = reinterpret_cast<const float4 *>(blk_base + static_cast<std::size_t>(row) * uH);
                auto *out4 = reinterpret_cast<f32x4 *>(inv.trunk_out + base);
                for (unsigned i = lane; i < vh; i += kThreads)
                {
                    const float4 rv = res4[i];
                    const float4 bv = blk4[i];
                    const f32x4 out_v{
                        qwen4exp::branch_norm_native::residualValue(rv.x, g0, bv.x),
                        qwen4exp::branch_norm_native::residualValue(rv.y, g0, bv.y),
                        qwen4exp::branch_norm_native::residualValue(rv.z, g0, bv.z),
                        qwen4exp::branch_norm_native::residualValue(rv.w, g0, bv.w)};
                    *reinterpret_cast<f32x4 *>(out4 + i) = out_v;
                }
            }
        }

        phase4PeerPushAllGather(inv, peer_smem, inv.trunk_out, global_live);
    }

    /** @brief Fast 3-CTA/CU Q8_0 persistent cooperative SP-HC megakernel (with fused PeerPush RS + AG, 0-ULP, 0B spills). */
    template <bool QsaContract, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillSPHCQ8Kernel(PrefillSPHCInvocation inv)
    {
        __shared__ PrefillSPHCShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int global_live = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (global_live <= 0)
            return;

        if (phase0PeerPushReduceScatter(inv, smem.peer, global_live))
            return;

        const auto slice = computeQwen4ExpSPRowSlice(global_live, inv.rank, inv.participants);
        const int local_live = __builtin_amdgcn_readfirstlane(slice.row_count);
        if (local_live > 0)
        {
            auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
                return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
            };
            const unsigned norm_pad_blocks = ShortChunk ? 0u : 2u;

            // Phase 1: Optional HC write + BranchRMSNorm + SingleQ8(norm) + FP32 Injection partials
            {
                auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<QsaContract, ShortChunk, true, false>(
                    inv, smem, local_live, global_live, slice.row_start,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inj_partials, inv_rms_buf, true, norm_pad_blocks * 32u);
            }
            prefillGridSync<0u>(inv.scratch);

            // Phase 1b: Injection reduction / inline Q8_0 (zero extra barrier, zero BF16/FP16 code bloat!)
            const int k_blocks = (inv.hidden * 4) >> 5;
            const int norm_bpr_stride = k_blocks + static_cast<int>(norm_pad_blocks);
            phase1bReduceInjectFast<QsaContract, false, false>(
                inv, smem,
                reinterpret_cast<const float *>(sp(kOffInjPartials)),
                reinterpret_cast<const int8_t *>(sp(kOffNormQ8)),
                reinterpret_cast<const float *>(sp(kOffNormScales)),
                local_live, norm_bpr_stride);

            // Phase 2: HC Down [R, 4H] with Split-K & K-reduction matched to global_live / global_row_capacity!
            int down_sk = QsaContract
                ? ((ShortChunk || global_live <= 128) ? 12 : 6)
                : 6;
            if (down_sk > k_blocks) down_sk = (k_blocks > 0) ? k_blocks : 1;
            {
                auto *norm_q8 = reinterpret_cast<const int8_t *>(sp(kOffNormQ8));
                auto *norm_scales = reinterpret_cast<const float *>(sp(kOffNormScales));
                auto *down_partials = reinterpret_cast<float *>(sp(kOffDownPartials));
                if constexpr (ShortChunk)
                {
                    if constexpr (QsaContract)
                        phaseQ8Down32x64K2(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                            down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                    else
                        phaseQ8Down32x32K4(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                            down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                }
                else
                {
                    phaseQ8Down32x64SeqK<false>(smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live, norm_bpr_stride);
                }
            }
            prefillGridSync<1u>(inv.scratch);

            // Phase 2b: Split-K Reduce + /4-SiLU + Two-Term Q8 Publication
            phase2bDownReducePublish<QsaContract>(
                inv,
                reinterpret_cast<const float *>(sp(kOffDownPartials)),
                local_live, down_sk,
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)));
            prefillGridSync<2u>(inv.scratch);

            // Phase 3: Fused 32x32 4-Branch HC_Up + ResidualRead -> local_mixed_out [local_live, H]
            {
                const auto *inv_rms_buf = reinterpret_cast<const float *>(sp(kOffInjPartials)) +
                    static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                phase3HCUp4ReadToMixed<false, !ShortChunk>(
                    inv, smem, local_live,
                    reinterpret_cast<const int8_t *>(sp(kOffDownP)),
                    reinterpret_cast<const float *>(sp(kOffDownPs)),
                    reinterpret_cast<const int8_t *>(sp(kOffDownR)),
                    reinterpret_cast<const float *>(sp(kOffDownRs)),
                    inv_rms_buf);
            }
        }

        phase4PeerPushAllGather(inv, smem.peer, inv.local_mixed_out, global_live);
    }
} // namespace

std::size_t retainedROCmPrefillSPHCScratchBytes(
    int local_row_capacity, int hidden, int low_rank) noexcept
{
    return computeScratchLayout(local_row_capacity, hidden, low_rank).total_bytes;
}

hipError_t prepareROCmRetainedPrefillSPHC(
    const PrefillSPHCInvocation &invocation,
    int device,
    PrefillSPHCAdmission &admission,
    bool reserve_coresidency)
{
    admission = {};
    const int H = invocation.hidden;
    const int R = invocation.low_rank;
    if (device < 0 ||
        invocation.row_capacity <= 0 ||
        invocation.local_row_capacity <= 0 ||
        invocation.participants < 2 ||
        invocation.rank < 0 || invocation.rank >= invocation.participants ||
        H <= 0 || (H % 64) != 0 ||
        !invocation.trunk_out)
        return hipErrorInvalidValue;

    if (invocation.has_previous_write &&
        (!invocation.prev_write_residual || !invocation.prev_write_block || !invocation.prev_write_gates))
        return hipErrorInvalidValue;
    if (invocation.read_global_trunk_offset && !invocation.prev_write_residual)
        return hipErrorInvalidValue;

    const bool has_fused_peer = (invocation.peer_rs_input != nullptr) || (invocation.peer_ag_output != nullptr);
    if (has_fused_peer)
    {
        const auto &pb = invocation.peer_push;
        if (!pb.endpoints || !pb.abort ||
            pb.rank != invocation.rank ||
            pb.layout.participants != invocation.participants ||
            pb.layout.blocks == 0u ||
            pb.layout.bank_elements / PeerPushLayout::elements_per_block != pb.layout.blocks ||
            !invocation.scratch || invocation.scratch_bytes < kBarrierBytes)
            return hipErrorInvalidValue;

        const auto rangesOverlap = [](const void *a_ptr, std::size_t a_bytes,
                                      const void *b_ptr, std::size_t b_bytes) noexcept {
            const auto a = reinterpret_cast<std::uintptr_t>(a_ptr);
            const auto b = reinterpret_cast<std::uintptr_t>(b_ptr);
            return (a > UINTPTR_MAX - a_bytes) || (b > UINTPTR_MAX - b_bytes) ||
                   (a < b + b_bytes && b < a + a_bytes);
        };
        if (invocation.peer_rs_input)
        {
            if (!invocation.has_previous_write || !invocation.prev_write_block ||
                (reinterpret_cast<std::uintptr_t>(invocation.peer_rs_input) % alignof(float)) != 0u ||
                (reinterpret_cast<std::uintptr_t>(invocation.prev_write_block) % alignof(float)) != 0u)
                return hipErrorInvalidValue;
            const std::size_t in_b = static_cast<std::size_t>(invocation.row_capacity) * static_cast<std::size_t>(H) * sizeof(float);
            const std::size_t out_b = static_cast<std::size_t>(invocation.local_row_capacity) * static_cast<std::size_t>(H) * sizeof(float);
            if (rangesOverlap(invocation.peer_rs_input, in_b, invocation.prev_write_block, out_b))
                return hipErrorInvalidValue;
        }
        if (invocation.peer_ag_output)
        {
            const float *ag_src = invocation.write_only ? invocation.trunk_out : invocation.local_mixed_out;
            if (!ag_src || invocation.peer_ag_columns == 0u ||
                (reinterpret_cast<std::uintptr_t>(ag_src) % alignof(float)) != 0u ||
                (reinterpret_cast<std::uintptr_t>(invocation.peer_ag_output) % alignof(float)) != 0u)
                return hipErrorInvalidValue;
            const std::size_t in_b = static_cast<std::size_t>(invocation.local_row_capacity) * invocation.peer_ag_columns * sizeof(float);
            const std::size_t out_b = static_cast<std::size_t>(invocation.row_capacity) * invocation.peer_ag_columns * sizeof(float);
            if (rangesOverlap(ag_src, in_b, invocation.peer_ag_output, out_b))
                return hipErrorInvalidValue;
        }
    }

    PrefillSPHCInvocation sealed = invocation;
    const void *fn = nullptr;
    bool general = false;

    if (invocation.write_only)
    {
        if (!invocation.has_previous_write)
            return hipErrorInvalidValue;
        fn = reinterpret_cast<const void *>(rocmRetainedPrefillSPHCWriteOnlyKernel);
    }
    else
    {
        if (R <= 0 || (R % 32) != 0 ||
            !invocation.hc_norm_gain || !invocation.local_mixed_out || !invocation.scratch)
            return hipErrorInvalidValue;
        if (!isSupportedFlex(invocation.hc_down, R, 4 * H, false) ||
            !isSupportedFlex(invocation.hc_up, 4 * H, R, false) ||
            !isSupportedFlex(invocation.hc_injection, 4, 4 * H, true))
            return hipErrorInvalidValue;

        const auto fitsU32 = [](std::size_t a, std::size_t b) noexcept {
            return a <= (static_cast<std::size_t>(0xFFFFFFFFu) / (b ? b : 1u));
        };
        if (!fitsU32(static_cast<std::size_t>(invocation.local_row_capacity), 4u * static_cast<std::size_t>(H)) ||
            !fitsU32(4u * static_cast<std::size_t>(H), static_cast<std::size_t>(R)))
            return hipErrorInvalidValue;

        const ScratchLayout L = computeScratchLayout(invocation.local_row_capacity, H, R);
        if (invocation.scratch_bytes < L.total_bytes || L.total_bytes > 0xFFFFFFFFu)
            return hipErrorInvalidValue;

        sealed.scratch_off[kOffInjPartials]  = L.inj_partials_off;
        sealed.scratch_off[kOffNormQ8]       = L.norm_q8_off;
        sealed.scratch_off[kOffNormScales]   = L.norm_scales_off;
        sealed.scratch_off[kOffDownPartials] = L.down_partials_off;
        sealed.scratch_off[kOffDownP]        = L.down_p_off;
        sealed.scratch_off[kOffDownR]        = L.down_r_off;
        sealed.scratch_off[kOffDownPs]       = L.down_ps_off;
        sealed.scratch_off[kOffDownRs]       = L.down_rs_off;
        if (!rocmNativeEmbeddingIQTableView(device, &sealed.iq_tables))
            return hipErrorInvalidValue;

        const bool qsa_contract = (sealed.site_kind == SPHCSiteKind::QSA);
        const bool short_chunk = (sealed.row_capacity <= 128);
        const bool inj_float16 =
            (sealed.hc_injection_out != nullptr &&
             (sealed.hc_injection.encoding == WeightEncoding::FP16 ||
              sealed.hc_injection.encoding == WeightEncoding::BF16));
        const bool inj_q8_ok =
            (sealed.hc_injection.encoding == WeightEncoding::Absent ||
             sealed.hc_injection.encoding == WeightEncoding::FP32 ||
             sealed.hc_injection.encoding == WeightEncoding::FP16 ||
             sealed.hc_injection.encoding == WeightEncoding::BF16 ||
             (sealed.hc_injection.encoding == WeightEncoding::NativeQuantised &&
              sealed.hc_injection.quantised.codebook_id == 19));
        const bool inj_iq4nl_ok =
            (sealed.hc_injection.encoding == WeightEncoding::Absent ||
             sealed.hc_injection.encoding == WeightEncoding::FP32 ||
             (sealed.hc_injection.encoding == WeightEncoding::NativeQuantised &&
              sealed.hc_injection.quantised.codebook_id == 4));
        const bool has_floating_hc =
            (sealed.hc_down.encoding != WeightEncoding::NativeQuantised) ||
            (sealed.hc_up.encoding != WeightEncoding::NativeQuantised) ||
            (!sealed.hc_up_two_term);
        const bool float_hc_ok =
            has_floating_hc &&
            (sealed.hc_down.encoding != WeightEncoding::NativeQuantised || sealed.hc_down.quantised.codebook_id == 19) &&
            (sealed.hc_up.encoding != WeightEncoding::NativeQuantised || sealed.hc_up.quantised.codebook_id == 19) &&
            inj_q8_ok &&
            (sealed.hc_normalized_out != nullptr) &&
            (sealed.hc_up.encoding == WeightEncoding::NativeQuantised || sealed.hc_read_logits_out != nullptr);
        if (has_floating_hc && !float_hc_ok)
            return hipErrorInvalidValue;

        const bool q8_fast =
            !has_floating_hc &&
            (H <= 3072) &&
            (sealed.hc_down.quantised.codebook_id == 19) &&
            (sealed.hc_up.quantised.codebook_id == 19) &&
            inj_q8_ok &&
            (!inj_float16 || sealed.hc_normalized_out != nullptr);
        const auto isQ4568 = [](const MatrixOperand &op) noexcept {
            if (op.encoding != WeightEncoding::NativeQuantised)
                return false;
            const int cb = op.quantised.codebook_id;
            return cb == 5 || cb == 7 || cb == 8 || cb == 19;
        };
        const bool inj_mix_ok =
            (sealed.hc_injection.encoding == WeightEncoding::Absent ||
             sealed.hc_injection.encoding == WeightEncoding::FP32 ||
             sealed.hc_injection.encoding == WeightEncoding::FP16 ||
             sealed.hc_injection.encoding == WeightEncoding::BF16 ||
             isQ4568(sealed.hc_injection));
        const bool iq4nl_fast =
            !has_floating_hc &&
            !qsa_contract && sealed.iq4nl_hc_fast &&
            (H <= 3072) && ((H & 63) == 0) &&
            (sealed.hc_down.quantised.codebook_id == 4) &&
            (sealed.hc_up.quantised.codebook_id == 4) &&
            inj_iq4nl_ok;
        const bool mix_fast =
            !has_floating_hc &&
            (H <= 3072) && ((H & 63) == 0) &&
            isQ4568(sealed.hc_down) &&
            isQ4568(sealed.hc_up) &&
            inj_mix_ok &&
            (sealed.hc_normalized_out != nullptr) &&
            (sealed.hc_read_logits_out != nullptr);

        if (float_hc_ok)
        {
            fn = detail::getSPHCFloatKernelFn(qsa_contract, short_chunk);
        }
        else if (q8_fast)
        {
            if (inj_float16)
            {
                fn = detail::getSPHCQ8FloatInjKernelFn(qsa_contract, short_chunk);
            }
            else if (qsa_contract)
            {
                fn = short_chunk
                    ? reinterpret_cast<const void *>(rocmRetainedPrefillSPHCQ8Kernel<true, true>)
                    : reinterpret_cast<const void *>(rocmRetainedPrefillSPHCQ8Kernel<true, false>);
            }
            else
            {
                fn = short_chunk
                    ? reinterpret_cast<const void *>(rocmRetainedPrefillSPHCQ8Kernel<false, true>)
                    : reinterpret_cast<const void *>(rocmRetainedPrefillSPHCQ8Kernel<false, false>);
            }
        }
        else if (iq4nl_fast)
        {
            fn = detail::getSPHCIQ4NLKernelFn(short_chunk);
        }
        else if (mix_fast)
        {
            fn = detail::getSPHCMixKernelFn(qsa_contract, short_chunk);
        }
        else
        {
            general = true;
            // Universal shard needs hc_normalized_out & hc_read_logits_out when hc_up is non-Q8/non-IQ4NL-fast
            const bool need_compat_bufs =
                (sealed.hc_up.quantised.codebook_id != 19 &&
                 !(sealed.iq4nl_hc_fast && sealed.hc_up.quantised.codebook_id == 4)) ||
                (sealed.hc_injection_out != nullptr &&
                 sealed.hc_injection.encoding != WeightEncoding::Absent &&
                 sealed.hc_injection.encoding != WeightEncoding::FP32);
            if (need_compat_bufs && (!sealed.hc_normalized_out || !sealed.hc_read_logits_out))
                return hipErrorInvalidValue;
            fn = detail::getSPHCGenKernelFn(qsa_contract, short_chunk);
            llaminar2::kernels::warnGeneralCompatDispatch(
                "ROCmRetainedPrefillSPHC",
                llaminar2::kernels::formatCompatDeviceLabel("ROCm", device),
                "hc_down=" + std::to_string(int(sealed.hc_down.quantised.codebook_id)) +
                    " hc_up=" + std::to_string(int(sealed.hc_up.quantised.codebook_id)) +
                    " hc_inj=" + (sealed.hc_injection.encoding == WeightEncoding::NativeQuantised
                                      ? std::to_string(int(sealed.hc_injection.quantised.codebook_id))
                                      : std::string("non_quant")));
        }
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
            // When `reserve_coresidency` is enabled (ExpertOverlay / Dynamic rebalance / mapped CPU-GPU
            // topology), additionally reserve 6 CUs (4 on <=8-CU parts) matching `PrefillGDN`/`PrefillQSA`
            // /`PrefillHCFFN`/`ReturnFoldGate` so concurrent background streams (e.g. `cpu_to_gpu_repack`)
            // cannot be starved by a 100%-CU cooperative launch.
            const int safe_cus = (active_blocks_per_cu == 1)
                ? llaminar2::rocmSafe1WGPerCUPersistentCUs(hw)
                : cu_count;
            const int reserved_cus = (reserve_coresidency && cu_count > 8)
                ? 6
                : ((reserve_coresidency && cu_count > 4) ? 4 : 0);
            const int usable_cus = std::min(safe_cus, (cu_count > reserved_cus) ? (cu_count - reserved_cus) : 1);
            int max_grid = active_blocks_per_cu * usable_cus;
            if (invocation.write_only && !has_fused_peer)
            {
                const int max_tasks = invocation.local_row_capacity * 4;
                if (max_tasks > 0 && max_tasks < max_grid)
                    max_grid = max_tasks;
            }
            admission.invocation = sealed;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(max_grid);
            admission.general_codebooks = general;
        }
        else
        {
            st = hipErrorInvalidConfiguration;
        }
    }

    if (prev_dev >= 0 && prev_dev != device)
        (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t launchROCmRetainedPrefillSPHC(
    const PrefillSPHCAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    PrefillSPHCInvocation arg = admission.invocation;
    void *args[1] = {&arg};
    return hipLaunchKernel(admission.function, dim3(admission.grid), dim3(kThreads), args, 0, stream);
}

} // namespace llaminar2::rocm::retained_prefill_sp_hc

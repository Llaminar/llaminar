/**
 * @file ROCmGroupedVerifierGDN.hip
 * @brief Host dispatch and admission for the persistent ROCm Grouped MTP Verifier GDN megakernel.
 */
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.h"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/PerfStatsCollector.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_gdn
{
namespace detail
{
    const void *getGDNVerifierKernelShardQ8(int qkv, int z, int out) noexcept;
    const void *getGDNVerifierKernelShardQ5(int qkv, int z, int out) noexcept;
    const void *getGDNVerifierKernelShardQ4(int qkv, int out) noexcept;
    const void *getGDNVerifierCompact8KernelShardQ8(int qkv, int z, int out) noexcept;
    const void *getGDNVerifierCompact8Q8FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8Q8FastQ8ABKernel() noexcept;
    const void *getGDNVerifierCompact8Q6KFastKernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8Q8Q6FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8Q8OutQ6FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8Q5Q6FastKernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact16Q8FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact16Q8FastQ8ABKernel() noexcept;
    const void *getGDNVerifierCompact16Q6KFastKernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact16Q8Q6FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact16Q8OutQ6FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact16Q5Q6FastKernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q8FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q8FastQ8ABKernel() noexcept;
    const void *getGDNVerifierCompact1Q6KFastKernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q8Q6FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q8OutQ6FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q5Q6FastKernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q8Fast2048Kernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q8FastQ8AB2048Kernel() noexcept;
    const void *getGDNVerifierCompact1Q8Fast2048SingleKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q8FastQ8AB2048SingleKernel() noexcept;
    const void *getGDNVerifierCompact1Q6KFast2048Kernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q6KFastQ8AB2048Kernel(int out) noexcept;
    const void *getGDNVerifierCompact1Q6KFast2048SingleKernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact1Q6KFastQ8AB2048SingleKernel(int out) noexcept;
    const void *getGDNVerifierCompact8Q8Fast2048Kernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8Q8FastQ8AB2048Kernel() noexcept;
    const void *getGDNVerifierCompact8Q6KFast2048Kernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8Q6KFastQ8AB2048Kernel(int out) noexcept;
    const void *getGDNVerifierCompact8Q8Fast2048SingleKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8Q8FastQ8AB2048SingleKernel() noexcept;
    const void *getGDNVerifierCompact8Q6KFast2048SingleKernel(int out, bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8Q6KFastQ8AB2048SingleKernel(int out) noexcept;
    const void *getGDNVerifierCompact8KernelShardQ5(int qkv, int z, int out) noexcept;
    const void *getGDNVerifierCompact8KernelShardQ4(int qkv, int out) noexcept;
    const void *getGDNVerifierKernelShardMix() noexcept;
    const void *getGDNVerifierKernelShardFloat() noexcept;
    const void *getGDNVerifierKernelShardGen() noexcept;
} // namespace detail

namespace
{
    using namespace grouped_verifier;

    const void *selectGroupedVerifierGDNCompact8Kernel(int qkv, int z, int out) noexcept
    {
        if (const void *fn = detail::getGDNVerifierCompact8KernelShardQ8(qkv, z, out)) return fn;
        if (const void *fn = detail::getGDNVerifierCompact8KernelShardQ5(qkv, z, out)) return fn;
        if (qkv == z)
        {
            if (const void *fn = detail::getGDNVerifierCompact8KernelShardQ4(qkv, out)) return fn;
        }
        return nullptr;
    }

    const void *selectGroupedVerifierGDNKernel(
        const GroupedVerifierGDNInvocation &inv, bool &needs_iq) noexcept
    {
        needs_iq = false;
        const bool has_floating_main =
            (inv.hc.hc_down.encoding != WeightEncoding::NativeQuantised) ||
            (inv.hc.hc_up.encoding != WeightEncoding::NativeQuantised) ||
            (!inv.hc.two_term_up) ||
            (inv.w_qkv.encoding != WeightEncoding::NativeQuantised) ||
            (inv.w_z.encoding != WeightEncoding::NativeQuantised) ||
            (inv.w_out.encoding != WeightEncoding::NativeQuantised);
        if (has_floating_main)
        {
            needs_iq = true;
            return detail::getGDNVerifierKernelShardFloat();
        }
        const bool a_q8 = (inv.w_a.encoding == WeightEncoding::NativeQuantised &&
                           inv.w_a.quantised.codebook_id == 19);
        const bool b_q8 = (inv.w_b.encoding == WeightEncoding::NativeQuantised &&
                           inv.w_b.quantised.codebook_id == 19);
        const bool ab_ok =
            (inv.w_a.encoding != WeightEncoding::NativeQuantised &&
             inv.w_b.encoding != WeightEncoding::NativeQuantised) ||
            (a_q8 && b_q8);
        // `denseQuantisedProj{StagedChunk1024,2x8Compact8,1x16Compact8}` use `SbMode=2` (at most 2 hoisted
        // superblocks, i.e. <= 8 blocks/part) for `SuperblockCoded` operands and `SbMode=-1` otherwise,
        // so route rare `is_sb && bpp > 8` (`kp < 10` for K=2560) safely to the universal kernel.
        const auto sbKpOk = [](const VerifierMatrixOperand &op, int k_dim) noexcept -> bool {
            if ((op.quantised.metadata_layout & 0x80u) == 0u)
                return true;
            const int bpr = k_dim >> 5;
            const int kp = (op.k_partitions > 0) ? ((op.k_partitions > bpr) ? bpr : op.k_partitions) : 1;
            return ((bpr + kp - 1) / kp) <= 8;
        };
        const bool aux_ok =
            (inv.hc.injection.encoding != WeightEncoding::NativeQuantised ||
             inv.hc.injection.quantised.codebook_id == 19) &&
            ab_ok &&
            sbKpOk(inv.w_qkv, inv.hc.hidden) &&
            sbKpOk(inv.w_z, inv.hc.hidden) &&
            sbKpOk(inv.w_out, inv.n_v_heads * 128) &&
            inv.hc.hidden <= 20480 && (inv.n_v_heads * 128) <= 20480;
        const int hc_d = inv.hc.hc_down.quantised.codebook_id;
        const int hc_u = inv.hc.hc_up.quantised.codebook_id;
        const int qkv = inv.w_qkv.quantised.codebook_id;
        const int z = inv.w_z.quantised.codebook_id;
        const int out = inv.w_out.quantised.codebook_id;
        if (aux_ok && hc_d == 19 && hc_u == 19)
        {
            if (const void *fn = detail::getGDNVerifierKernelShardQ8(qkv, z, out)) return fn;
            if (const void *fn = detail::getGDNVerifierKernelShardQ5(qkv, z, out)) return fn;
            if (qkv == z)
            {
                if (const void *fn = detail::getGDNVerifierKernelShardQ4(qkv, out)) return fn;
            }
        }
        const auto isQ4568 = [](int cb) noexcept {
            return cb == 5 || cb == 7 || cb == 8 || cb == 19;
        };
        const bool inj_mix_ok =
            inv.hc.injection.encoding != WeightEncoding::NativeQuantised ||
            isQ4568(inv.hc.injection.quantised.codebook_id);
        if (ab_ok && inj_mix_ok &&
            isQ4568(hc_d) && isQ4568(hc_u) &&
            isQ4568(qkv) && isQ4568(z) && isQ4568(out) &&
            inv.hc.hidden <= 20480 && (inv.n_v_heads * 128) <= 20480)
        {
            return detail::getGDNVerifierKernelShardMix();
        }
        needs_iq = true;
        return detail::getGDNVerifierKernelShardGen();
    }
} // namespace

std::size_t groupedVerifierGDNScratchBytes(
    int row_capacity, int hidden, int low_rank, int n_v_heads) noexcept
{
    // Pad ExactRows buckets [2..8] -> 8 and [9..16] -> 16 so transposed Compact8Fast / Compact16Fast
    // Scalar-K$ scratch layouts fit identically without extra PMA BOM (overlaid SerialGraphFamily bank).
    const int scratch_rows =
        (row_capacity <= 1) ? 1 : (row_capacity <= 8 ? 8 : (row_capacity <= 16 ? 16 : row_capacity));
    const std::size_t m = static_cast<std::size_t>(scratch_rows);
    const std::size_t n_z = static_cast<std::size_t>(n_v_heads > 0 ? n_v_heads : 1) * 128u;
    std::size_t off = hcPrefixScratchBytes(scratch_rows, hidden, low_rank);
    std::size_t tail_bytes = align64(m * n_z * sizeof(std::int8_t)) +
                             align64(m * (n_z / 32u) * sizeof(float2));
    if (row_capacity <= 1 && n_v_heads == 8)
    {
        // Compact1Fast Nv==8 stages raw recurrence outputs into a disjoint FP32 slice at tail_off
        // so all 56 CTAs read immutable raw outputs in Phase 6b while CTA 0 writes gated-norm attn_output.
        tail_bytes = std::max(tail_bytes, align64(n_z * sizeof(float)));
    }
    return off + tail_bytes;
}

hipError_t prepareROCmGroupedVerifierGDN(
    const GroupedVerifierGDNInvocation &invocation,
    int device_ordinal,
    GroupedVerifierGDNAdmission &admission) noexcept
{
    if (device_ordinal < 0 || invocation.row_capacity < 1 || invocation.row_capacity > kMaxRows ||
        invocation.hc.hidden <= 0 || (invocation.hc.hidden % 64) != 0 ||
        invocation.hc.low_rank <= 0 || (invocation.hc.low_rank % 32) != 0 ||
        invocation.n_v_heads <= 0 || invocation.n_k_heads <= 0 ||
        (!invocation.conv_snapshots && !invocation.conv_state_mut) ||
        (!invocation.compact_transaction.storage && !invocation.rec_state_mut) ||
        !invocation.scratch ||
        invocation.scratch_bytes < groupedVerifierGDNScratchBytes(
            invocation.row_capacity, invocation.hc.hidden, invocation.hc.low_rank, invocation.n_v_heads))
    {
        return hipErrorInvalidValue;
    }

    bool needs_iq = false;
    const void *fn = selectGroupedVerifierGDNKernel(invocation, needs_iq);
    if (!fn)
        return hipErrorInvalidDeviceFunction;

    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t st = hipSetDevice(device_ordinal);
    if (st != hipSuccess)
        return st;

    const bool uses_gen = (fn == detail::getGDNVerifierKernelShardGen());
    if (uses_gen)
    {
        const std::string cb_sig =
            "hc=(" + std::to_string(invocation.hc.hc_down.quantised.codebook_id) + "," +
            std::to_string(invocation.hc.hc_up.quantised.codebook_id) + ") qkv=" +
            std::to_string(invocation.w_qkv.quantised.codebook_id) + " z=" +
            std::to_string(invocation.w_z.quantised.codebook_id) + " ssm_out=" +
            std::to_string(invocation.w_out.quantised.codebook_id);
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmGroupedVerifierGDN",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device_ordinal),
            cb_sig);
        llaminar2::PerfStatsCollector::Tags tags;
        tags.emplace("codebooks", cb_sig);
        llaminar2::PerfStatsCollector::addCounter(
            "forward_graph",
            "rocm_grouped_verifier_gdn_compat_codebook_dispatches",
            1.0,
            "prepare",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device_ordinal),
            std::move(tags));
    }
    const int launch_threads = uses_gen ? kThreads : 1024;
    int arch_major = 0;
    int cu_count = 0;
    int warp_size = 0;
    try
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device_ordinal);
        arch_major = llaminar2::rocmHardwareArchMajor(hw);
        cu_count = hw.compute_units;
        warp_size = hw.native_wave_width;
        st = (cu_count > 0 && warp_size > 0) ? hipSuccess : hipErrorInvalidDevice;
    }
    catch (...)
    {
        st = hipErrorInvalidDevice;
    }

    const bool uses_float = (fn == detail::getGDNVerifierKernelShardFloat());
    GroupedVerifierGDNInvocation bound = invocation;
    if (bound.hc.optional_read_logits_omittable && !uses_gen && !uses_float &&
        bound.hc.hc_up.encoding == WeightEncoding::NativeQuantised &&
        bound.hc.hc_up.quantised.codebook_id == 19 && (bound.hc.low_rank >> 5) <= 10)
    {
        bound.hc.read_logits_out = nullptr;
    }

    const auto compact8AbOk = [](const VerifierMatrixOperand &op, int expected_h) noexcept -> bool {
        if (op.k != expected_h)
            return false;
        if (op.encoding == WeightEncoding::FP32 || op.encoding == WeightEncoding::FP16)
            return true;
        return op.encoding == WeightEncoding::NativeQuantised &&
               op.quantised.codebook_id == 19 &&
               op.k_partitions >= 1 && op.k_partitions <= (expected_h >> 5);
    };

    const bool is_compact1_2048_tp4 =
        (bound.row_capacity == 1 && bound.hc.hidden == 2048 && bound.hc.low_rank == 256 &&
         bound.n_k_heads == 4 && bound.n_v_heads == 8 && bound.hc.hc_up.k_partitions == 1 &&
         bound.w_qkv.k_partitions == 16 && bound.w_z.k_partitions == 16 && bound.w_out.k_partitions == 16 &&
         bound.w_a.encoding == bound.w_b.encoding);
    const bool is_compact1_2048_single =
        (bound.row_capacity == 1 && bound.hc.hidden == 2048 && bound.hc.low_rank == 256 &&
         bound.n_k_heads == 16 && bound.n_v_heads == 32 && bound.hc.hc_up.k_partitions == 1 &&
         bound.w_qkv.k_partitions == 16 && bound.w_z.k_partitions == 16 && bound.w_out.k_partitions == 16 &&
         bound.w_a.encoding == bound.w_b.encoding && !bound.inline_out_peer_push_enabled);
    const bool is_compact1_2048 = is_compact1_2048_tp4 || is_compact1_2048_single;
    const bool is_compact8_2048_tp4 =
        (bound.row_capacity >= 2 && bound.row_capacity <= 8 &&
         bound.hc.hidden == 2048 && bound.hc.low_rank == 256 &&
         bound.n_k_heads == 4 && bound.n_v_heads == 8 &&
         bound.w_qkv.k_partitions == 16 && bound.w_z.k_partitions == 16 && bound.w_out.k_partitions == 16 &&
         bound.w_a.encoding == bound.w_b.encoding &&
         bound.compact_transaction.storage != nullptr && bound.conv_snapshots != nullptr);
    const bool is_compact8_2048_single =
        (bound.row_capacity >= 2 && bound.row_capacity <= 8 &&
         bound.hc.hidden == 2048 && bound.hc.low_rank == 256 &&
         bound.n_k_heads == 16 && bound.n_v_heads == 32 &&
         bound.w_qkv.k_partitions == 16 && bound.w_z.k_partitions == 16 && bound.w_out.k_partitions == 16 &&
         bound.w_a.encoding == bound.w_b.encoding && !bound.inline_out_peer_push_enabled &&
         bound.compact_transaction.storage != nullptr && bound.conv_snapshots != nullptr);
    const bool is_compact8_2048 = is_compact8_2048_tp4 || is_compact8_2048_single;
    const bool is_compact_2560 =
        (bound.hc.hidden == 2560 && bound.hc.low_rank == 320);
    const bool inj_q8_ok =
        is_compact8_2048 &&
        bound.hc.injection.encoding == WeightEncoding::NativeQuantised &&
        bound.hc.injection.quantised.codebook_id == 19 &&
        bound.hc.injection.n == 4 && bound.hc.injection.k == 8192 &&
        bound.hc.injection.k_partitions == 16;

    if (st == hipSuccess && !uses_gen && !uses_float && warp_size == 64 && cu_count == 60 &&
        bound.row_capacity >= 1 && bound.row_capacity <= 8 &&
        (is_compact_2560 || is_compact1_2048 || is_compact8_2048) &&
        bound.hc.hc_down.quantised.codebook_id == 19 &&
        bound.hc.hc_up.quantised.codebook_id == 19 &&
        bound.hc.hc_down.k_partitions == 16 &&
        bound.hc.read_logits_out == nullptr &&
        bound.tree_metadata == nullptr &&
        ((bound.hc.injection.encoding == WeightEncoding::Absent) ||
         (bound.hc.injection.encoding == WeightEncoding::FP32 &&
          bound.hc.injection.n == 4 && bound.hc.injection.k == bound.hc.hidden * 4) ||
         inj_q8_ok) &&
        compact8AbOk(bound.w_a, bound.hc.hidden) &&
        compact8AbOk(bound.w_b, bound.hc.hidden) &&
        bound.w_qkv.k_partitions >= 1 && bound.w_qkv.k_partitions <= 16 &&
        bound.w_z.k_partitions >= 1 && bound.w_z.k_partitions <= 16 &&
        bound.w_out.k_partitions >= 1 && bound.w_out.k_partitions <= 16)
    {
        const int n_z = bound.n_v_heads * 128;
        const int n_qkv = bound.n_k_heads * 256 + n_z;
        const int n_tot = n_qkv + n_z;
        if (is_compact1_2048_single || is_compact8_2048_single ||
            (n_z > 0 && n_z <= 2560 && n_qkv > 0 && n_tot <= 5120))
        {
            const int qkv_cb = bound.w_qkv.quantised.codebook_id;
            const int z_cb = bound.w_z.quantised.codebook_id;
            const int out_cb = bound.w_out.quantised.codebook_id;
            const void *fast_fn = nullptr;
            if (is_compact1_2048_single)
            {
                const bool ab_float =
                    (bound.w_a.encoding == WeightEncoding::FP16 || bound.w_a.encoding == WeightEncoding::FP32);
                const bool ab_fp16 = (bound.w_a.encoding == WeightEncoding::FP16);
                const bool ab_q8 = (bound.w_a.encoding == WeightEncoding::NativeQuantised);
                if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q8Fast2048SingleKernel(ab_fp16);
                else if (ab_q8 && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q8FastQ8AB2048SingleKernel();
                else if (ab_float && qkv_cb == 8 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q6KFast2048SingleKernel(out_cb, ab_fp16);
                else if (ab_q8 && qkv_cb == 8 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q6KFastQ8AB2048SingleKernel(out_cb);
            }
            else if (is_compact1_2048_tp4)
            {
                const bool ab_float =
                    (bound.w_a.encoding == WeightEncoding::FP16 || bound.w_a.encoding == WeightEncoding::FP32);
                const bool ab_fp16 = (bound.w_a.encoding == WeightEncoding::FP16);
                const bool ab_q8 = (bound.w_a.encoding == WeightEncoding::NativeQuantised);
                if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q8Fast2048Kernel(ab_fp16);
                else if (ab_q8 && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q8FastQ8AB2048Kernel();
                else if (ab_float && qkv_cb == 8 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q6KFast2048Kernel(out_cb, ab_fp16);
                else if (ab_q8 && qkv_cb == 8 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q6KFastQ8AB2048Kernel(out_cb);
            }
            else if (is_compact8_2048_tp4)
            {
                const bool ab_float =
                    (bound.w_a.encoding == WeightEncoding::FP16 || bound.w_a.encoding == WeightEncoding::FP32);
                const bool ab_fp16 = (bound.w_a.encoding == WeightEncoding::FP16);
                const bool ab_q8 = (bound.w_a.encoding == WeightEncoding::NativeQuantised);
                if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q8Fast2048Kernel(ab_fp16);
                else if (ab_q8 && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q8FastQ8AB2048Kernel();
                else if (ab_float && qkv_cb == 8 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q6KFast2048Kernel(out_cb, ab_fp16);
                else if (ab_q8 && qkv_cb == 8 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q6KFastQ8AB2048Kernel(out_cb);
            }
            else if (is_compact8_2048_single)
            {
                const bool ab_float =
                    (bound.w_a.encoding == WeightEncoding::FP16 || bound.w_a.encoding == WeightEncoding::FP32);
                const bool ab_fp16 = (bound.w_a.encoding == WeightEncoding::FP16);
                const bool ab_q8 = (bound.w_a.encoding == WeightEncoding::NativeQuantised);
                if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q8Fast2048SingleKernel(ab_fp16);
                else if (ab_q8 && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q8FastQ8AB2048SingleKernel();
                else if (ab_float && qkv_cb == 8 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q6KFast2048SingleKernel(out_cb, ab_fp16);
                else if (ab_q8 && qkv_cb == 8 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q6KFastQ8AB2048SingleKernel(out_cb);
            }
            else if (bound.row_capacity >= 2 && bound.row_capacity <= 8 &&
                bound.n_k_heads == 4 && bound.n_v_heads == 12 &&
                bound.w_qkv.k_partitions == 16 &&
                bound.w_z.k_partitions == 16 &&
                bound.w_out.k_partitions == 16 &&
                bound.w_a.encoding == bound.w_b.encoding)
            {
                const bool ab_float =
                    (bound.w_a.encoding == WeightEncoding::FP16 || bound.w_a.encoding == WeightEncoding::FP32);
                const bool ab_fp16 = (bound.w_a.encoding == WeightEncoding::FP16);
                const bool ab_q8 = (bound.w_a.encoding == WeightEncoding::NativeQuantised);
                if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q8FastKernel(ab_fp16);
                else if (ab_q8 && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q8FastQ8ABKernel();
                else if (ab_float && qkv_cb == 8 && z_cb == 8 && (out_cb == 19 || out_cb == 8))
                    fast_fn = detail::getGDNVerifierCompact8Q6KFastKernel(out_cb, ab_fp16);
                else if (ab_float && qkv_cb == 19 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact8Q8Q6FastKernel(ab_fp16);
                else if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 8)
                    fast_fn = detail::getGDNVerifierCompact8Q8OutQ6FastKernel(ab_fp16);
                else if (ab_float && qkv_cb == 7 && z_cb == 8 && (out_cb == 19 || out_cb == 7))
                    fast_fn = detail::getGDNVerifierCompact8Q5Q6FastKernel(out_cb, ab_fp16);
            }
            else if (bound.row_capacity == 1 && bound.hc.hc_up.k_partitions == 1 &&
                     bound.n_k_heads == 4 && bound.n_v_heads == 12 &&
                     bound.w_qkv.k_partitions == 16 &&
                     bound.w_z.k_partitions == 16 &&
                     bound.w_out.k_partitions == 16 &&
                     bound.w_a.encoding == bound.w_b.encoding)
            {
                const bool ab_float =
                    (bound.w_a.encoding == WeightEncoding::FP16 || bound.w_a.encoding == WeightEncoding::FP32);
                const bool ab_fp16 = (bound.w_a.encoding == WeightEncoding::FP16);
                const bool ab_q8 = (bound.w_a.encoding == WeightEncoding::NativeQuantised);
                if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q8FastKernel(ab_fp16);
                else if (ab_q8 && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q8FastQ8ABKernel();
                else if (ab_float && qkv_cb == 8 && z_cb == 8 && (out_cb == 19 || out_cb == 8))
                    fast_fn = detail::getGDNVerifierCompact1Q6KFastKernel(out_cb, ab_fp16);
                else if (ab_float && qkv_cb == 19 && z_cb == 8 && out_cb == 19)
                    fast_fn = detail::getGDNVerifierCompact1Q8Q6FastKernel(ab_fp16);
                else if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 8)
                    fast_fn = detail::getGDNVerifierCompact1Q8OutQ6FastKernel(ab_fp16);
                else if (ab_float && qkv_cb == 7 && z_cb == 8 && (out_cb == 19 || out_cb == 7))
                    fast_fn = detail::getGDNVerifierCompact1Q5Q6FastKernel(out_cb, ab_fp16);
            }
            if (fast_fn)
            {
                fn = fast_fn;
            }
            else if (is_compact_2560)
            {
                const int g_qkv = (112 * n_qkv + (n_tot >> 1)) / n_tot;
                const int g_z = 112 - g_qkv;
                if (g_qkv > 0 && g_z > 0 && ((n_qkv + g_qkv - 1) / g_qkv) <= 44 && ((n_z + g_z - 1) / g_z) <= 44)
                {
                    if (const void *compact_fn = selectGroupedVerifierGDNCompact8Kernel(qkv_cb, z_cb, out_cb))
                    {
                        fn = compact_fn;
                    }
                }
            }
        }
    }
    else if (st == hipSuccess && !uses_gen && warp_size == 64 && cu_count == 60 &&
             bound.row_capacity >= 9 && bound.row_capacity <= 16 &&
             bound.hc.hidden == 2560 && bound.hc.low_rank == 320 &&
             bound.hc.hc_down.quantised.codebook_id == 19 &&
             bound.hc.hc_up.quantised.codebook_id == 19 &&
             bound.hc.hc_down.k_partitions == 16 &&
             bound.hc.read_logits_out == nullptr &&
             bound.tree_metadata == nullptr &&
             bound.n_k_heads == 4 && bound.n_v_heads == 12 &&
             bound.w_qkv.k_partitions == 16 &&
             bound.w_z.k_partitions == 16 &&
             bound.w_out.k_partitions == 16 &&
             compact8AbOk(bound.w_a, 2560) &&
             compact8AbOk(bound.w_b, 2560) &&
             bound.w_a.encoding == bound.w_b.encoding)
    {
        const int qkv_cb = bound.w_qkv.quantised.codebook_id;
        const int z_cb = bound.w_z.quantised.codebook_id;
        const int out_cb = bound.w_out.quantised.codebook_id;
        const bool ab_float =
            (bound.w_a.encoding == WeightEncoding::FP16 || bound.w_a.encoding == WeightEncoding::FP32);
        const bool ab_fp16 = (bound.w_a.encoding == WeightEncoding::FP16);
        const bool ab_q8 = (bound.w_a.encoding == WeightEncoding::NativeQuantised);
        const void *fast16_fn = nullptr;
        if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
            fast16_fn = detail::getGDNVerifierCompact16Q8FastKernel(ab_fp16);
        else if (ab_q8 && qkv_cb == 19 && z_cb == 19 && out_cb == 19)
            fast16_fn = detail::getGDNVerifierCompact16Q8FastQ8ABKernel();
        else if (ab_float && qkv_cb == 8 && z_cb == 8 && (out_cb == 19 || out_cb == 8))
            fast16_fn = detail::getGDNVerifierCompact16Q6KFastKernel(out_cb, ab_fp16);
        else if (ab_float && qkv_cb == 19 && z_cb == 8 && out_cb == 19)
            fast16_fn = detail::getGDNVerifierCompact16Q8Q6FastKernel(ab_fp16);
        else if (ab_float && qkv_cb == 19 && z_cb == 19 && out_cb == 8)
            fast16_fn = detail::getGDNVerifierCompact16Q8OutQ6FastKernel(ab_fp16);
        else if (ab_float && qkv_cb == 7 && z_cb == 8 && (out_cb == 19 || out_cb == 7))
            fast16_fn = detail::getGDNVerifierCompact16Q5Q6FastKernel(out_cb, ab_fp16);
        if (fast16_fn)
            fn = fast16_fn;
    }

    // If inline PeerPush AR is requested on Qwen4 M=1 (H=2048) and the selected non-Compact1 Q4/Q5/Q8
    // shard lacks inline PeerPush (e.g., UD-Q2_K_XL hc=(19,19) qkv=7 z=7 out=19 -> ShardQ5), route to
    // ShardMix (which supports all {5,7,8,19} + 2-barrier M=1 HC prefix + inline PeerPush AR!).
    if (bound.inline_out_peer_push_enabled && !uses_gen && !uses_float &&
        bound.row_capacity == 1 && bound.hc.hidden == 2048)
    {
        const bool already_inline_pp =
            (fn == detail::getGDNVerifierCompact1Q8Fast2048Kernel(true) ||
             fn == detail::getGDNVerifierCompact1Q8Fast2048Kernel(false) ||
             fn == detail::getGDNVerifierCompact1Q8FastQ8AB2048Kernel() ||
             fn == detail::getGDNVerifierCompact1Q6KFast2048Kernel(19, true) ||
             fn == detail::getGDNVerifierCompact1Q6KFast2048Kernel(19, false) ||
             fn == detail::getGDNVerifierCompact1Q6KFastQ8AB2048Kernel(19) ||
             fn == detail::getGDNVerifierKernelShardMix());
        const auto isQ4568 = [](int cb) noexcept { return cb == 5 || cb == 7 || cb == 8 || cb == 19; };
        const bool mix_ok =
            bound.hc.hc_down.encoding == WeightEncoding::NativeQuantised &&
            bound.hc.hc_up.encoding == WeightEncoding::NativeQuantised &&
            bound.w_qkv.encoding == WeightEncoding::NativeQuantised &&
            bound.w_z.encoding == WeightEncoding::NativeQuantised &&
            bound.w_out.encoding == WeightEncoding::NativeQuantised &&
            isQ4568(bound.hc.hc_down.quantised.codebook_id) &&
            isQ4568(bound.hc.hc_up.quantised.codebook_id) &&
            isQ4568(bound.w_qkv.quantised.codebook_id) &&
            isQ4568(bound.w_z.quantised.codebook_id) &&
            isQ4568(bound.w_out.quantised.codebook_id) &&
            (bound.hc.injection.encoding != WeightEncoding::NativeQuantised ||
             isQ4568(bound.hc.injection.quantised.codebook_id));
        if (!already_inline_pp && mix_ok)
            fn = detail::getGDNVerifierKernelShardMix();
    }

    int max_blocks_per_cu = 0;
    if (st == hipSuccess && cu_count > 0)
        st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, launch_threads, 0);
    if (prev_device >= 0 && prev_device != device_ordinal)
        (void)hipSetDevice(prev_device);
    if (st != hipSuccess || cu_count <= 0 || max_blocks_per_cu <= 0)
        return st != hipSuccess ? st : hipErrorLaunchOutOfResources;

    if (needs_iq)
    {
        if (!rocmNativeEmbeddingIQTableView(device_ordinal, &bound.iq_tables))
            return hipErrorInvalidValue;
    }

    const unsigned cap_per_cu = uses_gen ? 4u : 1u;
    const unsigned per_cu = std::min(static_cast<unsigned>(max_blocks_per_cu), cap_per_cu);
    // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
    // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with cross-CTA barriers.
    const int usable_cus = (per_cu == 1u)
        ? llaminar2::rocmSafe1WGPerCUPersistentCUs(arch_major, warp_size, cu_count)
        : cu_count;
    const unsigned resident = static_cast<unsigned>(usable_cus) * per_cu;
    if (bound.inline_out_peer_push_enabled)
    {
        const auto &pp = bound.inline_out_peer_push;
        const std::size_t h_u = static_cast<std::size_t>(bound.hc.hidden);
        const std::size_t min_blocks = (h_u + 1023u) >> 10u;
        const bool fn_supports_inline_pp =
            (fn == detail::getGDNVerifierCompact1Q8Fast2048Kernel(true) ||
             fn == detail::getGDNVerifierCompact1Q8Fast2048Kernel(false) ||
             fn == detail::getGDNVerifierCompact1Q8FastQ8AB2048Kernel() ||
             fn == detail::getGDNVerifierCompact1Q6KFast2048Kernel(19, true) ||
             fn == detail::getGDNVerifierCompact1Q6KFast2048Kernel(19, false) ||
             fn == detail::getGDNVerifierCompact1Q6KFastQ8AB2048Kernel(19) ||
             fn == detail::getGDNVerifierCompact1Q8FastKernel(true) ||
             fn == detail::getGDNVerifierCompact1Q8FastKernel(false) ||
             fn == detail::getGDNVerifierCompact1Q8FastQ8ABKernel() ||
             fn == detail::getGDNVerifierCompact1Q6KFastKernel(19, true) ||
             fn == detail::getGDNVerifierCompact1Q6KFastKernel(19, false) ||
             fn == detail::getGDNVerifierCompact1Q6KFastKernel(8, true) ||
             fn == detail::getGDNVerifierCompact1Q6KFastKernel(8, false) ||
             fn == detail::getGDNVerifierCompact1Q8Q6FastKernel(true) ||
             fn == detail::getGDNVerifierCompact1Q8Q6FastKernel(false) ||
             fn == detail::getGDNVerifierCompact1Q8OutQ6FastKernel(true) ||
             fn == detail::getGDNVerifierCompact1Q8OutQ6FastKernel(false) ||
             fn == detail::getGDNVerifierCompact1Q5Q6FastKernel(19, true) ||
             fn == detail::getGDNVerifierCompact1Q5Q6FastKernel(19, false) ||
             fn == detail::getGDNVerifierCompact1Q5Q6FastKernel(7, true) ||
             fn == detail::getGDNVerifierCompact1Q5Q6FastKernel(7, false) ||
             (fn == detail::getGDNVerifierKernelShardMix() && bound.hc.hidden == 2048) ||
             (fn == detail::getGDNVerifierKernelShardFloat() && bound.hc.hidden == 2048));
        if (!fn_supports_inline_pp ||
            resident != static_cast<unsigned>(llaminar2::kROCmMI50Safe1WGPerCUPersistentGrid) ||
            launch_threads != 1024 ||
            bound.row_capacity != 1 || bound.live_rows != nullptr ||
            (bound.hc.hidden != 2560 && bound.hc.hidden != 2048) ||
            pp.endpoints == nullptr || pp.abort == nullptr ||
            pp.layout.participants != 4 || pp.layout.blocks < min_blocks ||
            pp.layout.bank_elements < h_u || pp.rank < 0 || pp.rank >= 4)
        {
            return hipErrorInvalidValue;
        }
    }
    admission.invocation = bound;
    admission.function = fn;
    admission.grid_blocks = std::max(1u, resident);
    admission.block_threads = static_cast<unsigned>(launch_threads);
    admission.device_ordinal = device_ordinal;
    return hipSuccess;
}

hipError_t launchROCmGroupedVerifierGDN(
    const GroupedVerifierGDNAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid_blocks == 0u ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u)
    {
        return hipErrorInvalidValue;
    }
    GroupedVerifierGDNInvocation inv = admission.invocation;
    void *args[] = {&inv};
    return hipLaunchKernel(
        admission.function,
        dim3(admission.grid_blocks, 1u, 1u),
        dim3(admission.block_threads, 1u, 1u),
        args,
        0u,
        stream);
}

} // namespace llaminar2::rocm::grouped_verifier_gdn

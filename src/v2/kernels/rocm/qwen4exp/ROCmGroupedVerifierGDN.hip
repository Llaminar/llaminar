/**
 * @file ROCmGroupedVerifierGDN.hip
 * @brief Host dispatch and admission for the persistent ROCm Grouped MTP Verifier GDN megakernel.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierGDN.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_gdn
{
namespace detail
{
    const void *getGDNVerifierKernelShardQ8(int qkv, int out) noexcept;
    const void *getGDNVerifierKernelShardQ5(int qkv, int out) noexcept;
    const void *getGDNVerifierKernelShardQ4(int qkv, int out) noexcept;
    const void *getGDNVerifierCompact8KernelShardQ8(int qkv, int out) noexcept;
    const void *getGDNVerifierCompact8Q8FastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8Q6KFastKernel(bool ab_is_fp16) noexcept;
    const void *getGDNVerifierCompact8KernelShardQ5(int qkv, int out) noexcept;
    const void *getGDNVerifierCompact8KernelShardQ4(int qkv, int out) noexcept;
    const void *getGDNVerifierKernelShardGen() noexcept;
} // namespace detail

namespace
{
    using namespace grouped_verifier;

    const void *selectGroupedVerifierGDNCompact8Kernel(int qkv, int out) noexcept
    {
        if (const void *fn = detail::getGDNVerifierCompact8KernelShardQ8(qkv, out)) return fn;
        if (const void *fn = detail::getGDNVerifierCompact8KernelShardQ5(qkv, out)) return fn;
        if (const void *fn = detail::getGDNVerifierCompact8KernelShardQ4(qkv, out)) return fn;
        return nullptr;
    }

    const void *selectGroupedVerifierGDNKernel(
        const GroupedVerifierGDNInvocation &inv, bool &needs_iq) noexcept
    {
        needs_iq = false;
        const bool aux_ok =
            (inv.hc.injection.encoding != WeightEncoding::NativeQuantised ||
             inv.hc.injection.quantised.codebook_id == 19) &&
            inv.w_a.encoding != WeightEncoding::NativeQuantised &&
            inv.w_b.encoding != WeightEncoding::NativeQuantised &&
            inv.hc.hidden <= 20480 && (inv.n_v_heads * 128) <= 20480;
        const int hc_d = inv.hc.hc_down.quantised.codebook_id;
        const int hc_u = inv.hc.hc_up.quantised.codebook_id;
        const int qkv = inv.w_qkv.quantised.codebook_id;
        const int z = inv.w_z.quantised.codebook_id;
        const int out = inv.w_out.quantised.codebook_id;
        if (aux_ok && hc_d == 19 && hc_u == 19 && qkv == z)
        {
            if (const void *fn = detail::getGDNVerifierKernelShardQ8(qkv, out)) return fn;
            if (const void *fn = detail::getGDNVerifierKernelShardQ5(qkv, out)) return fn;
            if (const void *fn = detail::getGDNVerifierKernelShardQ4(qkv, out)) return fn;
        }
        needs_iq = true;
        return detail::getGDNVerifierKernelShardGen();
    }
} // namespace

std::size_t groupedVerifierGDNScratchBytes(
    int row_capacity, int hidden, int low_rank, int n_v_heads) noexcept
{
    const std::size_t m = static_cast<std::size_t>(row_capacity > 0 ? row_capacity : 1);
    const std::size_t n_z = static_cast<std::size_t>(n_v_heads > 0 ? n_v_heads : 1) * 128u;
    std::size_t off = hcPrefixScratchBytes(row_capacity, hidden, low_rank);
    off += align64(m * n_z * sizeof(std::int8_t));
    off += align64(m * (n_z / 32u) * sizeof(float2));
    return off;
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
    const int launch_threads = uses_gen ? kThreads : 1024;
    int cu_count = 0;
    int warp_size = 0;
    st = hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device_ordinal);
    if (st == hipSuccess)
        st = hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, device_ordinal);

    GroupedVerifierGDNInvocation bound = invocation;
    if (bound.hc.optional_read_logits_omittable && !uses_gen &&
        bound.hc.hc_up.quantised.codebook_id == 19 && (bound.hc.low_rank >> 5) <= 10)
    {
        bound.hc.read_logits_out = nullptr;
    }

    if (st == hipSuccess && !uses_gen && warp_size == 64 && cu_count == 60 &&
        bound.row_capacity >= 1 && bound.row_capacity <= 8 &&
        bound.hc.hidden == 2560 && bound.hc.low_rank == 320 &&
        bound.hc.hc_down.quantised.codebook_id == 19 &&
        bound.hc.hc_up.quantised.codebook_id == 19 &&
        bound.hc.hc_down.k_partitions == 16 &&
        bound.hc.read_logits_out == nullptr &&
        bound.tree_metadata == nullptr &&
        ((bound.hc.injection.encoding == WeightEncoding::Absent) ||
         (bound.hc.injection.encoding == WeightEncoding::FP32 &&
          bound.hc.injection.n == 4 && bound.hc.injection.k == 10240)) &&
        ((bound.w_a.encoding == WeightEncoding::FP32 || bound.w_a.encoding == WeightEncoding::FP16) && bound.w_a.k == 2560) &&
        ((bound.w_b.encoding == WeightEncoding::FP32 || bound.w_b.encoding == WeightEncoding::FP16) && bound.w_b.k == 2560) &&
        bound.w_qkv.quantised.codebook_id == bound.w_z.quantised.codebook_id &&
        bound.w_qkv.k_partitions >= 1 && bound.w_qkv.k_partitions <= 16 &&
        bound.w_z.k_partitions >= 1 && bound.w_z.k_partitions <= 16 &&
        bound.w_out.k_partitions >= 1 && bound.w_out.k_partitions <= 16)
    {
        const int n_z = bound.n_v_heads * 128;
        const int n_qkv = bound.n_k_heads * 256 + n_z;
        const int n_tot = n_qkv + n_z;
        if (n_z > 0 && n_z <= 2560 && n_qkv > 0 && n_tot <= 5120)
        {
            if (bound.n_k_heads == 4 && bound.n_v_heads == 12 &&
                bound.w_out.quantised.codebook_id == 19 &&
                bound.w_qkv.k_partitions == 16 &&
                bound.w_z.k_partitions == 16 &&
                bound.w_out.k_partitions == 16 &&
                bound.w_a.encoding == bound.w_b.encoding &&
                (bound.w_a.encoding == WeightEncoding::FP16 || bound.w_a.encoding == WeightEncoding::FP32) &&
                ((bound.w_qkv.quantised.codebook_id == 19 && bound.w_z.quantised.codebook_id == 19) ||
                 (bound.w_qkv.quantised.codebook_id == 8 && bound.w_z.quantised.codebook_id == 8)))
            {
                const bool ab_fp16 = (bound.w_a.encoding == WeightEncoding::FP16);
                fn = (bound.w_qkv.quantised.codebook_id == 19)
                    ? detail::getGDNVerifierCompact8Q8FastKernel(ab_fp16)
                    : detail::getGDNVerifierCompact8Q6KFastKernel(ab_fp16);
            }
            else
            {
                const int g_qkv = (120 * n_qkv + (n_tot >> 1)) / n_tot;
                const int g_z = 120 - g_qkv;
                if (g_qkv > 0 && g_z > 0 && ((n_qkv + g_qkv - 1) / g_qkv) <= 44 && ((n_z + g_z - 1) / g_z) <= 44)
                {
                    if (const void *compact_fn = selectGroupedVerifierGDNCompact8Kernel(
                            bound.w_qkv.quantised.codebook_id, bound.w_out.quantised.codebook_id))
                    {
                        fn = compact_fn;
                    }
                }
            }
        }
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
    const unsigned resident = static_cast<unsigned>(cu_count) *
                              static_cast<unsigned>(std::min(static_cast<unsigned>(max_blocks_per_cu), cap_per_cu));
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

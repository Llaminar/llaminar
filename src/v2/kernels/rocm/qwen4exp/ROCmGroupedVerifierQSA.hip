/**
 * @file ROCmGroupedVerifierQSA.hip
 * @brief Host dispatch and admission for persistent ROCm Grouped MTP Verifier QSA Pre/Post megakernels.
 */
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_qsa
{
namespace detail
{
    const void *getQSAPreVerifierKernelFast(int qkv) noexcept;
    const void *getQSAPostVerifierKernelFast(int wo) noexcept;
    const void *getQSAPreVerifierKernelGen() noexcept;
    const void *getQSAPostVerifierKernelGen() noexcept;
} // namespace detail

namespace
{
    using namespace grouped_verifier;

    const void *selectQSAPreKernel(const GroupedVerifierQSAPreInvocation &inv, bool &needs_iq) noexcept
    {
        needs_iq = false;
        const bool aux_ok =
            (inv.hc.injection.encoding != WeightEncoding::NativeQuantised ||
             inv.hc.injection.quantised.codebook_id == 19) &&
            (!inv.has_qsa_indexer ||
             (inv.qsa_key.encoding != WeightEncoding::NativeQuantised &&
              (!inv.has_query_proj || inv.qsa_query.encoding != WeightEncoding::NativeQuantised))) &&
            inv.hc.hidden <= 20480;
        const int hcd = inv.hc.hc_down.quantised.codebook_id;
        const int hcu = inv.hc.hc_up.quantised.codebook_id;
        const int q = inv.wq.quantised.codebook_id;
        const int k = inv.wk.quantised.codebook_id;
        const int v = inv.wv.quantised.codebook_id;
        if (aux_ok && hcd == 19 && hcu == 19 && q == k && k == v)
        {
            if (const void *fn = detail::getQSAPreVerifierKernelFast(q))
                return fn;
        }
        needs_iq = true;
        return detail::getQSAPreVerifierKernelGen();
    }

    const void *selectQSAPostKernel(const GroupedVerifierQSAPostInvocation &inv, bool &needs_iq) noexcept
    {
        needs_iq = false;
        if (inv.feature_dim <= 20480)
        {
            if (const void *fn = detail::getQSAPostVerifierKernelFast(inv.wo.quantised.codebook_id))
                return fn;
        }
        needs_iq = true;
        return detail::getQSAPostVerifierKernelGen();
    }
} // namespace

std::size_t groupedVerifierQSAPreScratchBytes(int row_capacity, int hidden, int low_rank) noexcept
{
    return hcPrefixScratchBytes(row_capacity, hidden, low_rank);
}

std::size_t groupedVerifierQSAPostScratchBytes(int row_capacity, int feature_dim) noexcept
{
    const std::size_t m = static_cast<std::size_t>(row_capacity > 0 ? row_capacity : 1);
    const std::size_t f = static_cast<std::size_t>(feature_dim > 0 ? feature_dim : 32);
    return align64(kBarrierBytes) + align64(m * f * sizeof(std::int8_t)) + align64(m * (f / 32u) * sizeof(float2));
}

hipError_t prepareROCmGroupedVerifierQSAPre(
    const GroupedVerifierQSAPreInvocation &invocation,
    int device_ordinal,
    GroupedVerifierQSAPreAdmission &admission) noexcept
{
    if (device_ordinal < 0 || invocation.row_capacity < 1 || invocation.row_capacity > kMaxRows ||
        invocation.hc.hidden <= 0 || (invocation.hc.hidden % 64) != 0 ||
        invocation.hc.low_rank <= 0 || (invocation.hc.low_rank % 32) != 0 ||
        invocation.local_q_heads <= 0 || invocation.local_kv_heads <= 0 ||
        !invocation.scratch ||
        invocation.scratch_bytes < groupedVerifierQSAPreScratchBytes(
            invocation.row_capacity, invocation.hc.hidden, invocation.hc.low_rank))
    {
        return hipErrorInvalidValue;
    }

    bool needs_iq = false;
    const void *fn = selectQSAPreKernel(invocation, needs_iq);
    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t st = hipSetDevice(device_ordinal);
    if (st != hipSuccess) return st;

    const bool uses_gen = (fn == detail::getQSAPreVerifierKernelGen());
    const int launch_threads = uses_gen ? kThreads : 1024;
    int cu_count = 0;
    st = hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device_ordinal);
    int max_blocks_per_cu = 0;
    if (st == hipSuccess && cu_count > 0)
        st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, launch_threads, 0);
    if (prev_device >= 0 && prev_device != device_ordinal)
        (void)hipSetDevice(prev_device);
    if (st != hipSuccess || cu_count <= 0 || max_blocks_per_cu <= 0)
        return st != hipSuccess ? st : hipErrorLaunchOutOfResources;

    GroupedVerifierQSAPreInvocation bound = invocation;
    if (bound.hc.optional_read_logits_omittable && !uses_gen &&
        bound.hc.hc_up.quantised.codebook_id == 19 && (bound.hc.low_rank >> 5) <= 10)
    {
        bound.hc.read_logits_out = nullptr;
    }
    if (needs_iq)
    {
        if (!rocmNativeEmbeddingIQTableView(device_ordinal, &bound.iq_tables))
            return hipErrorInvalidValue;
    }

    const unsigned cap_per_cu = uses_gen ? 4u : 1u;
    admission.invocation = bound;
    admission.function = fn;
    admission.grid_blocks = std::max(1u, static_cast<unsigned>(cu_count) *
                                         static_cast<unsigned>(std::min(static_cast<unsigned>(max_blocks_per_cu), cap_per_cu)));
    admission.block_threads = static_cast<unsigned>(launch_threads);
    admission.device_ordinal = device_ordinal;
    return hipSuccess;
}

hipError_t launchROCmGroupedVerifierQSAPre(
    const GroupedVerifierQSAPreAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid_blocks == 0u || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    GroupedVerifierQSAPreInvocation inv = admission.invocation;
    void *args[] = {&inv};
    return hipLaunchKernel(
        admission.function, dim3(admission.grid_blocks, 1u, 1u), dim3(admission.block_threads, 1u, 1u),
        args, 0u, stream);
}

hipError_t prepareROCmGroupedVerifierQSAPost(
    const GroupedVerifierQSAPostInvocation &invocation,
    int device_ordinal,
    GroupedVerifierQSAPostAdmission &admission) noexcept
{
    if (device_ordinal < 0 || invocation.row_capacity < 1 || invocation.row_capacity > kMaxRows ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        invocation.feature_dim <= 0 || (invocation.feature_dim % 32) != 0 ||
        !invocation.scratch ||
        invocation.scratch_bytes < groupedVerifierQSAPostScratchBytes(invocation.row_capacity, invocation.feature_dim))
    {
        return hipErrorInvalidValue;
    }

    bool needs_iq = false;
    const void *fn = selectQSAPostKernel(invocation, needs_iq);
    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t st = hipSetDevice(device_ordinal);
    if (st != hipSuccess) return st;

    const bool uses_gen = (fn == detail::getQSAPostVerifierKernelGen());
    const int launch_threads = uses_gen ? kThreads : 1024;
    int cu_count = 0;
    st = hipDeviceGetAttribute(&cu_count, hipDeviceAttributeMultiprocessorCount, device_ordinal);
    int max_blocks_per_cu = 0;
    if (st == hipSuccess && cu_count > 0)
        st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_cu, fn, launch_threads, 0);
    if (prev_device >= 0 && prev_device != device_ordinal)
        (void)hipSetDevice(prev_device);
    if (st != hipSuccess || cu_count <= 0 || max_blocks_per_cu <= 0)
        return st != hipSuccess ? st : hipErrorLaunchOutOfResources;

    GroupedVerifierQSAPostInvocation bound = invocation;
    if (needs_iq)
    {
        if (!rocmNativeEmbeddingIQTableView(device_ordinal, &bound.iq_tables))
            return hipErrorInvalidValue;
    }

    const unsigned cap_per_cu = uses_gen ? 4u : 1u;
    admission.invocation = bound;
    admission.function = fn;
    admission.grid_blocks = std::max(1u, static_cast<unsigned>(cu_count) *
                                         static_cast<unsigned>(std::min(static_cast<unsigned>(max_blocks_per_cu), cap_per_cu)));
    admission.block_threads = static_cast<unsigned>(launch_threads);
    admission.device_ordinal = device_ordinal;
    return hipSuccess;
}

hipError_t launchROCmGroupedVerifierQSAPost(
    const GroupedVerifierQSAPostAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid_blocks == 0u || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    GroupedVerifierQSAPostInvocation inv = admission.invocation;
    void *args[] = {&inv};
    return hipLaunchKernel(
        admission.function, dim3(admission.grid_blocks, 1u, 1u), dim3(admission.block_threads, 1u, 1u),
        args, 0u, stream);
}

} // namespace llaminar2::rocm::grouped_verifier_qsa

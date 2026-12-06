/**
 * @file CUDAGroupedVerifierQSA.cu
 * @brief Cooperative admission, compat-guard instrumentation, and launcher for M = 1..16 CUDA Grouped Verifier QSA.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cuda_runtime.h>

#include <atomic>
#include <stdexcept>
#include <string>

namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::grouped_verifier_qsa
{
namespace detail
{
    const void *lookupVerifierQSAPreShard1Entry(VerifierQSACodebookMode mode) noexcept;
    const void *lookupVerifierQSAPreShardCompatEntry() noexcept;
    const void *lookupVerifierQSAPostShard1Entry(VerifierQSACodebookMode mode) noexcept;
    const void *lookupVerifierQSAPostShardCompatEntry() noexcept;
} // namespace detail

namespace
{
    constexpr unsigned kThreads = 256u;

    bool validProj(const VerifierProjection &p, int n, int k, bool require_out = true) noexcept
    {
        return p.weights.valid() && p.weights.n == n && p.weights.k == k &&
               (!require_out || p.output != nullptr) && p.k_partitions > 0 && p.blocks_per_partition > 0;
    }
} // namespace

GroupedVerifierQSAPreAdmission prepareCUDAGroupedVerifierQSAPre(
    DeviceId device,
    GroupedVerifierQSAPreInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAGroupedVerifierQSAPreScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.scratch_off);
    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        inv.local_q_heads <= 0 || inv.local_kv_heads <= 0 ||
        !inv.trunk_out || !inv.norm_gain || !inv.normalized_out ||
        !inv.read_logits_out || !inv.mixed_out ||
        !validProj(inv.hc_down, inv.low_rank, 4 * inv.hidden) ||
        !inv.hc_up_weights.valid() || inv.hc_up_weights.n != 4 * inv.hidden || inv.hc_up_weights.k != inv.low_rank ||
        !validProj(inv.wq, inv.local_q_heads * 512, inv.hidden, false) ||
        !validProj(inv.wk, inv.local_kv_heads * 256, inv.hidden) ||
        !validProj(inv.wv, inv.local_kv_heads * 256, inv.hidden) ||
        !inv.Q || !inv.fa_gate || !inv.position_ids_device ||
        !inv.d_ring_head || !inv.d_cached_tokens || inv.kv_token_capacity <= 0 ||
        !inv.kv_keys_data || !inv.kv_values_data ||
        (static_cast<bool>(inv.replay_out) != static_cast<bool>(inv.row_params_out)) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierQSAPre failed to initialize device IQ lookup tables");

    const std::uint8_t wq_cb = inv.wq.weights.codebook_id;
    const unsigned hd_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
    const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
    const unsigned hd_slots1 = (static_cast<unsigned>(inv.local_q_heads) * 256u) / static_cast<unsigned>(inv.low_rank);
    const unsigned hd_slots2 = (inv.fa_gate != nullptr) ? hd_slots1 : 0u;
    const bool hc_allwarp_ok =
        ((inv.hc_injection.encoding != WeightEncoding::NativeQuantised) ||
         (inv.hc_injection_quant.weights.valid() && inv.hc_injection_quant.weights.codebook_id == 19u)) &&
        (hd_kb >= 8u) && ((inv.low_rank & 15) == 0) &&
        (hd_kb <= hd_slots0 + hd_slots1 + hd_slots2) &&
        (hardware.sm_count > 18);
    const bool key_fast = !inv.qsa_key_out || (inv.qsa_key_float.encoding != WeightEncoding::Absent) ||
        (inv.qsa_key_quant.weights.valid() &&
         (inv.qsa_key_quant.weights.codebook_id == 19u || inv.qsa_key_quant.weights.codebook_id == wq_cb));
    const bool query_fast = !inv.qsa_query_out || (inv.qsa_query_float.encoding != WeightEncoding::Absent) ||
        (inv.qsa_query_quant.weights.valid() &&
         (inv.qsa_query_quant.weights.codebook_id == 19u || inv.qsa_query_quant.weights.codebook_id == wq_cb));

    VerifierQSACodebookMode mode = selectVerifierQSAPreCodebookMode(
        inv.hc_down.weights.codebook_id, inv.hc_up_weights.codebook_id,
        wq_cb, inv.wk.weights.codebook_id, inv.wv.weights.codebook_id,
        key_fast, query_fast, hc_allwarp_ok);

    const void *entry = detail::lookupVerifierQSAPreShard1Entry(mode);
    if (!entry) entry = detail::lookupVerifierQSAPreShardCompatEntry();

    // 20,992 B CTA SMEM fits 2 CTAs/SM (160 CTAs on 82-SM sm_86 -> 3 waves Wq/Wk/Wv, exact 1 wave Wo!).
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (!isVerifierQSACompatCodebookMode(mode) && admitted.maximumGrid() <= 32u)
    {
        mode = VerifierQSACodebookMode::GeneralCompat;
        entry = detail::lookupVerifierQSAPreShardCompatEntry();
        admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
            device, entry, kThreads, 0u, workspace_generation,
            NativeResidentLaunchPolicy::Cooperative, co_residency);
    }

    if (isVerifierQSACompatCodebookMode(mode))
    {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed))
            LOG_WARN("[CUDAGroupedVerifierQSAPre] Dispatching guarded GeneralCompat shard for wq_cb=" << int(wq_cb)
                     << " wk=" << int(inv.wk.weights.codebook_id) << " wv=" << int(inv.wv.weights.codebook_id)
                     << " hc=(" << int(inv.hc_down.weights.codebook_id) << "," << int(inv.hc_up_weights.codebook_id)
                     << ") allwarp=" << hc_allwarp_ok << " key_ok=" << key_fast << " qry_ok=" << query_fast
                     << " hd_kb=" << hd_kb << " slots=" << (hd_slots0 + hd_slots1 + hd_slots2)
                     << " inj_enc=" << int(inv.hc_injection.encoding) << " inj_cb=" << int(inv.hc_injection_quant.weights.codebook_id));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_qsa_pre_compat_codebook_dispatches", 1.0,
            "setup", device.toString(), {{"wq_cb", std::to_string(wq_cb)}});
    }

    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDAGroupedVerifierQSAPre(
    const GroupedVerifierQSAPreAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}

GroupedVerifierQSAPostAdmission prepareCUDAGroupedVerifierQSAPost(
    DeviceId device,
    GroupedVerifierQSAPostInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAGroupedVerifierQSAPostScratchOffsets(
        inv.row_capacity, inv.local_q_heads, inv.scratch_off);
    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.local_q_heads <= 0 || inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        (inv.attention_parts != 33 && inv.attention_parts != 8) ||
        !inv.gpu_partials || !inv.fa_gate || !inv.attn_output ||
        !validProj(inv.wo, inv.hidden, inv.local_q_heads * 256) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierQSAPost failed to initialize device IQ lookup tables");

    const std::uint8_t wo_cb = inv.wo.weights.codebook_id;
    const VerifierQSACodebookMode mode = selectVerifierQSAPostCodebookMode(wo_cb);
    const void *entry = detail::lookupVerifierQSAPostShard1Entry(mode);
    if (!entry) entry = detail::lookupVerifierQSAPostShardCompatEntry();

    if (isVerifierQSACompatCodebookMode(mode))
    {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed))
            LOG_WARN("[CUDAGroupedVerifierQSAPost] Dispatching guarded GeneralCompat shard for wo_cb=" << int(wo_cb));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_qsa_post_compat_codebook_dispatches", 1.0,
            "setup", device.toString(), {{"wo_cb", std::to_string(wo_cb)}});
    }

    // 20,992 B CTA SMEM fits 2 CTAs/SM (160 CTAs on 82-SM sm_86 -> exact 1-wave 160-tile Wo!).
    (void)cudaFuncSetAttribute(entry, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDAGroupedVerifierQSAPost(
    const GroupedVerifierQSAPostAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::grouped_verifier_qsa

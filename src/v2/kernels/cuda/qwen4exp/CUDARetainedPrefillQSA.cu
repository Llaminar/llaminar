/**
 * @file CUDARetainedPrefillQSA.cu
 * @brief Cooperative admission, compat-guard instrumentation, and launcher for CUDA Prefill QSA Pre & Post.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillQSA.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>

extern "C" bool cudaNativeEmbeddingIQTableView(int ordinal, llaminar2::NativeEmbeddingIQTables *tables);
namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::retained_prefill_qsa
{
namespace detail
{
    const void *lookupPrefillQSAPreShard1Entry(PrefillQSAPreCodebookMode mode, bool skip_hc) noexcept;
    const void *lookupPrefillQSAPreShard2Entry(PrefillQSAPreCodebookMode mode, bool skip_hc) noexcept;
    const void *lookupPrefillQSAPreShardFloatEntry(bool skip_hc) noexcept;
    const void *lookupPrefillQSAPreShardCompatEntry(bool skip_hc) noexcept;
    const void *lookupPrefillQSAPostShard1Entry(PrefillQSAPostCodebookMode mode) noexcept;
    const void *lookupPrefillQSAPostShardFloatEntry() noexcept;
    const void *lookupPrefillQSAPostShardCompatEntry() noexcept;
} // namespace detail

namespace
{
    constexpr unsigned kThreads = 256u;

    bool isFloatingOrAbsent(const PrefillMatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::Absent ||
               op.encoding == WeightEncoding::FP16 ||
               op.encoding == WeightEncoding::BF16 ||
               op.encoding == WeightEncoding::FP32;
    }

    bool isFloatingWeight(const PrefillMatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::FP16 ||
               op.encoding == WeightEncoding::BF16 ||
               op.encoding == WeightEncoding::FP32;
    }

    bool isFloatOrQ8OrAbsent(const PrefillMatrixOperand &op) noexcept
    {
        return isFloatingOrAbsent(op) ||
               (op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 19u);
    }

    bool validOperand(const PrefillMatrixOperand &op, int n, int k, bool allow_floating) noexcept
    {
        if (op.n != n || op.k != k) return false;
        if (op.encoding == WeightEncoding::NativeQuantised)
            return op.quantised.valid() && op.quantised.n == n && op.quantised.k == k;
        if (allow_floating &&
            (op.encoding == WeightEncoding::FP16 || op.encoding == WeightEncoding::BF16 ||
             op.encoding == WeightEncoding::FP32))
            return op.floating_weights != nullptr;
        return false;
    }
} // namespace

PrefillQSAPreAdmission prepareCUDARetainedPrefillQSAPre(
    DeviceId device,
    PrefillQSAPreInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDARetainedPrefillQSAPre requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAPrefillQSAPreScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.scratch_off);
    const bool has_ring_kv = (inv.d_ring_head != nullptr);
    const bool ring_kv_ok = has_ring_kv
        ? (inv.d_cached_tokens != nullptr && inv.kv_token_capacity > 0 &&
           inv.kv_keys_data != nullptr && inv.kv_values_data != nullptr &&
           inv.replay_out != nullptr && inv.row_params_out != nullptr)
        : (inv.d_cached_tokens == nullptr && inv.kv_keys_data == nullptr &&
           inv.kv_values_data == nullptr && inv.replay_out == nullptr &&
           inv.row_params_out == nullptr && !inv.qsa_query_ranking_only && !inv.terminal_row_only);
    if (inv.row_capacity <= 1 || inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        inv.local_q_heads <= 0 || inv.local_kv_heads <= 0 ||
        !inv.trunk_out || !inv.norm_gain || !inv.normalized_out ||
        !inv.raw_down_out || !inv.read_logits_out || !inv.mixed_out ||
        !inv.Q || !inv.fa_gate || !inv.K || !inv.V || !inv.qsa_key_out ||
        !ring_kv_ok ||
        !validOperand(inv.hc_down, inv.low_rank, 4 * inv.hidden, true) ||
        !validOperand(inv.hc_up, 4 * inv.hidden, inv.low_rank, true) ||
        !validOperand(inv.wq, inv.local_q_heads * 512, inv.hidden, true) ||
        !validOperand(inv.wk, inv.local_kv_heads * 256, inv.hidden, true) ||
        !validOperand(inv.wv, inv.local_kv_heads * 256, inv.hidden, true) ||
        !validOperand(inv.qsa_key, 128, inv.hidden, true) ||
        (inv.qsa_query_out && !validOperand(inv.qsa_query, 512, inv.hidden, true)) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDARetainedPrefillQSAPre received invalid operands or scratch");
    }

    if (has_ring_kv && inv.kv_is_q8_1)
    {
        constexpr std::size_t kQ81HeadBytes =
            (256u / static_cast<std::size_t>(Q8_1Block::BLOCK_SIZE)) * sizeof(Q8_1Block);
        if ((reinterpret_cast<std::uintptr_t>(inv.kv_keys_data) % alignof(Q8_1Block)) != 0u ||
            (reinterpret_cast<std::uintptr_t>(inv.kv_values_data) % alignof(Q8_1Block)) != 0u ||
            (inv.kv_token_stride_bytes % alignof(Q8_1Block)) != 0u ||
            (inv.kv_head_stride_bytes % alignof(Q8_1Block)) != 0u ||
            inv.kv_head_stride_bytes < kQ81HeadBytes ||
            !llaminar2::kv_hadamard::isValidKVHadamardBasisForGeometry(
                inv.kv_k_hadamard_basis, 256, inv.rotary_dim) ||
            !llaminar2::kv_hadamard::isValidKVHadamardBasisForGeometry(
                inv.kv_v_hadamard_basis, 256, inv.rotary_dim) ||
            (inv.kv_k_hadamard_basis == llaminar2::kv_hadamard::KVHadamardBasis::SplitNoPE64 &&
             (inv.rotary_dim % 64) != 0))
        {
            throw std::invalid_argument(
                "CUDARetainedPrefillQSAPre received invalid Q8_1 KV alignment, stride, or Hadamard basis");
        }
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal) ||
        !cudaNativeEmbeddingIQTableView(device.ordinal, &inv.iq_tables))
        throw std::runtime_error("CUDARetainedPrefillQSAPre failed to initialize device IQ lookup tables");

    const bool has_core_float =
        isFloatingWeight(inv.hc_down) || isFloatingWeight(inv.hc_up) ||
        isFloatingWeight(inv.wq) || isFloatingWeight(inv.wk) || isFloatingWeight(inv.wv);
    const std::uint8_t wq_cb = inv.wq.quantised.codebook_id;

    PrefillQSAPreCodebookMode mode = PrefillQSAPreCodebookMode::GeneralCompat;
    const void *entry = nullptr;
    if (has_core_float)
    {
        const bool float_q8_only =
            isFloatOrQ8OrAbsent(inv.hc_down) && isFloatOrQ8OrAbsent(inv.hc_up) &&
            isFloatOrQ8OrAbsent(inv.injection) && isFloatOrQ8OrAbsent(inv.wq) &&
            isFloatOrQ8OrAbsent(inv.wk) && isFloatOrQ8OrAbsent(inv.wv) &&
            isFloatOrQ8OrAbsent(inv.qsa_key) &&
            (!inv.qsa_query_out || isFloatOrQ8OrAbsent(inv.qsa_query));
        if (float_q8_only && has_ring_kv)
        {
            mode = PrefillQSAPreCodebookMode::FloatMixed;
            entry = detail::lookupPrefillQSAPreShardFloatEntry(inv.skip_hc_prefix);
        }
        else
        {
            mode = PrefillQSAPreCodebookMode::GeneralCompat;
            entry = detail::lookupPrefillQSAPreShardCompatEntry(inv.skip_hc_prefix);
        }
    }
    else
    {
        const bool inj_fast = isFloatingOrAbsent(inv.injection) ||
            (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection.quantised.codebook_id == 19u);
        const bool key_fast = isFloatingOrAbsent(inv.qsa_key) ||
            (inv.qsa_key.encoding == WeightEncoding::NativeQuantised &&
             (inv.qsa_key.quantised.codebook_id == 19u || inv.qsa_key.quantised.codebook_id == wq_cb));
        const bool query_fast = !inv.qsa_query_out || isFloatingOrAbsent(inv.qsa_query) ||
            (inv.qsa_query.encoding == WeightEncoding::NativeQuantised &&
             (inv.qsa_query.quantised.codebook_id == 19u || inv.qsa_query.quantised.codebook_id == wq_cb));

        mode = selectPrefillQSAPreCodebookMode(
            inv.hc_down.quantised.codebook_id, inv.hc_up.quantised.codebook_id,
            wq_cb, inv.wk.quantised.codebook_id, inv.wv.quantised.codebook_id,
            key_fast, query_fast, inj_fast);

        entry = detail::lookupPrefillQSAPreShard1Entry(mode, inv.skip_hc_prefix);
        if (!entry) entry = detail::lookupPrefillQSAPreShard2Entry(mode, inv.skip_hc_prefix);
        if (!entry)
        {
            mode = PrefillQSAPreCodebookMode::GeneralCompat;
            entry = detail::lookupPrefillQSAPreShardCompatEntry(inv.skip_hc_prefix);
        }
    }

    if (isPrefillQSAPreCompatCodebookMode(mode))
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDARetainedPrefillQSAPre",
            device.toString(),
            "hc=(" + std::to_string(int(inv.hc_down.quantised.codebook_id)) + "," +
                std::to_string(int(inv.hc_up.quantised.codebook_id)) + ") wq=" +
                std::to_string(int(wq_cb)) + " wk=" + std::to_string(int(inv.wk.quantised.codebook_id)) +
                " wv=" + std::to_string(int(inv.wv.quantised.codebook_id)));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_prefill_qsa_pre_compat_codebook_dispatches", 1.0,
            "setup", device.toString(), {{"wq_cb", std::to_string(wq_cb)}});
    }

    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 16 ? 2u : 0u);
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDARetainedPrefillQSAPre requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDARetainedPrefillQSAPre requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDARetainedPrefillQSAPre(
    const PrefillQSAPreAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDARetainedPrefillQSAPre received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}

PrefillQSAPostAdmission prepareCUDARetainedPrefillQSAPost(
    DeviceId device,
    PrefillQSAPostInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDARetainedPrefillQSAPost requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAPrefillQSAPostScratchOffsets(
        inv.row_capacity, inv.feature_dim, inv.scratch_off, inv.hidden);
    if (inv.row_capacity <= 1 || inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.feature_dim <= 0 || (inv.feature_dim % 64) != 0 ||
        !inv.attn_in_out || !inv.fa_gate || !inv.wo_out ||
        !validOperand(inv.wo, inv.hidden, inv.feature_dim, true) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDARetainedPrefillQSAPost received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal) ||
        !cudaNativeEmbeddingIQTableView(device.ordinal, &inv.iq_tables))
        throw std::runtime_error("CUDARetainedPrefillQSAPost failed to initialize device IQ lookup tables");

    const std::uint8_t wo_cb = inv.wo.quantised.codebook_id;
    PrefillQSAPostCodebookMode mode = PrefillQSAPostCodebookMode::GeneralCompat;
    const void *entry = nullptr;
    if (isFloatingWeight(inv.wo))
    {
        mode = PrefillQSAPostCodebookMode::FloatMixed;
        entry = detail::lookupPrefillQSAPostShardFloatEntry();
    }
    else
    {
        mode = selectPrefillQSAPostCodebookMode(wo_cb);
        entry = detail::lookupPrefillQSAPostShard1Entry(mode);
        if (!entry)
        {
            mode = PrefillQSAPostCodebookMode::GeneralCompat;
            entry = detail::lookupPrefillQSAPostShardCompatEntry();
        }
    }

    if (isPrefillQSAPostCompatCodebookMode(mode))
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDARetainedPrefillQSAPost",
            device.toString(),
            "wo=" + std::to_string(int(wo_cb)));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_prefill_qsa_post_compat_codebook_dispatches", 1.0,
            "setup", device.toString(), {{"wo_cb", std::to_string(wo_cb)}});
    }

    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 16 ? 2u : 0u);
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDARetainedPrefillQSAPost requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDARetainedPrefillQSAPost requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDARetainedPrefillQSAPost(
    const PrefillQSAPostAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDARetainedPrefillQSAPost received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::retained_prefill_qsa

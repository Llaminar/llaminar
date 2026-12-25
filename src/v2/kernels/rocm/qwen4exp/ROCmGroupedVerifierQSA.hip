/**
 * @file ROCmGroupedVerifierQSA.hip
 * @brief Host dispatch and admission for persistent ROCm Grouped MTP Verifier QSA Pre/Post megakernels.
 */
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.h"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::grouped_verifier_qsa
{
namespace detail
{
    const void *getQSAPreVerifierKernelFast(int hcd, int hcu, int qkv) noexcept;
    const void *getQSAPreVerifierKernelShardMix(int hcd, int hcu, int qkv) noexcept;
    const void *getQSAPostVerifierKernelFast(int wo) noexcept;
    const void *getQSAPreVerifierCompact8KernelFast(int qkv) noexcept;
    const void *getQSAPostVerifierCompact8KernelFast(int wo) noexcept;
    const void *getQSAPreVerifierCompact8Kernel2048Fast(int qkv, int local_q) noexcept;
    const void *getQSAPostVerifierCompact8Kernel2048Fast(int wo, int feature_dim) noexcept;
    const void *getQSAPreVerifierCompact16KernelFast(int qkv) noexcept;
    const void *getQSAPostVerifierCompact16KernelFast(int wo) noexcept;
    const void *getQSAPreVerifierCompact1KernelFast(int qkv) noexcept;
    const void *getQSAPreVerifierCompact1Kernel2048Fast(int qkv, int local_q) noexcept;
    const void *getQSAPostVerifierCompact1Q6KKernelFast() noexcept;
    const void *getDenseFAM1PreVerifierKernelFast() noexcept;
    const void *getDenseFAM1WithInputMixVerifierKernelFast(bool inline_embedding_pp) noexcept;
    const void *getDenseFAM1PostVerifierKernelFast() noexcept;
    const void *getQSAPreVerifierKernelFloat() noexcept;
    const void *getQSAPostVerifierKernelFloat() noexcept;
    const void *getQSAPreVerifierKernelGen() noexcept;
    const void *getQSAPostVerifierKernelGen() noexcept;
} // namespace detail

namespace
{
    using namespace grouped_verifier;

    constexpr bool isFloatingWeight(WeightEncoding enc) noexcept
    {
        return enc == WeightEncoding::FP16 || enc == WeightEncoding::BF16 || enc == WeightEncoding::FP32;
    }

    const void *selectQSAPreKernel(const GroupedVerifierQSAPreInvocation &inv, bool &needs_iq) noexcept
    {
        needs_iq = false;
        const bool has_floating_main =
            isFloatingWeight(inv.hc.hc_down.encoding) ||
            isFloatingWeight(inv.hc.hc_up.encoding) ||
            (!inv.hc.two_term_up) ||
            isFloatingWeight(inv.wq.encoding) ||
            isFloatingWeight(inv.wk.encoding) ||
            isFloatingWeight(inv.wv.encoding) ||
            (inv.has_mtp_input_mix && isFloatingWeight(inv.mtp_mix.fc.encoding));
        if (has_floating_main)
        {
            needs_iq = true;
            return detail::getQSAPreVerifierKernelFloat();
        }
        const int hcd = inv.hc.hc_down.quantised.codebook_id;
        const int hcu = inv.hc.hc_up.quantised.codebook_id;
        const int q = inv.wq.quantised.codebook_id;
        const int k = inv.wk.quantised.codebook_id;
        const int v = inv.wv.quantised.codebook_id;
        const bool aux_ok =
            (inv.hc.injection.encoding != WeightEncoding::NativeQuantised ||
             inv.hc.injection.quantised.codebook_id == hcd) &&
            (!inv.has_qsa_indexer ||
             (inv.qsa_key.encoding != WeightEncoding::NativeQuantised &&
              (!inv.has_query_proj || inv.qsa_query.encoding != WeightEncoding::NativeQuantised))) &&
            inv.hc.hidden <= 20480;
        const bool mtp_ok = !inv.has_mtp_input_mix ||
            (!inv.mtp_mix.inline_embedding_peer_push_enabled &&
             inv.mtp_mix.fc.encoding == WeightEncoding::NativeQuantised &&
             inv.mtp_mix.fc.quantised.codebook_id == q);
        if (aux_ok && mtp_ok && q == k && k == v)
        {
            if (const void *fn = detail::getQSAPreVerifierKernelFast(hcd, hcu, q))
                return fn;
            if (const void *fn = detail::getQSAPreVerifierKernelShardMix(hcd, hcu, q))
                return fn;
        }
        needs_iq = true;
        return detail::getQSAPreVerifierKernelGen();
    }

    const void *selectQSAPostKernel(const GroupedVerifierQSAPostInvocation &inv, bool &needs_iq) noexcept
    {
        needs_iq = false;
        if (isFloatingWeight(inv.wo.encoding))
            return detail::getQSAPostVerifierKernelFloat();
        if (inv.feature_dim <= 20480)
        {
            if (const void *fn = detail::getQSAPostVerifierKernelFast(inv.wo.quantised.codebook_id))
                return fn;
        }
        needs_iq = true;
        return detail::getQSAPostVerifierKernelGen();
    }
} // namespace

const void *resolveROCmGroupedVerifierQSAPreKernel(
    const GroupedVerifierQSAPreInvocation &invocation,
    bool &needs_iq,
    bool &uses_compat) noexcept
{
    const void *fn = selectQSAPreKernel(invocation, needs_iq);
    uses_compat = (fn == detail::getQSAPreVerifierKernelGen());
    return fn;
}

const void *resolveROCmGroupedVerifierQSAPostKernel(
    const GroupedVerifierQSAPostInvocation &invocation,
    bool &needs_iq,
    bool &uses_compat) noexcept
{
    const void *fn = selectQSAPostKernel(invocation, needs_iq);
    uses_compat = (fn == detail::getQSAPostVerifierKernelGen());
    return fn;
}

std::size_t groupedVerifierQSAPreScratchBytes(int row_capacity, int hidden, int low_rank) noexcept
{
    // Pad ExactRows buckets [2..8] -> 8 and [9..16] -> 16 so transposed Scalar-K$ scratch strides stay fixed.
    const int scratch_rows =
        (row_capacity <= 1) ? 1 : (row_capacity <= 8 ? 8 : (row_capacity <= 16 ? 16 : row_capacity));
    const std::size_t hc_bytes = hcPrefixScratchBytes(scratch_rows, hidden, low_rank);
    const std::size_t m = static_cast<std::size_t>(scratch_rows);
    const std::size_t h = static_cast<std::size_t>(hidden > 0 ? hidden : 64);
    const std::size_t mix_bytes =
        align64(kBarrierBytes) +
        align64(m * 4u * 2u * h * sizeof(std::int8_t)) +
        align64(m * 4u * 2u * (h / 32u) * sizeof(float2));
    return std::max(hc_bytes, mix_bytes);
}

std::size_t groupedVerifierQSAPostScratchBytes(int row_capacity, int feature_dim) noexcept
{
    const int scratch_rows =
        (row_capacity <= 1) ? 1 : (row_capacity <= 8 ? 8 : (row_capacity <= 16 ? 16 : row_capacity));
    const std::size_t m = static_cast<std::size_t>(scratch_rows);
    const std::size_t f = static_cast<std::size_t>(feature_dim > 0 ? feature_dim : 32);
    return align64(kBarrierBytes) + align64(m * f * sizeof(std::int8_t)) + align64(m * (f / 32u) * sizeof(float2));
}

bool supportsROCm60CUWave64GFX9InlinePeerPush(int device_ordinal) noexcept
{
    if (device_ordinal < 0)
        return false;
    try
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device_ordinal);
        return llaminar2::rocmHardwareArchMajor(hw) == 9 && hw.native_wave_width == 64 && hw.compute_units == 60;
    }
    catch (...)
    {
        return false;
    }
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
    if ((invocation.d_ring_head_mut != nullptr) != (invocation.d_cached_tokens_mut != nullptr))
    {
        return hipErrorInvalidValue;
    }
    if (invocation.d_ring_head_mut != nullptr &&
        (!invocation.d_ring_head || !invocation.d_cached_tokens ||
         invocation.kv_token_capacity <= 0 || !invocation.kv_keys_data || !invocation.kv_values_data))
    {
        return hipErrorInvalidValue;
    }
    if (invocation.has_dense_kv_append &&
        (invocation.has_qsa_indexer || !invocation.d_ring_head || !invocation.d_cached_tokens ||
         !invocation.d_ring_head_mut || !invocation.d_cached_tokens_mut ||
         invocation.kv_token_capacity <= 0 || !invocation.kv_keys_data || !invocation.kv_values_data))
    {
        return hipErrorInvalidValue;
    }
    if (invocation.kv_is_q8_1 &&
        (!llaminar2::kv_hadamard::isValidKVHadamardBasisForGeometry(
             invocation.kv_k_hadamard_basis, 256, invocation.rotary_dim) ||
         !llaminar2::kv_hadamard::isValidKVHadamardBasisForGeometry(
             invocation.kv_v_hadamard_basis, 256, 0)))
    {
        return hipErrorInvalidValue;
    }
    if (invocation.has_mtp_input_mix &&
        (invocation.has_qsa_indexer || invocation.hc.has_previous_write ||
         !invocation.mtp_mix.hidden_in || !invocation.mtp_mix.hidden_norm_gamma ||
         !invocation.mtp_mix.norm_hidden_out || !invocation.mtp_mix.embedding_in ||
         !invocation.mtp_mix.embedding_norm_gamma || !invocation.mtp_mix.norm_embedding_out ||
         !invocation.mtp_mix.projected_out ||
         (invocation.mtp_mix.fc.encoding != WeightEncoding::NativeQuantised &&
          invocation.mtp_mix.fc.encoding != WeightEncoding::FP16 &&
          invocation.mtp_mix.fc.encoding != WeightEncoding::BF16 &&
          invocation.mtp_mix.fc.encoding != WeightEncoding::FP32)))
    {
        return hipErrorInvalidValue;
    }

    bool needs_iq = false;
    const void *fn = selectQSAPreKernel(invocation, needs_iq);
    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t st = hipSetDevice(device_ordinal);
    if (st != hipSuccess) return st;

    int cu_count = 0;
    int warp_size = 0;
    int arch_major = 0;
    try
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device_ordinal);
        cu_count = hw.compute_units;
        warp_size = hw.native_wave_width;
        arch_major = llaminar2::rocmHardwareArchMajor(hw);
        st = (cu_count > 0 && warp_size > 0) ? hipSuccess : hipErrorInvalidDevice;
    }
    catch (...)
    {
        st = hipErrorInvalidDevice;
    }

    bool uses_gen = (fn == detail::getQSAPreVerifierKernelGen());
    const bool uses_float = (fn == detail::getQSAPreVerifierKernelFloat());
    GroupedVerifierQSAPreInvocation bound = invocation;
    if (bound.hc.optional_read_logits_omittable && !uses_gen && !uses_float &&
        bound.hc.hc_up.encoding == WeightEncoding::NativeQuantised &&
        bound.hc.hc_up.quantised.codebook_id == 19 && (bound.hc.low_rank >> 5) <= 10)
    {
        bound.hc.read_logits_out = nullptr;
    }

    const bool dense_fa_m1_geometry_ok =
        st == hipSuccess && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
        bound.row_capacity == 1 && !bound.has_qsa_indexer &&
        bound.hc.hidden == 2560 && bound.hc.low_rank == 320 &&
        bound.hc.hc_down.quantised.codebook_id == 19 &&
        bound.hc.hc_up.quantised.codebook_id == 19 &&
        bound.hc.hc_down.k_partitions == 16 && bound.hc.hc_up.k_partitions == 1 &&
        ((bound.hc.injection.encoding == WeightEncoding::Absent) ||
         (bound.hc.injection.encoding == WeightEncoding::NativeQuantised &&
          bound.hc.injection.quantised.codebook_id == 19 &&
          bound.hc.injection.n == 4 && bound.hc.injection.k == 10240 &&
          bound.hc.injection.k_partitions == 16) ||
         (bound.hc.injection.encoding == WeightEncoding::FP32 &&
          bound.hc.injection.n == 4 && bound.hc.injection.k == 10240)) &&
        bound.wq.quantised.codebook_id == 19 && bound.wk.quantised.codebook_id == 19 &&
        bound.wv.quantised.codebook_id == 19 &&
        bound.wq.k_partitions == 16 && bound.wk.k_partitions == 16 && bound.wv.k_partitions == 16 &&
        ((bound.local_kv_heads == 2 &&
          ((bound.local_q_heads == 24 && bound.wq.n == 12288) ||
           (bound.local_q_heads == 6 && bound.wq.n == 3072))) ||
         (bound.local_kv_heads == 1 &&
          bound.local_q_heads == 12 && bound.wq.n == 6144));

    bool selected_compact1 = false;
    if (st == hipSuccess && !uses_gen && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
        bound.row_capacity >= 9 && bound.row_capacity <= 16 &&
        bound.hc.hidden == 2560 && bound.hc.low_rank == 320 &&
        bound.hc.hc_down.quantised.codebook_id == 19 &&
        bound.hc.hc_up.quantised.codebook_id == 19 &&
        bound.hc.hc_down.k_partitions == 16 &&
        bound.hc.read_logits_out == nullptr &&
        bound.has_qsa_indexer &&
        bound.qsa_key.encoding == WeightEncoding::BF16 &&
        (!bound.has_query_proj || bound.qsa_query.encoding == WeightEncoding::BF16) &&
        bound.wq.quantised.codebook_id == bound.wk.quantised.codebook_id &&
        bound.wk.quantised.codebook_id == bound.wv.quantised.codebook_id &&
        bound.local_q_heads == 6 && bound.local_kv_heads == 2 &&
        bound.wq.n == 3072 &&
        bound.wq.k_partitions == 16 && bound.wk.k_partitions == 16 && bound.wv.k_partitions == 16)
    {
        if (const void *compact16_fn = detail::getQSAPreVerifierCompact16KernelFast(bound.wq.quantised.codebook_id))
            fn = compact16_fn;
    }
    else if (st == hipSuccess && !uses_gen && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
        bound.row_capacity >= 2 && bound.row_capacity <= 8 &&
        bound.hc.hidden == 2048 && bound.hc.low_rank == 256 &&
        ((bound.local_q_heads == 4 && bound.local_kv_heads == 1 && bound.wq.n == 2048) ||
         (bound.local_q_heads == 16 && bound.local_kv_heads == 2 && bound.wq.n == 8192)) &&
        bound.hc.hc_down.quantised.codebook_id == 19 &&
        bound.hc.hc_up.quantised.codebook_id == 19 &&
        bound.hc.hc_down.k_partitions == 16 &&
        bound.hc.read_logits_out == nullptr &&
        bound.has_qsa_indexer &&
        !bound.has_mtp_input_mix &&
        bound.qsa_key.encoding == WeightEncoding::BF16 &&
        (!bound.has_query_proj || bound.qsa_query.encoding == WeightEncoding::BF16) &&
        ((bound.hc.injection.encoding == WeightEncoding::Absent) ||
         (bound.hc.injection.encoding == WeightEncoding::FP32 &&
          bound.hc.injection.n == 4 && bound.hc.injection.k == 8192) ||
         (bound.hc.injection.encoding == WeightEncoding::NativeQuantised &&
          bound.hc.injection.quantised.codebook_id == 19 &&
          bound.hc.injection.n == 4 && bound.hc.injection.k == 8192 &&
          bound.hc.injection.k_partitions == 16)) &&
        bound.wq.quantised.codebook_id == bound.wk.quantised.codebook_id &&
        bound.wk.quantised.codebook_id == bound.wv.quantised.codebook_id &&
        bound.wq.k_partitions == 16 && bound.wk.k_partitions == 16 && bound.wv.k_partitions == 16)
    {
        if (const void *compact_fn = detail::getQSAPreVerifierCompact8Kernel2048Fast(
                bound.wq.quantised.codebook_id, bound.local_q_heads))
            fn = compact_fn;
    }
    else if (st == hipSuccess && !uses_gen && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
        bound.row_capacity >= 2 && bound.row_capacity <= 8 &&
        bound.hc.hidden == 2560 && bound.hc.low_rank == 320 &&
        bound.hc.hc_down.quantised.codebook_id == 19 &&
        bound.hc.hc_up.quantised.codebook_id == 19 &&
        bound.hc.hc_down.k_partitions == 16 &&
        bound.hc.read_logits_out == nullptr &&
        bound.has_qsa_indexer &&
        bound.qsa_key.encoding == WeightEncoding::BF16 &&
        (!bound.has_query_proj || bound.qsa_query.encoding == WeightEncoding::BF16) &&
        ((bound.hc.injection.encoding == WeightEncoding::Absent) ||
         (bound.hc.injection.encoding == WeightEncoding::FP32 &&
          bound.hc.injection.n == 4 && bound.hc.injection.k == 10240)) &&
        bound.wq.quantised.codebook_id == bound.wk.quantised.codebook_id &&
        bound.wk.quantised.codebook_id == bound.wv.quantised.codebook_id &&
        bound.wq.k_partitions >= 1 && bound.wq.k_partitions <= 16 &&
        bound.wk.k_partitions >= 1 && bound.wk.k_partitions <= 16 &&
        bound.wv.k_partitions >= 1 && bound.wv.k_partitions <= 16)
    {
        const int kv_stride = bound.local_kv_heads * 256;
        const int n_tot = bound.wq.n + (kv_stride << 1);
        if (bound.wq.n > 0 && kv_stride > 0 && n_tot <= 5120)
        {
            const int g_q_est = (112 * bound.wq.n + (n_tot >> 1)) / n_tot;
            const int g_kv = (112 - g_q_est) >> 1;
            const int g_q = 112 - (g_kv << 1);
            if (g_q > 0 && g_kv > 0 &&
                ((bound.wq.n + g_q - 1) / g_q) <= 44 && ((kv_stride + g_kv - 1) / g_kv) <= 44)
            {
                if (const void *compact_fn = detail::getQSAPreVerifierCompact8KernelFast(bound.wq.quantised.codebook_id))
                    fn = compact_fn;
            }
        }
    }
    else if (st == hipSuccess && !uses_gen && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
        bound.row_capacity == 1 &&
        ((bound.hc.hidden == 2560 && bound.hc.low_rank == 320 &&
          bound.local_q_heads == 6 && bound.local_kv_heads == 2 && bound.wq.n == 3072) ||
         (bound.hc.hidden == 2048 && bound.hc.low_rank == 256 &&
          ((bound.local_q_heads == 4 && bound.local_kv_heads == 1 && bound.wq.n == 2048) ||
           (bound.local_q_heads == 16 && bound.local_kv_heads == 2 && bound.wq.n == 8192)))) &&
        bound.hc.hc_down.quantised.codebook_id == 19 &&
        bound.hc.hc_up.quantised.codebook_id == 19 &&
        bound.hc.hc_down.k_partitions == 16 && bound.hc.hc_up.k_partitions == 1 &&
        bound.hc.read_logits_out == nullptr &&
        bound.has_qsa_indexer &&
        !bound.has_mtp_input_mix &&
        bound.qsa_key.encoding == WeightEncoding::BF16 &&
        (!bound.has_query_proj || bound.qsa_query.encoding == WeightEncoding::BF16) &&
        ((bound.hc.injection.encoding == WeightEncoding::Absent) ||
         (bound.hc.injection.encoding == WeightEncoding::FP32 &&
          bound.hc.injection.n == 4 && bound.hc.injection.k == bound.hc.hidden * 4)) &&
        bound.wq.quantised.codebook_id == bound.wk.quantised.codebook_id &&
        bound.wk.quantised.codebook_id == bound.wv.quantised.codebook_id &&
        bound.wq.k_partitions == 16 && bound.wk.k_partitions == 16 && bound.wv.k_partitions == 16)
    {
        const void *compact1_fn = (bound.hc.hidden == 2048)
            ? detail::getQSAPreVerifierCompact1Kernel2048Fast(bound.wq.quantised.codebook_id, bound.local_q_heads)
            : detail::getQSAPreVerifierCompact1KernelFast(bound.wq.quantised.codebook_id);
        if (compact1_fn)
        {
            fn = compact1_fn;
            selected_compact1 = true;
        }
    }
    else if (dense_fa_m1_geometry_ok && bound.has_mtp_input_mix &&
             !bound.hc.has_previous_write &&
             bound.mtp_mix.fc.encoding == WeightEncoding::NativeQuantised &&
             bound.mtp_mix.fc.quantised.codebook_id == 19 &&
             bound.mtp_mix.fc.k_partitions == 16 &&
             bound.mtp_mix.fc.n == 2560 && bound.mtp_mix.fc.k == 5120)
    {
        fn = detail::getDenseFAM1WithInputMixVerifierKernelFast(bound.mtp_mix.inline_embedding_peer_push_enabled);
        uses_gen = false;
        needs_iq = false;
        if (bound.hc.optional_read_logits_omittable)
            bound.hc.read_logits_out = nullptr;
    }
    else if (!uses_gen && dense_fa_m1_geometry_ok && !bound.has_mtp_input_mix)
    {
        fn = detail::getDenseFAM1PreVerifierKernelFast();
    }

    if (bound.has_no_ranking_indexer)
    {
        const auto &idx = bound.no_ranking_indexer;
        if (!selected_compact1 || bound.row_capacity != 1 ||
            idx.query_demand != qwen4exp::QwenSparseQueryDemand::ProvenNoRanking ||
            idx.transaction_prior != nullptr || idx.rotary_dim != 64 ||
            !idx.raw_keys || !idx.partial_keys || !idx.pooled_keys || !idx.key_norm ||
            !idx.selected || !idx.selected_count || idx.block_capacity <= 0)
        {
            if (prev_device >= 0 && prev_device != device_ordinal)
                (void)hipSetDevice(prev_device);
            return hipErrorInvalidValue;
        }
    }
    if (uses_gen)
    {
        const std::string cb_sig =
            std::to_string(invocation.hc.hc_down.quantised.codebook_id) + "/" +
            std::to_string(invocation.hc.hc_up.quantised.codebook_id) + "/" +
            std::to_string(invocation.wq.quantised.codebook_id) + "/" +
            std::to_string(invocation.wk.quantised.codebook_id) + "/" +
            std::to_string(invocation.wv.quantised.codebook_id);
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmGroupedVerifierQSAPre",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device_ordinal),
            "hc_down/hc_up/wq/wk/wv=" + cb_sig);
        llaminar2::PerfStatsCollector::Tags tags;
        tags.emplace("codebooks",
            std::to_string(invocation.hc.hc_down.quantised.codebook_id) + "/" +
            std::to_string(invocation.wq.quantised.codebook_id) + "/" +
            std::to_string(invocation.wk.quantised.codebook_id) + "/" +
            std::to_string(invocation.wv.quantised.codebook_id));
        llaminar2::PerfStatsCollector::addCounter(
            "forward_graph",
            "rocm_grouped_verifier_qsa_compat_codebook_dispatches",
            1.0,
            "prepare_pre",
            "ROCm:" + std::to_string(device_ordinal),
            std::move(tags));
    }
    const int launch_threads = uses_gen ? kThreads : 1024;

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
    const unsigned grid_blocks = std::max(1u, static_cast<unsigned>(usable_cus) * per_cu);
    if (bound.mtp_mix.inline_embedding_peer_push_enabled)
    {
        const auto &pp = bound.mtp_mix.inline_embedding_peer_push;
        if (fn != detail::getDenseFAM1WithInputMixVerifierKernelFast(true) ||
            grid_blocks != static_cast<unsigned>(llaminar2::kROCmMI50Safe1WGPerCUPersistentGrid) ||
            launch_threads != 1024 ||
            bound.row_capacity != 1 || bound.live_rows != nullptr ||
            bound.hc.hidden != 2560 || bound.mtp_mix.embedding_in_out == nullptr ||
            pp.endpoints == nullptr || pp.abort == nullptr ||
            pp.layout.participants != 4 || pp.layout.blocks < 3u ||
            pp.layout.bank_elements < 2560u || pp.rank < 0 || pp.rank >= 4)
        {
            return hipErrorInvalidValue;
        }
    }
    admission.invocation = bound;
    admission.function = fn;
    admission.grid_blocks = grid_blocks;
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
    const bool uses_float = (fn == detail::getQSAPostVerifierKernelFloat());
    if (uses_gen)
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmGroupedVerifierQSAPost",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device_ordinal),
            "wo=" + std::to_string(invocation.wo.quantised.codebook_id));
        llaminar2::PerfStatsCollector::Tags tags;
        tags.emplace("codebook", std::to_string(invocation.wo.quantised.codebook_id));
        llaminar2::PerfStatsCollector::addCounter(
            "forward_graph",
            "rocm_grouped_verifier_qsa_compat_codebook_dispatches",
            1.0,
            "prepare_post",
            "ROCm:" + std::to_string(device_ordinal),
            std::move(tags));
    }
    int launch_threads = uses_gen ? kThreads : 1024;
    bool use_densefa_m1_post = false;
    int cu_count = 0;
    int warp_size = 0;
    int arch_major = 0;
    try
    {
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device_ordinal);
        cu_count = hw.compute_units;
        warp_size = hw.native_wave_width;
        arch_major = llaminar2::rocmHardwareArchMajor(hw);
        st = (cu_count > 0 && warp_size > 0) ? hipSuccess : hipErrorInvalidDevice;
    }
    catch (...)
    {
        st = hipErrorInvalidDevice;
    }

    if (st == hipSuccess && !uses_gen && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
        invocation.row_capacity >= 9 && invocation.row_capacity <= 16 &&
        invocation.hidden == 2560 && invocation.feature_dim == 1536 &&
        invocation.wo.k_partitions == 16)
    {
        if (const void *compact16_fn = detail::getQSAPostVerifierCompact16KernelFast(invocation.wo.quantised.codebook_id))
            fn = compact16_fn;
    }
    else if (st == hipSuccess && !uses_gen && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
        invocation.row_capacity >= 2 && invocation.row_capacity <= 8 &&
        invocation.hidden == 2048 && (invocation.feature_dim == 1024 || invocation.feature_dim == 4096) &&
        invocation.wo.k_partitions == 16)
    {
        if (const void *compact_fn = detail::getQSAPostVerifierCompact8Kernel2048Fast(
                invocation.wo.quantised.codebook_id, invocation.feature_dim))
            fn = compact_fn;
    }
    else if (st == hipSuccess && !uses_gen && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
        invocation.row_capacity >= 2 && invocation.row_capacity <= 8 &&
        invocation.hidden == 2560 && invocation.feature_dim > 0 && invocation.feature_dim <= 2560 &&
        invocation.wo.k_partitions >= 1 && invocation.wo.k_partitions <= 16)
    {
        if (const void *compact_fn = detail::getQSAPostVerifierCompact8KernelFast(invocation.wo.quantised.codebook_id))
            fn = compact_fn;
    }
    else if (st == hipSuccess && !uses_gen && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
             invocation.row_capacity == 1 &&
             ((invocation.hidden == 2560 &&
               (invocation.feature_dim == 6144 || invocation.feature_dim == 3072 || invocation.feature_dim == 1536)) ||
              (invocation.hidden == 2048 &&
               (invocation.feature_dim == 4096 || invocation.feature_dim == 2048 || invocation.feature_dim == 1024))) &&
             invocation.wo.quantised.codebook_id == 19 &&
             invocation.wo.k_partitions == 16)
    {
        fn = detail::getDenseFAM1PostVerifierKernelFast();
        launch_threads = 1024;
        use_densefa_m1_post = true;
    }
    else if (st == hipSuccess && !uses_gen && !uses_float && arch_major == 9 && warp_size == 64 && cu_count == 60 &&
             invocation.row_capacity == 1 && invocation.hidden == 2560 &&
             invocation.feature_dim == 1536 &&
             invocation.wo.quantised.codebook_id == 8 &&
             invocation.wo.k_partitions == 16 &&
             !invocation.inline_out_peer_push_enabled)
    {
        fn = detail::getQSAPostVerifierCompact1Q6KKernelFast();
    }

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
    const unsigned per_cu = std::min(static_cast<unsigned>(max_blocks_per_cu), cap_per_cu);
    // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
    // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with cross-CTA barriers.
    const int usable_cus = (per_cu == 1u)
        ? llaminar2::rocmSafe1WGPerCUPersistentCUs(arch_major, warp_size, cu_count)
        : cu_count;
    const unsigned grid_blocks = use_densefa_m1_post
        ? static_cast<unsigned>(llaminar2::kROCmMI50Safe1WGPerCUPersistentGrid)
        : std::max(1u, static_cast<unsigned>(usable_cus) * per_cu);
    if (bound.has_fused_attn_reduce)
    {
        if (!use_densefa_m1_post || fn != detail::getDenseFAM1PostVerifierKernelFast() ||
            grid_blocks != static_cast<unsigned>(llaminar2::kROCmMI50Safe1WGPerCUPersistentGrid) ||
            launch_threads != 1024 || bound.row_capacity != 1 ||
            (bound.feature_dim % 256) != 0 || (bound.feature_dim >> 8) >= static_cast<int>(grid_blocks) - 1 ||
            !bound.fused_gpu_partials || !bound.fused_selected_count)
        {
            return hipErrorInvalidValue;
        }
    }
    if (bound.has_fused_commit_partial)
    {
        if (!bound.has_fused_attn_reduce || !bound.fused_commit_replay ||
            !bound.fused_commit_prior_partial || !bound.fused_commit_raw_keys ||
            !bound.fused_commit_partial_keys)
        {
            return hipErrorInvalidValue;
        }
    }
    if (bound.inline_out_peer_push_enabled)
    {
        const auto &pp = bound.inline_out_peer_push;
        const std::size_t h_u = static_cast<std::size_t>(bound.hidden);
        const std::size_t min_blocks = (h_u + 1023u) >> 10u;
        const bool fn_supports_inline_pp =
            (use_densefa_m1_post && fn == detail::getDenseFAM1PostVerifierKernelFast()) ||
            (fn == detail::getQSAPostVerifierKernelFloat() && bound.hidden == 2048) ||
            fn == detail::getQSAPostVerifierKernelFast(19) ||
            fn == detail::getQSAPostVerifierKernelFast(8) ||
            fn == detail::getQSAPostVerifierKernelFast(7) ||
            fn == detail::getQSAPostVerifierKernelFast(5);
        if (!fn_supports_inline_pp ||
            grid_blocks != static_cast<unsigned>(llaminar2::kROCmMI50Safe1WGPerCUPersistentGrid) ||
            launch_threads != 1024 ||
            bound.row_capacity != 1 || bound.live_rows != nullptr ||
            (bound.hidden != 2560 && bound.hidden != 2048) ||
            pp.endpoints == nullptr || pp.abort == nullptr ||
            pp.layout.participants != 4 || pp.layout.blocks < min_blocks ||
            pp.layout.bank_elements < h_u || pp.rank < 0 || pp.rank >= 4)
        {
            return hipErrorInvalidValue;
        }
    }
    admission.invocation = bound;
    admission.function = fn;
    admission.grid_blocks = grid_blocks;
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
